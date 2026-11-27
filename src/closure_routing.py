"""Study B: descriptive Pareto frontiers and calibration-only AURC guardrails."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from closure_common import BUDGETS, ROOT, audit, auroc, contrasts, inventory, load_case, loss, proportion, write
from triage import ordering

GRID = np.arange(21)/20
LEGACY = (0, 5, 10, 15, 20)
EPS = 1e-12
METHODS = ("legacy_dual", "pooled", "tanimoto", "guard0", "guard1")


def ecdf(reference, query):
    return np.searchsorted(np.sort(reference), query, side="right")/(len(reference)+1)


def orders(frame, cliff_reference):
    tie = frame.source_row.to_numpy()
    novelty, cliff = frame.novelty.to_numpy(), frame.cliff.to_numpy()
    indexes, routes = zip(*(ordering(novelty, cliff, ratio, tie) for ratio in GRID))
    pooled = np.lexsort((tie, -(novelty + ecdf(cliff_reference, cliff))/2))
    tanimoto = np.lexsort((tie, -frame.max_distance.to_numpy()))
    return np.vstack([*indexes, pooled, tanimoto]), np.vstack([*routes, np.zeros((2, len(tie)), dtype=int)])


def context(frame, rough_cutoff):
    similarity = frame.max_similarity.to_numpy()
    fixed = similarity <= .4
    quartile = similarity <= np.quantile(similarity, .25)
    proxy = frame.rough.to_numpy() >= rough_cutoff
    return fixed, quartile, proxy


def risk_curve(losses, indexes):
    count = np.arange(1, len(losses)+1)
    return (np.cumsum(losses[indexes[:, ::-1]], axis=1)/count).mean(axis=1)


def pick(losses, frame, indexes, routes, budget, rough_cutoff):
    fixed, quartile, proxy = context(frame, rough_cutoff)
    n = int(budget*len(frame))
    prefix = indexes[:, :n]
    risks = risk_curve(losses, indexes)
    fixed_or_quartile = fixed if fixed.any() else quartile
    novelty = fixed_or_quartile[prefix].sum(axis=1)
    capture = (proxy[prefix] & (routes[:, :n] == 2)).sum(axis=1)
    old_high = frame.max_distance.to_numpy() >= np.quantile(frame.max_distance, .75)
    old_objective = (losses[prefix].sum(axis=1)/max(EPS, losses.sum()) +
                     old_high[prefix].sum(axis=1)/max(1, old_high.sum()))
    legacy = LEGACY[int(np.argmax(old_objective[list(LEGACY)]))]
    best, counts = {}, {}
    for label, tolerance in (("guard0", 0.), ("guard1", .01)):
        allowed = [i for i in range(len(GRID)) if risks[i] <= risks[21]*(1+tolerance)+EPS]
        counts[label] = len(allowed)
        best[label] = min(allowed, key=lambda i: (-novelty[i], -capture[i], risks[i], i)) if allowed else 21
    return dict(legacy_dual=legacy, pooled=21, tanimoto=22, **best), counts, risks


def evaluation(frame, losses, indexes, routes, budget, rough_cutoff, classification):
    fixed, quartile, proxy = context(frame, rough_cutoff)
    n = int(budget*len(frame))
    matrix = []
    risks = risk_curve(losses, indexes)
    y, pred = frame.label.to_numpy(), frame.pred.to_numpy()
    known = frame.known.to_numpy()
    for i, rank in enumerate(indexes):
        reviewed, retained = rank[:n], rank[n:]
        z2, z3 = routes[i, :n] == 2, routes[i, :n] == 3
        matrix.append(dict(aurc=risks[i],
                           retained_value=auroc(y[retained], pred[retained]) if classification
                           else np.sqrt(losses[retained].mean()),
                           fixed_recall=proportion(fixed[reviewed].sum(), fixed.sum()),
                           quartile_recall=proportion(quartile[reviewed].sum(), quartile.sum()),
                           cliff_local_recall=proportion((proxy[reviewed] & z2).sum(), proxy.sum()),
                           cliff_all_recall=proportion(proxy[reviewed].sum(), proxy.sum()),
                           zone2=int(z2.sum()), zone3=int(z3.sum()), n=n, n_stream=len(frame),
                           fixed_n=int(fixed.sum()), quartile_n=int(quartile.sum()), proxy_n=int(proxy.sum()),
                           novel_review_share=proportion((~known[reviewed]).sum(), n),
                           new_in_zone2=int((~known[reviewed] & z2).sum()),
                           new_in_zone3=int((~known[reviewed] & z3).sum())))
    return matrix


def frontier(values, classification):
    use_recall = "fixed_recall" if values[0]["fixed_n"] else "quartile_recall"
    rows = np.array([[-r["aurc"], r["retained_value"]*(1 if classification else -1),
                      r[use_recall], r["cliff_local_recall"]] for r in values[:len(GRID)]])
    usable = np.isfinite(rows).all(axis=1)
    dom = ((rows[:, None] >= rows[None, :] - EPS).all(axis=2) &
           (rows[:, None] > rows[None, :] + EPS).any(axis=2))
    return np.where(usable, ~dom.any(axis=0), False), usable


@lru_cache(maxsize=1)
def archived_table():
    old = pd.read_csv(ROOT / "tables/table3-per-seed.csv")
    old = old[old.protocol.isin(("scaffold_new", "mixed")) &
              old.method.isin(("DecompCP-Mol", "Single risk score", "Tanimoto"))]
    return {(r.dataset, r.protocol, r.seed, r.base, r.budget, r.method): r._asdict()
            for r in old.itertuples(index=False)}


def run_case(case):
    cal, test = case.cal, case.test
    assert case.key["protocol"] != "scaffold_new" or not test.known.any()
    if case.key["protocol"] == "mixed":
        assert 2*test.known.sum() == len(test)
    ref = cal.cliff.to_numpy()
    cut = float(np.quantile(cal.rough, .75))
    c_index, c_zone = orders(cal, ref)
    c_loss = loss(cal, case.cls)
    policies = {b: pick(c_loss, cal, c_index, c_zone, b, cut) for b in BUDGETS}

    def decision(features):
        index, zone = orders(features, ref)
        payload = {"index": index, "zone": zone, "row": features.source_row.to_numpy(),
                   "roughness_cutoff": cut}
        for b, (policy, counts, _) in policies.items():
            payload[str(b)] = list(policy.values()) + list(counts.values())
        return payload

    blind = audit(case, decision)
    t_index, t_zone = orders(test, ref)
    t_loss = loss(test, case.cls)
    original = archived_table()
    output, grid = [], []
    for budget, (policy, counts, riscos) in policies.items():
        cal_metrics = evaluation(cal, c_loss, c_index, c_zone, budget, cut, case.cls)
        test_metrics = evaluation(test, t_loss, t_index, t_zone, budget, cut, case.cls)
        cal_pareto, cal_ok = frontier(cal_metrics, case.cls)
        test_pareto, test_ok = frontier(test_metrics, case.cls)
        cal_prefix = c_index[:len(GRID), :int(budget*len(cal))]
        old_high = cal.max_distance.to_numpy() >= np.quantile(cal.max_distance, .75)
        cal_loss_share = c_loss[cal_prefix].sum(axis=1)/max(EPS, c_loss.sum())
        cal_novel_share = old_high[cal_prefix].sum(axis=1)/max(1, old_high.sum())
        for i, lam in enumerate(GRID):
            grid.append(dict(**case.key, budget=budget, novelty_fraction=lam,
                             type="AUROC" if case.cls else "RMSE",
                             cal_pareto=bool(cal_pareto[i]), test_pareto=bool(test_pareto[i]),
                             cal_legacy_loss_share=cal_loss_share[i], cal_legacy_novelty_share=cal_novel_share[i],
                             cal_legacy_objective=cal_loss_share[i]+cal_novel_share[i],
                             cal_pareto_defined=bool(cal_ok[i]), test_pareto_defined=bool(test_ok[i]),
                             **{"cal_"+k:v for k,v in cal_metrics[i].items()}, **test_metrics[i]))
        for method in METHODS:
            idx = policy[method]
            metrics = test_metrics[idx]
            if method in ("legacy_dual", "pooled", "tanimoto"):
                legacy_name = {"legacy_dual": "DecompCP-Mol", "pooled": "Single risk score", "tanimoto": "Tanimoto"}[method]
                archived = original[(*case.key.values(), budget, legacy_name)]
                for field in ("aurc", "fixed_recall", "quartile_recall", "zone2", "zone3", "n"):
                    np.testing.assert_allclose(metrics[field] if field != "n" else metrics["n_stream"],
                                               archived[field], atol=EPS, rtol=EPS)
                if method == "legacy_dual":
                    assert GRID[idx] == archived["dual_budget_novelty_fraction"]
            output.append(dict(**case.key, budget=budget, method=method,
                               type="AUROC" if case.cls else "RMSE",
                               novelty_fraction=GRID[idx] if idx < len(GRID) else np.nan,
                               feasible_count=counts.get(method), pooled_fallback=method.startswith("guard") and idx == 21,
                               cal_aurc=riscos[idx], cal_pooled_aurc=riscos[21], **metrics))
    blind["legacy_rows_replayed"] = 9
    return output, grid, blind


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cases = inventory("B")
    results, surface, checks = [], [], []
    for i, key in enumerate(cases[:2] if args.smoke else cases, 1):
        rows, grid, audit_row = run_case(load_case(key))
        results.extend(rows)
        surface.extend(grid)
        checks.append(audit_row)
        if i % 60 == 0:
            print(f"B {i}/{len(cases)}", flush=True)
    if args.smoke:
        print("B smoke passed", len(results), len(surface))
        return
    assert len(results) == 7200 and len(surface) == 30240 and len(checks) == 480
    write(results, "B-per-seed")
    write(surface, "B-pareto-grid")
    write(checks, "B-blinding")
    frame = pd.DataFrame(results).assign(
        retained_rmse=lambda f: f.retained_value.where(f.type == "RMSE"),
        retained_auroc=lambda f: f.retained_value.where(f.type == "AUROC"))
    keys = ["dataset", "protocol", "model", "budget"]
    metrics = ("fixed_recall", "quartile_recall", "aurc", "retained_rmse", "retained_auroc",
               "cliff_local_recall", "cliff_all_recall", "zone2", "zone3")
    write(contrasts(frame, keys, "method", [(m, "pooled") for m in METHODS if m != "pooled"], metrics),
          "B-paired")
    print("B completed", len(results), len(surface), flush=True)


if __name__ == "__main__":
    main()

