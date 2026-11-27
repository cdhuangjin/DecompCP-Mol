"""Study A: route first, calibrate on a disjoint retained reference fold."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import DataStructs

from closure_common import BUDGETS, ROOT, audit, contrasts, decision_view, inventory, load_case, loss, proportion, write
from closure_routing import GRID, ecdf, orders, pick
from conformal import weighted_cutoff

METHODS = ("legacy_split", "legacy_full", "reference_split", "reference_normalized",
           "selective_split", "selective_normalized", "selective_weighted")


@lru_cache(maxsize=1)
def structural_matrix(dataset):
    with np.load(ROOT / "features" / (dataset+".npz")) as data:
        row, x = data["row"], data["x"]
    fps = [DataStructs.CreateFromBinaryText(xrow.tobytes()) for xrow in np.packbits(x, axis=1)]
    matrix = np.empty((len(row), len(row)), np.float64)
    for i, fp in enumerate(fps):
        matrix[i] = DataStructs.BulkTanimotoSimilarity(fp, fps)
    return pd.Series(np.arange(len(row)), index=row), matrix


@lru_cache(maxsize=1)
def kernel_distances(dataset, protocol, seed):
    mapping, matrix = structural_matrix(dataset)
    folder = ROOT / "experiments" / dataset / protocol / str(seed) / "RF"
    fit = pd.read_csv(folder / "fit.csv.gz").source_row.to_numpy()
    query = pd.read_csv(folder / "predictions.csv.gz", usecols=["source_row"]).source_row.to_numpy()
    assert not np.intersect1d(fit, query).size
    block = matrix[np.ix_(mapping.loc[query], mapping.loc[fit])]
    top = np.sort(np.partition(block, -10, axis=1)[:, -10:], axis=1)
    return fit, pd.Series(1-top.mean(axis=1), index=query)


def restore_novelty(frame, kernel, tune):
    inds = frame.source_row.to_numpy()
    new = (ecdf(kernel.loc[tune.source_row], kernel.loc[inds]) +
           ecdf(tune.distance.to_numpy(), frame.distance.to_numpy()))/2
    return frame.assign(novelty=new)


def routing_rule(tune, budget, cls):
    indexes, channels = orders(tune, tune.cliff.to_numpy())
    cutoff = np.quantile(tune.rough, .75)
    choice, counts, risks = pick(loss(tune, cls), tune, indexes, channels, budget, cutoff)
    idx = choice["guard0"]
    if idx == 21:
        idx = int(np.argmin(risks[:21]))
    n = int(len(tune)*budget)
    bounds = {}
    for zone, score in ((3, "novelty"), (2, "cliff")):
        hits = indexes[idx, :n][channels[idx, :n] == zone]
        bounds[zone] = (float(tune.iloc[hits[-1]][score]), int(tune.iloc[hits[-1]].source_row)) if len(hits) else (np.inf, -1)
    return idx, counts["guard0"], bounds


def apply_rule(features, bounds):
    routes = np.ones(len(features), dtype=int)
    rows = features.source_row.to_numpy()
    for zone, score in ((2, "cliff"), (3, "novelty")):
        value, row = bounds[zone]
        signal = features[score].to_numpy()
        routes[(signal > value) | ((signal == value) & (rows <= row))] = zone
    return routes


def novelty_weights(tune):
    values = tune.novelty.to_numpy()
    cuts = np.quantile(values, [.2,.4,.6,.8])
    high = values >= np.quantile(values, .75)
    bin_index = np.searchsorted(cuts, values, side="right")
    positives = np.bincount(bin_index[high], minlength=5)
    negatives = np.bincount(bin_index[~high], minlength=5)
    odds = np.clip((positives+.5)/(negatives+.5), .05, 20)
    return cuts, odds


def fit_intervals(cal, test, cls, scale, weights, test_weights, legacy_float32=False):
    y = cal.label.to_numpy()
    p_cal, p_test = cal.pred.to_numpy(), test.pred.to_numpy()
    sc, st = np.ones(len(cal)), np.ones(len(test))
    if scale:
        sc, st = cal.full_scale.to_numpy(), test.full_scale.to_numpy()
    residual = np.abs(y-p_cal)/sc
    if cls:
        # Graph and boosted class probabilities were evaluated in native float32.
        # Recover native arithmetic for exact historical tie behavior at the cutoff.
        if legacy_float32:
            p_cal, p_test = p_cal.astype("float32"), p_test.astype("float32")
            residual = np.abs(y.astype("float64")-p_cal)/sc
        columns = []
        for label in (0, 1):
            keep = y == label
            q = weighted_cutoff(residual[keep], weights[keep], test_weights, .1)
            columns.append(np.abs(label-p_test)/st <= q)
        return np.stack(columns, axis=1)
    q = weighted_cutoff(residual, weights, test_weights, .1)
    return q*st


def evaluation(prediction, test, retained, minority):
    labels = test.label.to_numpy()[retained]
    predicted = test.pred.to_numpy()[retained]
    pred = prediction[retained]
    n = len(labels)
    if minority is not None:
        covered = pred[np.arange(n), labels.astype(int)]
        minority_mask = labels == minority
        relevant = covered[minority_mask]
        size = pred.sum(axis=1)
        stats = dict(minority_n=int(minority_mask.sum()), minority_coverage=proportion(relevant.sum(), len(relevant)),
                     set_size=proportion(size.sum(), n), full_set=proportion((size == 2).sum(), n))
    else:
        covered = (predicted-pred <= labels) & (labels <= predicted+pred)
        finite = np.isfinite(pred)
        width = 2*pred
        stats = dict(width=proportion(width.sum(), n),
                     finite_width=proportion(width[finite].sum(), finite.sum()),
                     infinite=proportion((~finite).sum(), n))
    coverage = proportion(covered.sum(), n)
    return dict(n_test=n, coverage=coverage, coverage_gap=abs(coverage-.9), **stats)


def run_case(case):
    c, t = case.cal, case.test
    fit, kernel = kernel_distances(case.key["dataset"], case.key["protocol"], case.key["seed"])
    own = pd.read_csv(case.path/"fit.csv.gz").source_row.to_numpy()
    assert np.array_equal(own, fit) and set(kernel.index) == set(c.source_row) | set(t.source_row)
    order = np.random.default_rng(case.key["seed"]+5049).permutation(np.argsort(c.source_row.to_numpy()))
    split_at = max(1, int(.4*len(order)))
    routing = c.iloc[order[:split_at]].reset_index(drop=True)
    reference = c.iloc[order[split_at:]].reset_index(drop=True)
    assert not set(routing.source_row) & set(reference.source_row)
    tune = restore_novelty(routing, kernel, routing)
    ref = restore_novelty(reference, kernel, routing)
    cuts, odds = novelty_weights(tune)
    policies = {b: routing_rule(tune, b, case.cls) for b in BUDGETS}
    ref_routes = {b: apply_rule(ref, data[2]) for b, data in policies.items()}

    def decisions(features):
        features = restore_novelty(features, kernel, routing)
        out = dict(row=features.source_row.to_numpy(), tune_rows=tune.source_row.to_numpy(),
                   ref_rows=ref.source_row.to_numpy(), cuts=cuts, odds=odds)
        cw, tw = np.ones(len(c)), np.ones(len(features))
        rw = np.ones(len(ref))
        weights = odds[np.searchsorted(cuts, ref.novelty, side="right")]
        cand_weights = odds[np.searchsorted(cuts, features.novelty, side="right")]
        for method, calibration, full, w0, w1 in (
                ("legacy_split", c, False, cw, tw), ("legacy_full", c, True, c.ratio.to_numpy(), features.ratio.to_numpy()),
                ("reference_split", ref, False, rw, tw), ("reference_normalized", ref, True, rw, tw)):
            out[method] = fit_intervals(calibration, features, case.cls, full, w0, w1,
                                        legacy_float32=method in METHODS[:2] and case.key["model"] != "RF")
        for b, (idx, feasible, bounds) in policies.items():
            out[f"{b}-plan"] = [idx, feasible, *bounds[2], *bounds[3]]
            out[f"{b}-zones"] = apply_rule(features, bounds)
            for name, keep in (("zone1", ref_routes[b] == 1), ("exclude_novel", ref_routes[b] != 3)):
                for method, scale, w0, w1 in (("selective_split", False, rw, tw),
                                               ("selective_normalized", True, rw, tw),
                                               ("selective_weighted", True, weights, cand_weights)):
                    out[f"{b}-{name}-{method}"] = fit_intervals(ref.loc[keep], features, case.cls, scale, w0[keep], w1)
        return out

    check = audit(case, decisions)
    payload = decisions(decision_view(t))
    minority = case.receipt["minority_class"]
    legacy = pd.read_csv(case.path/"calibration.csv")
    rows, routed = [], []
    for method in METHODS[:2]:
        metrics = evaluation(payload[method], t, np.ones(len(t), dtype=bool), minority)
        old = legacy[(legacy.level == .9) & (legacy.method == (
            "DecompCP-Mol" if method == "legacy_full" else "Mondrian" if case.cls else "Standard CP"))].iloc[0]
        fields = ["coverage", "set_size"] if case.cls else ["coverage", "infinite", "width"]
        for column in fields:
            tolerance = 1e-6 if column == "width" else 1e-10
            np.testing.assert_allclose(metrics[column], old[column], rtol=tolerance, atol=tolerance,
                                       err_msg=str((case.key, method, column)))
            if column == "width" and np.isfinite(old[column]):
                check[method+"_width_abs_replay_error"] = abs(metrics[column]-old[column])
        rows.append(dict(**case.key, budget=0., cohort="all", method=method, n_cal=len(c),
                         n_tune=len(tune), n_test_all=len(t), **metrics))
    for b, (idx, feasible, bounds) in policies.items():
        zones = payload[f"{b}-zones"]
        rz = ref_routes[b]
        routed.append(dict(**case.key, budget=b, fraction=GRID[idx], guard_feasible=bool(feasible),
                           ref_zone1=int((rz == 1).sum()), ref_zone2=int((rz == 2).sum()), ref_zone3=int((rz == 3).sum()),
                           test_zone1=int((zones == 1).sum()), test_zone2=int((zones == 2).sum()), test_zone3=int((zones == 3).sum()),
                           zone2_score= bounds[2][0], zone2_tie=bounds[2][1],
                           zone3_score=bounds[3][0], zone3_tie=bounds[3][1]))
        for cohort, keep, ref_keep in (("zone1", zones == 1, rz == 1), ("exclude_novel", zones != 3, rz != 3)):
            for method in METHODS:
                pred = payload[method] if method in METHODS[:4] else payload[f"{b}-{cohort}-{method}"]
                metrics = evaluation(pred, t, keep, minority)
                n_cal = len(c) if method in METHODS[:2] else len(ref) if method in METHODS[:4] else int(ref_keep.sum())
                rows.append(dict(**case.key, budget=b, cohort=cohort, method=method, n_cal=n_cal,
                                 n_tune=len(tune), n_test_all=len(t), **metrics))
    check["legacy_rows_replayed"] = 2
    check["n_routes"] = len(policies)
    return rows, routed, check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cases = inventory("A")
    results, routes, checks = [], [], []
    for i, key in enumerate(cases[:2] if args.smoke else cases, 1):
        rows, alloc, check = run_case(load_case(key))
        results.extend(rows)
        routes.extend(alloc)
        checks.append(check)
        if i%60 == 0:
            print(f"A {i}/{len(cases)}", flush=True)
    if args.smoke:
        print("A smoke passed", len(results))
        return
    assert len(results) == 47520 and len(routes) == 3240 and len(checks) == 1080
    write(results, "A-per-seed")
    write(routes, "A-allocation")
    write(checks, "A-blinding")
    frame = pd.DataFrame(results).query("budget > 0")
    keys = ["dataset", "protocol", "model", "budget", "cohort"]
    metrics = ("coverage", "coverage_gap", "minority_coverage", "infinite", "finite_width", "set_size", "full_set")
    pairs = (("legacy_full","legacy_split"), ("selective_split","legacy_split"),
             ("selective_split","reference_split"), ("selective_normalized","reference_normalized"),
             ("selective_weighted","selective_normalized"), ("selective_weighted","legacy_full"),
             ("selective_normalized","legacy_full"), ("selective_split","legacy_full"))
    write(contrasts(frame, keys, "method", pairs, metrics), "A-paired")
    print("A completed", len(results), flush=True)


if __name__ == "__main__":
    main()


