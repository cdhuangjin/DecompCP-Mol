"""Evaluate saved mixed-stream decisions by route and by known/new scaffold stratum."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
ZONES = {1: "accept", 2: "cliff_review", 3: "novelty_abstain"}


def main():
    frozen = pd.read_csv(ROOT / "records/mixed-assignments.csv.gz")
    chunks = pd.read_csv(ROOT / "tables/table3-zones.csv.gz", chunksize=100000)
    mixed = pd.concat(chunk[chunk.protocol == "mixed"] for chunk in chunks)
    rows = []
    for (name, seed, base), group in mixed.groupby(["dataset", "seed", "base"]):
        folder = ROOT / "experiments" / name / "mixed" / str(seed) / base
        predictions = pd.read_csv(folder / "predictions.csv.gz")
        test = predictions[predictions.role == "test"].set_index("source_row")
        split = frozen[(frozen.dataset == name) & (frozen.seed == seed) & frozen.role.str.startswith("test")]
        strata = split.set_index("source_row").role
        assert test.index.is_unique and strata.index.is_unique
        assert set(strata.index) == set(test.index)
        known = strata.loc[test.index] == "test_known"
        assert 2 * known.sum() == len(test) and np.array_equal(known, test.known)
        for budget, decisions in group.groupby("budget"):
            zone = decisions.set_index("source_row").zone
            assert zone.index.is_unique
            assert set(zone.index) == set(test.index)
            assert zone.isin(ZONES).all() and (zone != 1).sum() == int(budget * len(test))
            for label, mask in (("known", known), ("new", ~known)):
                for code, route in ZONES.items():
                    d = test[mask & (zone.loc[test.index] == code)]
                    rmse = auroc = np.nan
                    if len(d) and name == "Lipophilicity.csv":
                        rmse = np.sqrt(np.mean((d.pred - d.label) ** 2))
                    if name != "Lipophilicity.csv" and d.label.nunique() == 2:
                        auroc = roc_auc_score(d.label, d.pred)
                    rows.append(dict(dataset=name, seed=seed, model=base, budget=budget,
                                     scaffold=label, route=route, n=len(d), n_stratum=int(mask.sum()),
                                     route_fraction=len(d)/mask.sum(), rmse=rmse, auroc=auroc))
    per_seed = pd.DataFrame(rows)
    out = ROOT / "tables"
    per_seed.to_csv(out / "mixed-route-outcomes-per-seed.csv", index=False)
    summaries = []
    keys = ["dataset", "model", "budget", "scaffold", "route"]
    for key, g in per_seed.groupby(keys):
        if sorted(g.seed) != list(range(10)):
            continue
        summaries.append(dict(zip(keys, key), n_seeds=10, n_appearances=g.n.sum(),
                              mean_route_fraction=g.route_fraction.mean(), mean_rmse=g.rmse.mean(),
                              rmse_defined_seeds=g.rmse.count(), mean_auroc=g.auroc.mean(),
                              auroc_defined_seeds=g.auroc.count()))
    pd.DataFrame(summaries).to_csv(out / "mixed-route-outcomes-ten-seed.csv", index=False)
    print(len(per_seed), "seed-level stratum and route rows;", len(summaries), "ten-seed summaries")


if __name__ == "__main__":
    main()
