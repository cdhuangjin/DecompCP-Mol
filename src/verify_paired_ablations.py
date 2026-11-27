"""Verify and assemble Table 4's coverage and routing ablations on paired seeds."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["dataset", "protocol", "base"]
FULL = "DecompCP-Mol"


def main():
    folder = ROOT / "tables"
    coverage = pd.read_csv(folder / "coverage-per-seed.csv").query("level == 0.9")
    routing = pd.read_csv(folder / "table3-per-seed.csv")
    coverage_ablation = pd.read_csv(folder / "table4-coverage-ablations.csv")
    routing_ablation = pd.read_csv(folder / "table3-paired-differences.csv")
    draws = np.random.default_rng(20261126).integers(0, 10, (4000, 10))
    rows = []
    specifications = (
        (coverage, coverage_ablation.rename(columns={"gap_difference": "difference"}),
         KEY, ("No density ratio", "No cliff"), ("coverage_gap",)),
        (routing, routing_ablation.query("route == 'all_review'"),
         KEY + ["budget"], ("Single risk score",), ("aurc", "fixed_recall", "quartile_recall")),
    )
    for raw, report, keys, controls, metrics in specifications:
        for group_key, group in raw.groupby(keys):
            for control in controls:
                pair = group[group.method.isin([FULL, control])]
                if set(pair.method) != {FULL, control} or len(pair) != 20:
                    continue
                assert not pair.duplicated(["seed", "method"]).any()
                reference = report[report.comparator.eq(control)]
                for key, value in zip(keys, group_key):
                    reference = reference[reference[key].eq(value)]
                for metric in metrics:
                    scores = pair.pivot(index="seed", columns="method", values=metric)
                    assert scores.index.tolist() == list(range(10))
                    delta = (scores[FULL] - scores[control]).to_numpy()
                    valid = np.isfinite(delta)
                    matched = reference[reference.metric.eq(metric)] if "metric" in reference else reference
                    effect = lo = hi = np.nan
                    if valid.all():
                        effect = delta.mean()
                        lo, hi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                        assert len(matched) == 1, (group_key, control, metric)
                        np.testing.assert_allclose([effect, lo, hi],
                                                   matched[["difference", "ci_low", "ci_high"]].iloc[0],
                                                   atol=1e-12, rtol=0)
                    else:
                        assert matched.empty, (group_key, control, metric)
                    rows.append(dict(zip(keys, group_key), metric=metric, comparator=control,
                                     paired_seeds=10, valid_differences=int(valid.sum()),
                                     difference=effect, ci_low=lo, ci_high=hi))
    result = pd.DataFrame(rows)
    result.to_csv(folder / "table4-paired-ablations.csv", index=False)
    print(result.groupby(["comparator", "metric"]).valid_differences.agg(["size", "min", "max"]))


if __name__ == "__main__":
    main()
