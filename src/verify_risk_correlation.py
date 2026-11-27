"""Recompute the two risk scores' Spearman association for archived test streams."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["dataset", "protocol", "model"]


def main():
    results = []
    for path in sorted((ROOT / "experiments").glob("*/*/*/*/complete.json")):
        dataset, protocol, seed, model = path.parent.relative_to(ROOT / "experiments").parts
        data = pd.read_csv(path.parent / "predictions.csv.gz", usecols=["role", "known", "novelty", "cliff"])
        test = data[data.role.eq("test")]
        rho = test.novelty.rank().corr(test.cliff.rank())
        meta = json.loads(path.read_text())
        assert len(test) == meta["n_test"]
        np.testing.assert_allclose(rho, meta["rho"], rtol=0, atol=1e-12, equal_nan=True, err_msg=str(path))
        for stream, cohort in (("coverage_test", test), ("triage_test", test if protocol == "mixed" else test[~test.known])):
            value = cohort.novelty.rank().corr(cohort.cliff.rank())
            results.append(dict(dataset=dataset, protocol=protocol, seed=int(seed), model=model, stream=stream,
                                n_test=len(cohort), spearman=value))
    sample = pd.DataFrame(results)
    sample.to_csv(ROOT / "records/risk-correlation-replay.csv", index=False)
    summaries = []
    key = KEY + ["stream"]
    for group, data in sample.groupby(key):
        if sorted(data.seed) != list(range(10)):
            continue
        rho = data.spearman
        summaries.append(dict(zip(key, group), n_seeds=len(data), defined_seeds=rho.count(), mean=rho.mean(),
                              mean_absolute=rho.abs().mean(), minimum=rho.min(), maximum=rho.max()))
    frame = pd.DataFrame(summaries)
    frame.to_csv(ROOT / "tables/risk-correlation-ten-seed.csv", index=False)
    print(len(sample) // 2, "fit receipts replayed;", len(frame), "ten-seed stream summaries")


if __name__ == "__main__":
    main()
