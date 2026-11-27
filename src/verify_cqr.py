"""Recompute published CQR intervals from archived conditional quantiles."""
import math

import numpy as np
import pandas as pd

from qrf import ROOT, predictions

KEY = ["dataset", "protocol", "base", "seed"]
FIELDS = ["coverage", "coverage_gap", "cliff_coverage", "width", "infinite"]


def main():
    table = pd.read_csv(ROOT / "tables/coverage-per-seed.csv")
    expected = table.loc[~table.classification, KEY].drop_duplicates()
    reported = table.loc[table.method.eq("CQR")]
    assert len(reported) == len(expected) and reported.level.eq(.9).all()
    assert set(reported[KEY].itertuples(index=False, name=None)) == set(expected.itertuples(index=False, name=None))
    audited = []
    for row in reported.to_dict("records"):
        folder = ROOT / "experiments" / row["dataset"] / row["protocol"] / str(row["seed"]) / row["base"]
        frame = predictions(folder)
        cal, test = frame[frame.role.eq("cal")], frame[frame.role.eq("test")]
        scores = np.sort(np.maximum(cal.qlo - cal.label, cal.label - cal.qhi))
        rank = math.ceil((len(cal) + 1) * row["level"])
        correction = scores[rank - 1] if rank <= len(scores) else np.inf
        lo, hi = test.qlo - correction, test.qhi + correction
        covered = test.label.between(lo, hi)
        width = (hi - lo).clip(lower=0)
        actual = [covered.mean(), abs(covered.mean() - row["level"]),
                  covered[test.cliff_reference].mean(), width.mean(), np.isinf(width).mean()]
        np.testing.assert_allclose(actual, [row[field] for field in FIELDS], rtol=1e-6, atol=1e-7,
                                   equal_nan=True, err_msg=str(folder))
        audited.append({key: row[key] for key in KEY})
    pd.DataFrame(audited).to_csv(ROOT / "records/cqr-audit.csv", index=False)
    print(f"{len(audited)} CQR rows verified")


if __name__ == "__main__":
    main()
