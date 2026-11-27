"""Recompute coverage and class-specific prediction-set metrics from molecular predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "DecompCP-Mol": ("full_scale", "ratio"),
    "No density ratio": ("full_scale", "unit"),
    "No cliff": ("base_scale", "ratio"),
}


def below_cutoff(cal, test, scale, weight, level, candidate):
    # The candidate is covered iff the calibration mass strictly below its score
    # is less than the target mass. The candidate itself has its mass at infinity.
    residual = abs(cal.label - cal.pred) / cal[scale]
    mass = cal[weight].groupby(residual).sum().sort_index()
    cumulative = np.r_[0.0, mass.cumsum()]
    score = abs(candidate - test.pred) / test[scale]
    below = cumulative[np.searchsorted(mass.index, score, side="left")]
    return below < level * (cumulative[-1] + test[weight].to_numpy())


def main():
    checks = []
    manifest = {row["file"]: row for row in json.loads((ROOT / "records/manifest.json").read_text())}
    labels = {}
    for receipt in sorted((ROOT / "experiments").glob("*/*/*/*/complete.json")):
        folder = receipt.parent
        name, protocol, seed, model = folder.relative_to(ROOT / "experiments").parts
        data = pd.read_csv(folder / "predictions.csv.gz", float_precision="round_trip")
        # The graph heads and XGBoost ensemble return float32 predictions. CSV
        # carries no dtype; restore it before subtracting scalar class labels.
        if model in ("GINE", "AttentiveFP", "XGBoost"):
            data["pred"] = data.pred.astype(np.float32)
        cal, test = data[data.role == "cal"], data[data.role == "test"]
        metrics = pd.read_csv(folder / "calibration.csv")
        classification = "set_size" in metrics.columns
        minority = None
        if classification:
            entry = manifest[name]
            if name not in labels:
                labels[name] = pd.read_csv(ROOT / "data" / name, sep=entry["sep"], usecols=[entry["label"]])[entry["label"]]
            fit_rows = pd.read_csv(folder / "fit.csv.gz").source_row
            counts = np.bincount(labels[name].loc[fit_rows].astype(int), minlength=2)
            minority = int(np.argmin(counts))
            assert minority == json.loads(receipt.read_text())["minority_class"]
            assert np.array_equal(labels[name].loc[test.source_row], test.label)
        variants = {**VARIANTS, "Standard CP": ("unit", "unit"), "Normalized CP": ("base_scale", "unit"),
                    "Tanimoto Weighted CP": ("unit", "ratio_tan")}
        if classification:
            variants["Mondrian"] = ("unit", "unit")
        selected = metrics[metrics.method.isin(variants)]
        n_unbounded = None
        minority_forced = {}
        assert set(zip(selected.method, selected.level)) == {(m, level) for m in variants for level in (.8,.85,.9,.95)}
        assert len(selected) == 4 * len(variants)
        for r in selected.itertuples():
            scale, weight = variants[r.method]
            if classification:
                conditional = r.method in VARIANTS or r.method == "Mondrian"
                sets = np.column_stack([below_cutoff(cal[cal.label == c] if conditional else cal, test, scale, weight, r.level, c)
                                        for c in (0, 1)])
                covered = sets[np.arange(len(test)), test.label.to_numpy(dtype=int)]
                sizes = sets.sum(axis=1)
                if r.level == .9 and r.method in ("DecompCP-Mol", "Mondrian"):
                    class_mass = cal.loc[cal.label == minority, weight].sum()
                    forced = r.level * (class_mass + test[weight].to_numpy()) > class_mass
                    assert sets[forced, minority].all()
                    field = "n_minority_forced_full" if r.method == "DecompCP-Mol" else "n_minority_forced_mondrian"
                    minority_forced[field] = int(forced.sum())
                assert np.allclose([sizes.mean(), (sizes == 0).mean(), (sizes == 2).mean()],
                                   [r.set_size, r.empty_rate, r.full_rate]), (folder, r.method, r.level, sizes.mean(), r.set_size)
                for c in (0, 1):
                    part = covered[test.label.to_numpy() == c]
                    assert np.isclose(part.mean() if len(part) else np.nan,
                                      getattr(r, f"coverage_class_{c}"), equal_nan=True)
            else:
                covered = below_cutoff(cal, test, scale, weight, r.level, test.label)
                residual = abs(cal.label - cal.pred) / cal[scale]
                mass = cal[weight].groupby(residual).sum().sort_index()
                thresholds = r.level * (mass.sum() + test[weight].to_numpy())
                idx = mass.cumsum().searchsorted(thresholds, side="left")
                radii = np.r_[mass.index.to_numpy(), np.inf][idx] * test[scale].to_numpy()
                assert np.isclose(2 * radii.mean(), r.width), (folder, r.method, r.level, r.width)
                total = cal[weight].sum()
                unbounded = r.level * (total + test[weight].to_numpy()) > total
                assert np.isclose(unbounded.mean(), r.infinite), (folder, r.method, r.level)
                assert bool(np.isinf(r.width)) == unbounded.any()
                if r.method == "DecompCP-Mol" and r.level == .9:
                    n_unbounded = int(unbounded.sum())
            assert np.isclose(covered.mean(), r.coverage), (folder, r.method, r.level)
            assert np.isclose(abs(covered.mean() - r.level), r.coverage_gap), (folder, r.method, r.level)
            cliff = covered[test.cliff_reference.to_numpy(dtype=bool)]
            assert len(cliff) == r.cliff_n
            assert np.isclose(cliff.mean() if len(cliff) else np.nan, r.cliff_coverage, equal_nan=True), (folder, r.method, r.level)
        checks.append(dict(dataset=name, protocol=protocol, seed=seed, model=model, checked_rows=len(selected),
                           n_test=len(test),n_unbounded_90=n_unbounded,minority_class=minority,
                           n_minority_test=(test.label == minority).sum() if classification else None,
                           n_minority_cal=(cal.label == minority).sum() if classification else None,
                           **minority_forced))
    pd.DataFrame(checks).to_csv(ROOT / "records/coverage-ablation-audit.csv", index=False)
    print(len(checks), "model fits;", sum(row["checked_rows"] for row in checks), "coverage rows")


if __name__ == "__main__":
    main()
