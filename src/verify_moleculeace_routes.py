"""Audit MoleculeACE route counts against the saved molecule-level decisions."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIT = ["dataset", "protocol", "seed", "model"]
KEY = [*FIT, "budget"]


def main():
    manifest = json.loads((ROOT / "records/manifest.json").read_text())
    labels = {
        e["file"]: pd.read_csv(ROOT / "data" / e["file"], usecols=["cliff_mol"]).cliff_mol
        for e in manifest if "published_cliff_fraction" in e
    }
    tables = ROOT / "tables"
    archived = pd.read_csv(tables / "moleculeace-route-validation.csv")
    assert not archived.duplicated(KEY + ["zone"]).any()
    parts = []
    for block in pd.read_csv(tables / "table3-zones.csv.gz", chunksize=100_000):
        subset = block[block.dataset.isin(labels)].rename(columns={"base": "model"})
        if subset.empty:
            continue
        subset = subset.copy()
        for name, group in subset.groupby("dataset"):
            subset.loc[group.index, "cliff"] = labels[name].loc[group.source_row].to_numpy(dtype=int)
        parts.append(subset)
    decisions = pd.concat(parts, ignore_index=True)
    assert decisions.zone.isin([1, 2, 3]).all()
    assert not decisions.duplicated(KEY + ["source_row"]).any()
    totals = decisions.groupby(KEY).cliff.agg(n_stream="size", n_cliff_in_stream="sum")
    counts = decisions.groupby(KEY + ["zone"]).cliff.agg(n_zone="size", n_cliff_in_zone="sum").reset_index()
    full = totals.reset_index().merge(pd.DataFrame({"zone": [1, 2, 3]}), how="cross")
    full = full.merge(counts, how="left", on=KEY + ["zone"], validate="one_to_one")
    full[["n_zone", "n_cliff_in_zone"]] = full[["n_zone", "n_cliff_in_zone"]].fillna(0).astype(int)
    checked = archived.merge(full, on=KEY + ["zone"], suffixes=("_reported", "_replay"), validate="one_to_one")
    table3_fits = set(decisions[FIT].drop_duplicates().itertuples(index=False, name=None))
    archived_fits = set(archived[FIT].drop_duplicates().itertuples(index=False, name=None))
    assert len(checked) == 9 * len(table3_fits & archived_fits)
    for field in ("n_stream", "n_cliff_in_stream", "n_zone", "n_cliff_in_zone"):
        np.testing.assert_array_equal(checked[field+"_reported"], checked[field+"_replay"])
    for metric, denominator in (("precision", "n_zone"), ("recall", "n_cliff_in_stream")):
        den = checked[denominator+"_replay"]
        ratio = checked.n_cliff_in_zone_replay / den.where(den > 0)
        np.testing.assert_allclose(checked[metric], ratio, equal_nan=True)
    print(f"{len(checked)} route records verified across {len(table3_fits & archived_fits)} common fits")
    print(f"{len(table3_fits ^ archived_fits)} fits await alignment between aggregation snapshots")


if __name__ == "__main__":
    main()
