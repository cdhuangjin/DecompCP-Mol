"""Recompute the primary Table 3 cohort sizes from the frozen splits and molecular structures."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

ROOT = Path(__file__).resolve().parents[1]


def main():
    summary = pd.read_csv(ROOT / "tables/table3-per-seed.csv")
    summary = summary[summary.protocol == "scaffold_new"]
    fields = ["dataset", "seed", "n", "n_known", "fixed_total", "quartile_total", "extreme_q25_cutoff"]
    denominators = summary[fields].drop_duplicates().set_index(["dataset", "seed"])
    assert denominators.index.is_unique
    manifest = json.loads((ROOT / "records/manifest.json").read_text())
    expected = {(entry["file"], seed) for entry in manifest for seed in range(10)}
    assert set(denominators.index) == expected, "Missing or unexpected primary test cohort"
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []
    for name, block in denominators.groupby(level="dataset"):
        folder = ROOT / "splits" / name
        structures = pd.read_csv(folder / "molecules.csv").set_index("source_row").smiles.map(Chem.MolFromSmiles)
        fps = structures.map(generator.GetFingerprint)
        scaffolds = structures.map(lambda mol: MurckoScaffoldSmiles(mol=mol))
        assignments = pd.read_csv(folder / "assignments.csv.gz")
        seeds = assignments[assignments.protocol == "scaffold_new"].groupby("seed")
        assert sorted(seeds.groups) == list(range(10))
        for seed, split in seeds:
            fit = split.loc[split.role == "fit", "source_row"]
            test = split.loc[split.role.str.startswith("test"), "source_row"]
            assert not set(scaffolds.loc[fit]).intersection(scaffolds.loc[test])
            train_fps = fps.loc[fit].tolist()
            similarity = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, train_fps)) for fp in fps.loc[test]])
            cutoff = np.quantile(similarity, .25)
            fixed, quartile = (similarity <= .4).sum(), (similarity <= cutoff).sum()
            actual = block.loc[(name, seed)]
            assert (actual.n, actual.n_known, actual.fixed_total, actual.quartile_total) == (len(test), 0, fixed, quartile)
            np.testing.assert_allclose(actual.extreme_q25_cutoff, cutoff, rtol=0, atol=1e-14)
            rows.append(dict(dataset=name, seed=seed, n=len(test), fixed_count=fixed, fixed_share=fixed/len(test),
                             quartile_cutoff=cutoff, quartile_count=quartile, quartile_share=quartile/len(test)))
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / "tables/table3-primary-cohort-sizes.csv", index=False)
    print(result.groupby("dataset")[["fixed_share","quartile_share"]].mean().round(3))


if __name__ == "__main__":
    main()
