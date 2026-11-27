"""Audit the frozen splits directly from the archived source structures."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit.ML.Cluster import Butina

ROOT = Path(__file__).resolve().parents[1]
PROTOCOLS = ("scaffold_new", "scaffold_known", "butina")


def main():
    RDLogger.DisableLog("rdApp.warning")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []
    for entry in json.loads((ROOT / "records/manifest.json").read_text()):
        name = entry["file"]
        folder = ROOT / "splits" / name
        raw = pd.read_csv(ROOT / "data" / name, sep=entry["sep"])
        stored = pd.read_csv(folder / "molecules.csv").set_index("source_row")
        assert stored.index.is_unique, name
        assigned = pd.read_csv(folder / "assignments.csv.gz")
        expected = {}
        structures = {}
        seen = set()
        for source_row, smiles, target in raw[[entry["smiles"], entry["label"]]].itertuples():
            mol = Chem.MolFromSmiles(str(smiles))
            canonical = Chem.MolToSmiles(mol) if mol is not None else None
            if not canonical or not np.isfinite(target) or canonical in seen:
                continue
            seen.add(canonical)
            expected[source_row] = canonical
            structures[source_row] = mol
        assert stored.smiles.to_dict() == expected, name
        excluded = json.loads((folder / "exclusions.json").read_text())
        assert len(excluded) == len(raw) - len(expected) and set(excluded) == set(raw.index) - expected.keys()
        fps = {i: generator.GetFingerprint(Chem.MolFromSmiles(s)) for i, s in expected.items()}
        scaffold = {i: MurckoScaffoldSmiles(mol=mol) for i, mol in structures.items()}
        source_rows = list(expected)
        fingerprints = list(fps.values())
        # Butina uses thresholded neighbor membership. A byte matrix preserves
        # that membership and avoids allocating a dense float64 distance matrix.
        adjacent_distances = np.zeros((len(fps), len(fps)), dtype=np.uint8)
        for i, fingerprint in enumerate(fingerprints):
            outside = 1 - np.asarray(DataStructs.BulkTanimotoSimilarity(fingerprint, fingerprints[:i])) > .6
            adjacent_distances[i, :i] = outside
            adjacent_distances[:i, i] = outside
        clusters = Butina.ClusterData(adjacent_distances, len(fps), .6, isDistData=True)
        del adjacent_distances
        cluster_by_row = {source_rows[i]: key for key, members in enumerate(clusters) for i in members}
        groups = assigned.groupby(["protocol", "seed"])
        assert set(groups.groups) == {(p, s) for p in PROTOCOLS for s in range(10)}
        for (protocol, seed), group in groups:
            assert group.source_row.is_unique and set(group.source_row) == expected.keys()
            assert set(group.role) <= {"fit", "cal", "test", "buffer"}
            fit, cal, test, buffer = [group.loc[group.role.eq(role), "source_row"].tolist()
                                      for role in ("fit", "cal", "test", "buffer")]
            assert fit and cal and test
            overlap = np.nan
            if protocol == "butina":
                fit_c, cal_c, hold_c = ({cluster_by_row[i] for i in role} for role in (fit, cal, test + buffer))
                assert fit_c.isdisjoint(cal_c | hold_c) and cal_c.isdisjoint(hold_c), (name, seed)
                ref = [fps[i] for i in fit]
                out = [max(DataStructs.BulkTanimotoSimilarity(fps[i], ref)) for i in test + buffer]
                overlap = max(out[:len(test)])
                assert overlap <= .4 and all(value > .4 for value in out[len(test):]), (name, seed)
            else:
                assert not buffer
                fit_s, cal_s, test_s = ({scaffold[i] for i in role} for role in (fit, cal, test))
                assert test_s.isdisjoint(fit_s | cal_s), (name, seed)
                if protocol == "scaffold_new":
                    assert cal_s.isdisjoint(fit_s), (name, seed)
                else:
                    assert cal_s <= fit_s, (name, seed)
            rows.append(dict(dataset=name, protocol=protocol, seed=seed, fit=len(fit), cal=len(cal),
                             test=len(test), buffer=len(buffer), maximum_butina_test_fit_similarity=overlap,
                             verified_butina_clusters=len(clusters) if protocol=="butina" else None))
    report = pd.DataFrame(rows)
    report.to_csv(ROOT / "records/structural-split-verification.csv", index=False)
    print(f"{len(report)} frozen splits verified; max Butina test-fit Tanimoto: "
          f"{report.maximum_butina_test_fit_similarity.max():.3f}")


if __name__ == "__main__":
    main()
