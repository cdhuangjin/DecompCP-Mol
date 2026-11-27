"""Replay archived chemical shift weights from structural features and saved distances."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from rdkit import DataStructs
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]


def replay(features, domains, seed):
    logits = np.empty(len(domains))
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for train, hold in splits.split(features, domains):
        scaler = StandardScaler().fit(features[train])
        model = LogisticRegression(class_weight="balanced", max_iter=500)
        model.fit(scaler.transform(features[train]), domains[train])
        logits[hold] = model.decision_function(scaler.transform(features[hold]))
    return np.exp(np.clip(logits, np.log(.05), np.log(20)))


def main():
    rows = []
    manifest = json.loads((ROOT / "records/manifest.json").read_text())
    for entry in manifest:
        name = entry["file"]
        with np.load(ROOT / "features" / (name + ".npz")) as saved:
            fps = {i: DataStructs.CreateFromBinaryText(bits.tobytes())
                   for i, bits in zip(saved["row"], np.packbits(saved["x"], axis=1))}
        reconstructed = {}
        for receipt in sorted((ROOT / "experiments" / name).glob("*/*/*/complete.json")):
            protocol, seed, model = receipt.parent.relative_to(ROOT / "experiments" / name).parts
            folder = receipt.parent
            frame = pd.read_csv(folder / "predictions.csv.gz", float_precision="round_trip",
                                usecols=["source_row", "role", "distance", "ratio", "ratio_tan"])
            fit = pd.read_csv(folder / "fit.csv.gz").source_row.to_numpy()
            key = (protocol, seed)
            if key not in reconstructed:
                reference = [fps[i] for i in fit]
                novelty = []
                for source_row in frame.source_row:
                    similarity = DataStructs.BulkTanimotoSimilarity(fps[source_row], reference)
                    nearest = np.partition(similarity, -10)[-10:]
                    novelty.append(1 - nearest.mean())
                reconstructed[key] = (fit, frame.source_row.to_numpy(), np.asarray(novelty))
            previous_fit, query, novelty = reconstructed[key]
            np.testing.assert_array_equal(fit, previous_fit)
            np.testing.assert_array_equal(frame.source_row, query)
            distance = frame.distance.to_numpy()
            if model in ("GINE", "AttentiveFP", "XGBoost", "RF"):
                distance = distance.astype(np.float32)
            features = np.column_stack([novelty, distance])
            domains = frame.role.eq("test").to_numpy(dtype=float)
            observed = frame[["ratio", "ratio_tan"]].to_numpy()
            expected = np.column_stack([replay(features, domains, int(seed)),
                                        replay(features[:, :1], domains, int(seed))])
            assert np.min(observed) >= .05 - 1e-14 and np.max(observed) <= 20 + 1e-14, folder
            np.testing.assert_allclose(expected, observed, atol=1e-8, rtol=1e-7, err_msg=str(folder))
            rows.append(dict(dataset=name, protocol=protocol, seed=int(seed), model=model, queries=len(frame),
                             max_abs_error=np.abs(expected-observed).max(), clipped_low=np.isclose(observed[:,0],.05).sum(),
                             clipped_high=np.isclose(observed[:,0],20).sum()))
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "records/density-weight-replay.csv", index=False)
    print(len(table), "fits;", table.queries.sum(), "weights per scheme;",
          table.max_abs_error.max(), "maximum absolute replay error")


if __name__ == "__main__":
    main()
