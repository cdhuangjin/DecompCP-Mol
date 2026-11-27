"""Load completed graph checkpoints on CPU and replay deterministic output heads."""
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Batch

from graph_models import Net, graph

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    results = []
    for entry in json.loads((ROOT / "records/manifest.json").read_text()):
        dataset = entry["file"]
        receipts = sorted(p for p in (ROOT / "experiments" / dataset).glob("*/*/*/complete.json")
                          if p.parent.name in ("GINE", "AttentiveFP"))
        if not receipts:
            continue
        mols = pd.read_csv(ROOT / "splits" / dataset / "molecules.csv").set_index("source_row")
        raw = pd.read_csv(ROOT / "data" / dataset, sep=entry["sep"])
        with np.load(ROOT / "features" / (dataset + ".npz")) as archive:
            feature_rows, features = archive["row"], archive["x"]
        np.testing.assert_array_equal(feature_rows, mols.index)
        positions = pd.Series(np.arange(len(feature_rows)), index=feature_rows)
        for receipt in receipts:
            folder = receipt.parent
            meta = json.loads(receipt.read_text())
            state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
            fit = pd.read_csv(folder / "fit.csv.gz").source_row
            indices = positions.loc[fit].to_numpy()
            key = hashlib.sha256(indices.tobytes() + entry["sha256"].encode() + features[indices].tobytes()).hexdigest()
            assert key == state["key"] == meta["input_hash"] and state["epoch"] == 30, folder
            net = Net(meta["model"]).eval()
            net.load_state_dict(state["net"], strict=True)
            frame = pd.read_csv(folder / "predictions.csv.gz")
            samples = []
            for role in ("cal", "test"):
                cohort = frame[frame.role == role].sort_values("source_row")
                samples.append(cohort.iloc[np.linspace(0,len(cohort)-1,min(8,len(cohort)),dtype=int)])
            sample = pd.concat(samples)
            batch = Batch.from_data_list([graph(Chem.MolFromSmiles(s)) for s in mols.loc[sample.source_row,"smiles"]])
            output, _ = net(batch)
            mean, scale = 0., 1.
            if meta["minority_class"] is None:
                y = raw.loc[fit,entry["label"]].to_numpy()
                mean, scale = y.mean(), max(1e-6,y.std())
            expected = np.sort(output[:,1:].numpy()*scale+mean,axis=1)
            stored = sample[["qlo","qhi"]].to_numpy()
            np.testing.assert_allclose(expected, stored, rtol=2e-5, atol=2e-5, err_msg=str(folder))
            results.append(dict(dataset=dataset,protocol=meta["protocol"],seed=meta["seed"],model=meta["model"],
                                epoch=state["epoch"],molecules=len(sample),max_abs_error=np.max(abs(expected-stored))))
    table = pd.DataFrame(results)
    table.to_csv(ROOT / "records/graph-checkpoint-replay.csv", index=False)
    print(len(table), "checkpoints;", table.molecules.sum(), "molecule predictions;", table.max_abs_error.max(), "maximum error")


if __name__ == "__main__":
    main()
