"""Check label use in the local cliff score and in budget assignment on actual held-out molecules."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
from triage import triage

ROOT=Path(__file__).resolve().parents[1]
GEN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
def recalculate(fps,fit,query,masked):
    left,right=np.triu_indices(10,1)
    training=[fps[i] for i in fit]
    scores=[]
    for idx in query:
        similarity=DataStructs.BulkTanimotoSimilarity(fps[idx],training)
        nearest=fit[np.argsort(-np.asarray(similarity),kind="stable")[:10]]
        assert np.isfinite(masked[nearest]).all()
        v=np.array([DataStructs.TanimotoSimilarity(fps[nearest[a]],fps[nearest[b]]) for a,b in zip(left,right)])
        scores.append(np.median(np.abs(masked[nearest[left]]-masked[nearest[right]])/np.maximum(.05,1-v)))
    return np.array(scores)

def main():
    RDLogger.DisableLog("rdApp.warning")
    records=[]
    for entry in json.loads((ROOT/"records/manifest.json").read_text()):
        data=entry["file"]
        raw=pd.read_csv(ROOT/"data"/data,sep=entry["sep"],usecols=[entry["label"]])
        mol=pd.read_csv(ROOT/"splits"/data/"molecules.csv")
        receipts=sorted((ROOT/"experiments"/data/"scaffold_new"/"0").glob("*/complete.json"))
        if not receipts:
            continue
        fps={m.source_row:GEN.GetFingerprint(Chem.MolFromSmiles(m.smiles)) for m in mol.itertuples()}
        first=receipts[0].parent
        fit=pd.read_csv(first/"fit.csv.gz").source_row.to_numpy()
        source=pd.read_csv(first/"predictions.csv.gz",usecols=["source_row"]).source_row.to_numpy()
        assert not np.intersect1d(fit,source).size
        masked=np.full(len(raw),np.nan)
        masked[fit]=raw.iloc[fit][entry["label"]]
        expected=recalculate(fps,fit,source,masked)
        for receipt in receipts:
            folder=receipt.parent
            assert np.array_equal(fit,pd.read_csv(folder/"fit.csv.gz").source_row)
            frame=pd.read_csv(folder/"predictions.csv.gz",float_precision="round_trip")
            assert np.array_equal(frame.source_row,source)
            error=float(np.max(np.abs(expected-frame.rough)))
            assert np.allclose(expected,frame.rough,atol=1e-10,rtol=1e-10)
            cls=json.loads(receipt.read_text())["minority_class"] is not None
            test=frame.role=="test"
            baseline=triage(frame,cls)
            changed=frame.copy()
            changed.loc[test,"label"]=np.random.default_rng(919).permutation(frame.loc[test,"label"].to_numpy())
            rerun=triage(changed,cls)
            keys=["budget","method","rejected","fixed_rejected","quartile_rejected","zone2","zone3","dual_budget_novelty_fraction"]
            pd.testing.assert_frame_equal(baseline[keys],rerun[keys],check_exact=True)
            records.append(dict(dataset=data,model=receipt.parent.name,protocol="scaffold_new",seed=0,
                                train_labels_visible=len(fit),labels_masked=len(raw)-len(fit),n_queries=len(source),
                                max_abs_roughness_difference=error,test_labels_permuted=int(test.sum()),
                                unchanged_routing_rows=len(baseline)))
    pd.DataFrame(records).to_csv(ROOT/"records/heldout-label-audit.csv",index=False)
    print(len(records),"model cases,",len({r["dataset"] for r in records}),"datasets")
if __name__=="__main__":
    main()
