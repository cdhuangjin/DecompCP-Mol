"""Collect coverage summaries from completed, matched ten-seed experiments."""
from pathlib import Path
import json
from qrf import predictions
from conformal import weighted_cutoff
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
KEY=["dataset","protocol","base","method","level"]
def collect():
    pieces=[]
    associations=[]
    for receipt in (ROOT/"experiments").glob("*/*/*/*/complete.json"):
        dataset,protocol,seed,base=receipt.parent.relative_to(ROOT/"experiments").parts
        meta=json.loads(receipt.read_text())
        rows=pd.read_csv(receipt.parent/"calibration.csv")
        cls=meta["minority_class"] is not None
        if base=="RF" and not cls:
            frame=predictions(receipt.parent)
            c=frame[frame.role=="cal"]
            t=frame[frame.role=="test"]
            cutoff=weighted_cutoff(np.maximum(c.qlo-c.label,c.label-c.qhi),c.unit,t.unit,.1)
            lo,hi=t.qlo-cutoff,t.qhi+cutoff
            covered=(lo<=t.label)&(t.label<=hi)
            mask=rows.method=="CQR"
            rows.loc[mask,["coverage","coverage_gap","cliff_coverage","width","infinite"]]=[covered.mean(),abs(covered.mean()-.9),covered[t.cliff_reference].mean(),np.maximum(0,hi-lo).mean(),np.isinf(hi-lo).mean()]
        if cls:
            rows["minority_coverage"]=rows[f"coverage_class_{meta['minority_class']}"]
        rows=rows.assign(dataset=dataset,protocol=protocol,seed=int(seed),base=base,classification=cls)
        pieces.append(rows)
        associations.append(dict(dataset=dataset,protocol=protocol,seed=int(seed),base=base,
                                 score_spearman=meta["rho"],n_test=meta["n_test"]))
    allrows=pd.concat(pieces,ignore_index=True)
    out=ROOT/"tables"
    allrows.to_csv(out/"coverage-per-seed.csv",index=False)
    pd.DataFrame(associations).to_csv(out/"novelty-cliff-correlation.csv",index=False)
    means=[]
    pairs=[]
    for keys,g in allrows.groupby(KEY):
        if set(g.seed)!=set(range(10)) or len(g)!=10:
            continue
        s=g.sort_values("seed")
        metrics=["coverage","coverage_gap","cliff_coverage"]
        metrics+=["minority_coverage","set_size","empty_rate","full_rate"] if s.classification.iloc[0] else ["width","infinite"]
        record=dict(zip(KEY,keys),classification=bool(s.classification.iloc[0]),n_seeds=10)
        for metric in metrics:
            values=s[metric].to_numpy()
            record[metric]=np.mean(values)
            record[metric+"_defined_seeds"]=int((~np.isnan(values)).sum())
        means.append(record)
        if keys[3]!="DecompCP-Mol" or keys[4]!=.9:
            continue
        controls=allrows[(allrows.dataset==keys[0])&(allrows.protocol==keys[1])&(allrows.base==keys[2])&(allrows.level==keys[4])]
        for control in ("Standard CP","No density ratio","No cliff"):
            comparator=controls[controls.method==control].sort_values("seed")
            if comparator.seed.tolist()!=list(range(10)):
                continue
            diff=s.coverage_gap.to_numpy()-comparator.coverage_gap.to_numpy()
            indices=np.random.default_rng(20261126).integers(10,size=(4000,10))
            lo,hi=np.quantile(diff[indices].mean(axis=1),[.025,.975])
            pairs.append(dict(zip(KEY,keys),comparator=control,gap_difference=diff.mean(),ci_low=lo,ci_high=hi))
    ten=pd.DataFrame(means)
    for cls,filename in ((False,"table1-regression"),(True,"table2-classification")):
        ten[(ten.classification==cls)&(ten.level==.9)].dropna(axis=1,how="all").to_csv(out/(filename+".csv"),index=False)
    ten.to_csv(out/"coverage-ten-seed-curves.csv",index=False)
    pd.DataFrame(pairs).to_csv(out/"table4-coverage-ablations.csv",index=False)
    print(len(pieces),"completed fits;",len(ten),"complete method x level blocks")
if __name__=="__main__":
    collect()

