"""Paired effect sizes, seed bootstrap intervals, and exploratory sign-flip tests by endpoint."""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
SIGNS=np.array(list(itertools.product((-1.,1.),repeat=10)))
BOOT=np.random.default_rng(20261126).integers(10,size=(4000,10))

def test(out,keys,metric,contrast,proposed,control):
    a=proposed.set_index("seed").sort_index()[metric]
    b=control.set_index("seed").sort_index()[metric]
    if list(a.index)!=list(range(10)) or not a.index.equals(b.index):
        return
    record=dict(keys,metric=metric,comparator=contrast,n=10)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        out.append(dict(record,reason="nonfinite endpoint in at least one paired seed"))
        return
    d=a.to_numpy()-b.to_numpy()
    estimate=d.mean()
    l,h=np.quantile(d[BOOT].mean(axis=1),[.025,.975])
    p=np.mean(np.abs(SIGNS@d/10)>=abs(estimate)-1e-14)
    out.append(dict(record,difference=estimate,lower=l,upper=h,p_signflip=p,reason=""))

def main():
    out=[]
    coverage=pd.read_csv(ROOT/"tables/coverage-per-seed.csv")
    for key,g in coverage[coverage.level==.9].groupby(["dataset","protocol","base"]):
        ref=g[g.method=="DecompCP-Mol"]
        for control in ("Standard CP","No density ratio","No cliff"):
            other=g[g.method==control]
            for metric in (("coverage_gap","minority_coverage","set_size","empty_rate") if g.classification.iloc[0] else ("coverage_gap","width","cliff_coverage")):
                test(out,dict(zip(["dataset","protocol","base"],key),family="calibration",budget=np.nan),metric,control,ref,other)
    table=pd.read_csv(ROOT/"tables/table3-per-seed.csv")
    for key,g in table.groupby(["dataset","protocol","base","budget"]):
        ref=g[g.method=="DecompCP-Mol"]
        for control in ("Ensemble","Single risk score","Tanimoto"):
            for metric in ("aurc","fixed_recall","quartile_recall","mean_rejected_structural_novelty"):
                test(out,dict(zip(["dataset","protocol","base","budget"],key),family="triage"),metric,control,ref,g[g.method==control])
    results=pd.DataFrame(out)
    results["p_holm"]=np.nan
    for _,g in results.dropna(subset=["p_signflip"]).groupby(["dataset","protocol","base","family","metric","budget"],dropna=False):
        ordered=g.p_signflip.sort_values(kind="stable")
        adjusted=np.minimum(1,np.maximum.accumulate(ordered.to_numpy()*np.arange(len(g),0,-1)))
        results.loc[ordered.index,"p_holm"]=adjusted
    results.to_csv(ROOT/"tables/paired-seed-inference.csv",index=False)
    print(len(results),"exploratory metric-comparator rows with ten matched seeds")
if __name__=="__main__":
    main()

