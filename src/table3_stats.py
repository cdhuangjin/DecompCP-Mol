"""Compute Table 3 means and paired differences only from complete ten-seed blocks."""
from pathlib import Path
import numpy as np
import pandas as pd
from features import ROOT

KEY=["dataset","protocol","base","budget","method","route"]
METRICS=["novelty_mean","score_novelty_spearman","fixed_purity","fixed_recall","quartile_purity","quartile_recall",
         "new_scaffold_purity","new_scaffold_recall","aurc","retained_rmse","retained_auroc"]
def summarize():
    out=ROOT/"tables"
    routes=pd.read_csv(out/"table3-route-details.csv")
    raw=pd.read_csv(out/"table3-per-seed.csv")
    keys=KEY[:-1]+["seed"]
    data=routes.merge(raw[keys+["aurc","retained_rmse","retained_auroc"]],on=keys,validate="many_to_one")
    data.loc[data.route!="all_review",["aurc","retained_rmse","retained_auroc"]]=np.nan
    rows=[]
    paired=[]
    draws=np.random.default_rng(20261126).integers(0,10,(4000,10))
    for k,g in data.groupby(KEY):
        g=g.sort_values("seed")
        if g.seed.tolist()!=list(range(10)):
            continue
        for metric in METRICS:
            v=g[metric].to_numpy()
            valid=np.isfinite(v)
            record=dict(zip(KEY,k),metric=metric,valid_seeds=sum(valid),mean=np.nan,ci_low=np.nan,ci_high=np.nan)
            if valid.any():
                record["mean"]=v[valid].mean()
            if valid.all():
                record["ci_low"],record["ci_high"]=np.quantile(v[draws].mean(axis=1),[.025,.975])
            rows.append(record)
            if k[-2]!="DecompCP-Mol" or k[-1]!="all_review":
                continue
            same=data[(data.dataset==k[0])&(data.protocol==k[1])&(data.base==k[2])&(data.budget==k[3])&(data.route==k[-1])]
            for comparator,base in same.groupby("method"):
                if comparator==k[-2] or base.seed.nunique()!=10:
                    continue
                diff=v-base.sort_values("seed")[metric].to_numpy()
                if np.isfinite(diff).all():
                    lo,hi=np.quantile(diff[draws].mean(axis=1),[.025,.975])
                    paired.append(dict(zip(KEY,k),metric=metric,comparator=comparator,difference=diff.mean(),ci_low=lo,ci_high=hi))
    pd.DataFrame(rows).to_csv(out/"table3-ten-seed-means.csv",index=False)
    pd.DataFrame(paired).to_csv(out/"table3-paired-differences.csv",index=False)

if __name__=="__main__":
    summarize()
