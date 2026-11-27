"""Evaluate local sensitivity against fixed MoleculeACE cliff annotations, using completed cases only."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata,spearmanr
from sklearn.metrics import average_precision_score,roc_auc_score
from triage import ordering

ROOT=Path(__file__).resolve().parents[1]
def rank_corr(a,b):
    if np.ptp(a)==0 or np.ptp(b)==0:
        return np.nan
    return spearmanr(a,b).statistic

def case(folder,raw):
    d=pd.read_csv(folder/"predictions.csv.gz")
    t=d[d.role=="test"].reset_index(drop=True)
    labels=raw.loc[t.source_row,"cliff_mol"].to_numpy().astype(bool)
    assert np.array_equal(t.cliff_reference.to_numpy(),labels)
    assert np.allclose(t.label.to_numpy(),raw.loc[t.source_row,"y [pEC50/pKi]"].to_numpy())
    key=dict(zip(("dataset","protocol","seed","model"),folder.relative_to(ROOT/"experiments").parts))
    key["seed"]=int(key["seed"])
    risk=t.cliff.to_numpy()
    novelty=t.novelty.to_numpy()
    error=np.abs(t.label.to_numpy()-t.pred.to_numpy())
    common=dict(key,n=len(t),n_positive=int(labels.sum()),prevalence=labels.mean(),
                novelty_cliff_rho=rank_corr(novelty,risk),cliff_error_rho=rank_corr(risk,error),
                novelty_error_rho=rank_corr(novelty,error),available_variants=(t.n_variants>0).mean())
    row=dict(common)
    for score,v in (("cliff",risk),("novelty",novelty),("roughness",t.rough),("perturbation",t.perturbation)):
        row[score+"_auroc"]=roc_auc_score(labels,v) if labels.any() and not labels.all() else np.nan
        row[score+"_ap"]=average_precision_score(labels,v) if labels.any() else np.nan
    row["cliff_ap_minus_prevalence"]=row["cliff_ap"]-row["prevalence"]
    row["cliff_minus_novelty_auroc"]=row["cliff_auroc"]-row["novelty_auroc"]
    row["cliff_minus_roughness_auroc"]=row["cliff_auroc"]-row["roughness_auroc"]
    # Test-label-free zone assignment; compare to public annotations only after routing.
    # triage.csv uses only the unseen-scaffold test subset on Butina splits.
    subset=t[~t.known].reset_index(drop=True)
    truth=raw.loc[subset.source_row,"cliff_mol"].to_numpy().astype(bool)
    allocations=pd.read_csv(folder/"triage.csv")
    zones=[]
    for r in allocations[allocations.method=="DecompCP-Mol"].itertuples():
        rank,codes=ordering(subset.novelty.to_numpy(),subset.cliff.to_numpy(),r.dual_budget_novelty_fraction,subset.source_row.to_numpy())
        n=int(len(rank)*r.budget)
        assignment=np.ones(len(rank),int)
        assignment[rank[:n]]=codes[:n]
        assert len(rank)==r.n and (assignment==2).sum()==r.zone2 and (assignment==3).sum()==r.zone3
        for zone in (1,2,3):
            mask=assignment==zone
            zones.append(dict(key,budget=r.budget,zone=zone,n_stream=len(rank),n_zone=int(mask.sum()),
                              n_cliff_in_stream=int(truth.sum()),n_cliff_in_zone=int(truth[mask].sum()),
                              precision=truth[mask].mean() if mask.any() else np.nan,
                              recall=truth[mask].sum()/truth.sum() if truth.any() else np.nan))
    return row,zones

def main():
    rows=[]; routes=[]
    for entry in json.loads((ROOT/"records/manifest.json").read_text()):
        if "published_cliff_fraction" not in entry:
            continue
        ds=entry["file"]
        raw=pd.read_csv(ROOT/"data"/ds,usecols=["cliff_mol","y [pEC50/pKi]"])
        for receipt in sorted((ROOT/"experiments"/ds).glob("*/*/*/complete.json")):
            row,zones=case(receipt.parent,raw)
            rows.append(row)
            routes.extend(zones)
    per_seed=pd.DataFrame(rows)
    out=ROOT/"tables"
    per_seed.to_csv(out/"moleculeace-score-validation.csv",index=False)
    pd.DataFrame(routes).to_csv(out/"moleculeace-route-validation.csv",index=False)
    means=[]
    blocks=0
    groups=["dataset","protocol","model"]
    draws=np.random.default_rng(20261126).integers(10,size=(4000,10))
    for keys,g in per_seed.groupby(groups):
        g=g.sort_values("seed")
        if g.seed.tolist()!=list(range(10)):
            continue
        blocks+=1
        for metric in ("novelty_cliff_rho","cliff_error_rho","novelty_error_rho","cliff_auroc","novelty_auroc",
                       "roughness_auroc","perturbation_auroc","cliff_ap","prevalence","cliff_ap_minus_prevalence",
                       "cliff_minus_novelty_auroc","cliff_minus_roughness_auroc","available_variants"):
            v=g[metric].to_numpy()
            ok=np.isfinite(v)
            lo,hi=np.quantile(v[draws].mean(axis=1),[.025,.975]) if ok.all() else (np.nan,np.nan)
            means.append(dict(zip(groups,keys),metric=metric,valid_seeds=int(ok.sum()),
                              mean=v[ok].mean() if ok.any() else np.nan,ci_low=lo,ci_high=hi))
    pd.DataFrame(means).to_csv(out/"moleculeace-ten-seed-validation.csv",index=False)
    print(len(rows),"validated fits;",blocks,"complete ten-seed blocks")
if __name__=="__main__":
    main()
