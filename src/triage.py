"""Paired review budgets. Test novelty is measured relative to model fitting molecules only."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

def mixed_stream(fit,cal,test,scaffold,seed):
    rng=np.random.default_rng(seed+97531)
    candidates=[]
    groups={}
    for index in fit:
        groups.setdefault(scaffold[index],[]).append(index)
    for name in sorted(groups):
        members=groups[name]
        candidates.extend(rng.permutation(members)[1:])
    k=min(len(test)//2,len(candidates))
    if not k:
        raise ValueError("No matched known and new scaffold cases")
    known=rng.choice(candidates,k,replace=False)
    novel=rng.choice(test,k,replace=False)
    fit=np.setdiff1d(fit,known)
    test=rng.permutation(np.r_[known,novel])
    assert np.isin(scaffold[test],scaffold[fit]).sum()==k
    assert not np.intersect1d(fit,test).size and not np.intersect1d(cal,test).size
    return fit,cal,test

def ordering(nov,cliff,fraction,tie):
    # Weighted fair allocation of successive review slots; tie-breaker uses no labels.
    a=np.lexsort((tie,-nov))
    b=np.lexsort((tie,-cliff))
    selected=set()
    order=[]
    zones=[]
    ptr=[0,0]
    for i in range(1,len(nov)+1):
        is_novel=int(np.floor(i*fraction+.5))>int(np.floor((i-1)*fraction+.5))
        side=0 if is_novel else 1
        rank=a if is_novel else b
        while rank[ptr[side]] in selected:
            ptr[side]+=1
        j=rank[ptr[side]]
        selected.add(j)
        order.append(j)
        zones.append(3 if is_novel else 2)
    return np.asarray(order),np.asarray(zones)

def safe_mean(values):
    return float(np.mean(values)) if len(values) else np.nan

def triage(frame, classification):
    rows=[]
    cal=frame[frame.role=="cal"].reset_index(drop=True)
    test=frame[frame.role=="test"].reset_index(drop=True)
    if test.empty:
        return pd.DataFrame()
    for data in (cal,test):
        pred=data.pred.to_numpy()
        label=data.label.to_numpy()
        data["loss"]=(label!=(pred>=.5)).astype(float) if classification else (label-pred)**2
    cliff_percentile=np.searchsorted(np.sort(cal.cliff.to_numpy()),test.cliff.to_numpy(),side="right")/(len(cal)+1)
    test["single_risk"]=(test.novelty.to_numpy()+cliff_percentile)/2
    for budget in (.1,.2,.3):
        k=int(budget*len(cal))
        gains=[]
        for frac in (0,.25,.5,.75,1):
            order,_=ordering(cal.novelty.to_numpy(),cal.cliff.to_numpy(),frac,cal.source_row.to_numpy())
            reviewed=order[:k]
            # Two equally weighted objectives: error captured and structural novelty recall.
            high=cal.max_distance.to_numpy()>=np.quantile(cal.max_distance,.75)
            gains.append(cal.loss.to_numpy()[reviewed].sum()/max(1e-12,cal.loss.sum())+
                         high[reviewed].sum()/max(1,high.sum()))
        frac=(0,.25,.5,.75,1)[int(np.argmax(gains))]
        for method in ("Standard CP","CQR","Ensemble","Tanimoto","Single risk score","DecompCP-Mol"):
            if method=="CQR" and classification:
                continue
            tie=test.source_row.to_numpy()
            if method=="DecompCP-Mol":
                rank,zones=ordering(test.novelty.to_numpy(),test.cliff.to_numpy(),frac,tie)
                score=np.empty(len(rank))
                score[rank]=np.arange(len(rank),0,-1)
            else:
                score=test[{"Standard CP":"standard_score","CQR":"cqr_width",
                            "Ensemble":"sigma","Tanimoto":"max_distance","Single risk score":"single_risk"}[method]].to_numpy()
                rank=np.lexsort((tie,-score))
                zones=np.zeros(len(rank),dtype=int)
            n=len(test)
            limit=int(budget*n)
            rev,keep=rank[:limit],rank[limit:]
            dist=test.max_distance.to_numpy()
            sim=1-dist
            # Store similarity directly for the inclusive cutoff (avoid cancellation at 0.4).
            similar=test.max_similarity.to_numpy()
            retained=test.iloc[keep]
            risks=np.cumsum(test.loss.to_numpy()[rank[::-1]])/np.arange(1,n+1)
            row=dict(method=method,budget=budget,n=n,rejected=limit,
                     n_known=int(test.known.sum()),novelty_share_new=safe_mean(~test.known.to_numpy()[rev]),
                     retained_rmse=np.nan if classification else np.sqrt(retained.loss.mean()),
                     retained_auroc=roc_auc_score(retained.label,retained.pred) if classification and retained.label.nunique()==2 else np.nan,
                     aurc=risks.mean(),mean_rejected_structural_novelty=safe_mean(dist[rev]),
                     score_novelty_spearman=spearmanr(score,dist).statistic if np.unique(score).size>1 and np.unique(dist).size>1 else np.nan,
                     extreme_q25_cutoff=np.quantile(similar,.25),dual_budget_novelty_fraction=frac if method=="DecompCP-Mol" else np.nan,
                     zone2=int((zones[:limit]==2).sum()),zone3=int((zones[:limit]==3).sum()))
            for label,mask in (("fixed",similar<=.4),("quartile",similar<=row["extreme_q25_cutoff"])):
                row.update({f"{label}_total":int(mask.sum()),f"{label}_rejected":int(mask[rev].sum()),
                            f"{label}_recall":mask[rev].sum()/mask.sum() if mask.any() else np.nan,
                            f"{label}_purity":safe_mean(mask[rev])})
            rows.append(row)
    return pd.DataFrame(rows)


