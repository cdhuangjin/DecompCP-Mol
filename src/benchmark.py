"""CPU tree-model benchmark. Reuse fitted estimator bundles and retain molecule-level outputs."""
from pathlib import Path
import argparse, hashlib, json, os, warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier, XGBRegressor
from features import ROOT, features
from risk import signals, similarity_matrix
from conformal import weighted_cutoff
from triage import mixed_stream, triage

CLASS={"BBBP.csv","bace.csv","clintox.csv.gz","herg.csv"}
MIX={"Lipophilicity.csv","BBBP.csv","herg.csv"}

def fit_models(x,y,fit,seed,method,cls):
    rng=np.random.default_rng(seed)
    if method=="RF":
        typ=RandomForestClassifier if cls else RandomForestRegressor
        return [typ(n_estimators=96,n_jobs=2,min_samples_leaf=2,random_state=seed).fit(x[fit],y[fit])],[]
    typ=XGBClassifier if cls else XGBRegressor
    params=dict(n_estimators=128,max_depth=5,learning_rate=.06,tree_method="hist",n_jobs=2,colsample_bytree=.7)
    models=[]
    for j in range(3):
        take=rng.choice(fit,len(fit),replace=True)
        models.append(typ(**params,random_state=seed+j).fit(x[take],y[take]))
    heads=[]
    if not cls:
        for level in (.05,.95):
            heads.append(XGBRegressor(**params,objective="reg:quantileerror",quantile_alpha=level,
                                      random_state=seed).fit(x[fit],y[fit]))
    return models,heads

def predict_bundle(bundle,x,method,cls):
    models,heads=bundle
    ensemble=models[0].estimators_ if method=="RF" else models
    members=np.stack([model.predict_proba(x)[:,1] if cls else model.predict(x) for model in ensemble])
    center=members.mean(axis=0)
    if heads:
        q=np.sort([head.predict(x) for head in heads],axis=0)
    else:
        q=np.quantile(members,[.05,.95],axis=0)
    return center,members.std(axis=0),q

def calibrate(frame,cls):
    c=frame[frame.role=="cal"]
    t=frame[frame.role=="test"]
    rows=[]
    def loss_score(d):
        if cls:
            return np.abs(d.label.to_numpy()-d.pred.to_numpy())
        return np.abs(d.label.to_numpy()-d.pred.to_numpy())
    for level in (.8,.85,.9,.95):
        for method in ("Standard CP","CQR","Normalized CP","Tanimoto Weighted CP","Mondrian",
                       "DecompCP-Mol","No density ratio","No cliff"):
            if (cls and method=="CQR") or (not cls and method=="Mondrian"):
                continue
            s="full_scale" if method in ("DecompCP-Mol","No density ratio") else "base_scale" if method in ("Normalized CP","No cliff") else "unit"
            w="ratio" if method in ("DecompCP-Mol","No cliff") else "ratio_tan" if method=="Tanimoto Weighted CP" else "unit"
            if cls:
                sets=[]
                for candidate in (0,1):
                    g=c[c.label==candidate] if method in ("Mondrian","DecompCP-Mol","No cliff","No density ratio") else c
                    cutoff=weighted_cutoff(loss_score(g)/g[s],g[w],t[w],1-level)
                    sets.append(np.abs(candidate-t.pred.to_numpy())/t[s].to_numpy()<=cutoff)
                sets=np.stack(sets,axis=1)
                covered=sets[np.arange(len(t)),t.label.to_numpy(dtype=int)]
                size=sets.sum(axis=1)
                stats=dict(set_size=size.mean(),empty_rate=(size==0).mean(),full_rate=(size==2).mean())
                for candidate in (0,1):
                    sub=covered[t.label==candidate]
                    stats[f"coverage_class_{candidate}"]=sub.mean() if len(sub) else np.nan
            else:
                if method=="CQR":
                    if level!=.9:
                        continue # base quantile heads at 0.05 and 0.95
                    scores=np.maximum(c.qlo-c.label,c.label-c.qhi)
                    cutoff=weighted_cutoff(scores,c.unit,t.unit,1-level)
                    lo,hi=t.qlo-cutoff,t.qhi+cutoff
                else:
                    cutoff=weighted_cutoff(loss_score(c)/c[s],c[w],t[w],1-level)
                    lo,hi=t.pred-cutoff*t[s],t.pred+cutoff*t[s]
                covered=((lo<=t.label)&(t.label<=hi)).to_numpy()
                stats=dict(width=np.maximum(0,hi-lo).mean(),infinite=np.isinf(hi-lo).mean())
            actual=t.cliff_reference.to_numpy()
            rows.append(dict(level=level,method=method,coverage=covered.mean(),coverage_gap=abs(covered.mean()-level),
                             cliff_n=int(actual.sum()),cliff_coverage=covered[actual].mean() if actual.any() else np.nan,**stats))
            if method=="Standard CP" and level==.9:
                frame.loc[t.index,"standard_score"]=size if cls else 0.0
    return pd.DataFrame(rows)

def run_case(entry,raw,data,sim,indices,seed,protocol,method):
    dest=ROOT/"experiments"/entry["file"]/protocol/str(seed)/method
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"complete.json").exists():
        return
    x,owner=data["x"],data["owner"]
    fit,cal,test=indices
    if protocol=="mixed":
        fit,cal,test=mixed_stream(fit,cal,test,data["scaffold"],seed)
    query=np.r_[cal,test]
    y=raw.loc[data["row"],entry["label"]].to_numpy()
    cls=entry["file"] in CLASS
    key=hashlib.sha256(fit.tobytes()+entry["sha256"].encode()+x[fit].tobytes()).hexdigest()
    graph_method=method in ("GINE","AttentiveFP")
    if graph_method:
        from graph_models import graph_outputs
        pred,sigma,q,latent,alt=graph_outputs(entry["file"],method,fit,query,y,cls,seed,dest/"checkpoint.pt",key)
    else:
        path=dest/"checkpoint.joblib"
        if path.exists():
            found,bundle=joblib.load(path)
            assert found==key
        else:
            bundle=fit_models(x,y,fit,seed,method,cls)
            tmp=path.with_suffix(".tmp")
            joblib.dump((key,bundle),tmp,compress=3)
            tmp.replace(path)
        pred,sigma,q=predict_bundle(bundle,x[query],method,cls)
        latent=x
    risks=signals(x,sim,fit,cal,test,y,latent,seed)
    center=np.zeros(len(x))
    center[query]=pred
    use=np.isin(owner,query)
    idx=owner[use]
    counts=np.bincount(idx,minlength=len(x))
    if not graph_method:
        alt=predict_bundle(bundle,data["alternate"][use],method,cls)[0] if len(idx) else np.empty(0)
    assert len(alt)==len(idx)
    sums=np.bincount(idx,weights=alt,minlength=len(x))+center
    sums2=np.bincount(idx,weights=alt**2,minlength=len(x))+center**2
    sensitivity=np.sqrt(np.maximum(0,sums2/(counts+1)-(sums/(counts+1))**2))[query]
    cliff=(sensitivity+risks["rough"])/2
    scale=max(.01*np.std(y[fit]),1e-6)+sigma
    frame=pd.DataFrame(dict(source_row=data["row"][query],role=["cal"]*len(cal)+["test"]*len(test),
                            label=y[query],pred=pred,sigma=sigma,qlo=q[0],qhi=q[1],cqr_width=q[1]-q[0],
                            perturbation=sensitivity,n_variants=counts[query],cliff=cliff,unit=1.,
                            base_scale=scale,full_scale=scale+cliff,standard_score=0.,
                            known=np.isin(data["scaffold"][query],data["scaffold"][fit]),
                            max_similarity=sim[np.ix_(query,fit)].max(axis=1),**risks))
    if "cliff_mol" in raw:
        frame["cliff_reference"]=raw.loc[frame.source_row,"cliff_mol"].to_numpy().astype(bool)
    else:
        frame["cliff_reference"]=frame.rough>=np.quantile(frame.rough[:len(cal)],.75)
    scores=calibrate(frame,cls)
    subset=frame if protocol=="mixed" else frame[(frame.role=="cal")|~frame.known]
    decisions=triage(subset,cls)
    scores.to_csv(dest/"calibration.csv",index=False)
    decisions.to_csv(dest/"triage.csv",index=False)
    frame.to_csv(dest/"predictions.csv.gz",index=False)
    pd.DataFrame(dict(source_row=data["row"][fit])).to_csv(dest/"fit.csv.gz",index=False)
    testrows=frame[frame.role=="test"]
    rec=dict(input_hash=key,model=method,seed=seed,protocol=protocol,n_fit=len(fit),n_cal=len(cal),n_test=len(test),
             minority_class=int(np.argmin(np.bincount(y[fit].astype(int),minlength=2))) if cls else None,
             rho=float(spearmanr(testrows.novelty,testrows.cliff).statistic))
    tmp=dest/"complete.tmp"
    tmp.write_text(json.dumps(rec))
    tmp.replace(dest/"complete.json")
    print(entry["file"],protocol,seed,method,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--models",nargs="+",default=["RF","XGBoost"])
    parser.add_argument("--datasets",nargs="+")
    args=parser.parse_args()
    for e in json.loads((ROOT/"records/manifest.json").read_text()):
        if args.datasets and e["file"] not in args.datasets:
            continue
        if e["file"]=="ppbr_az.tab":
            continue # multispecies labels require a prespecified endpoint before fitting
        data=features(e)
        raw=pd.read_csv(ROOT/"data"/e["file"],sep=e["sep"])
        sim=similarity_matrix(data["x"])
        splits=pd.read_csv(ROOT/"splits"/e["file"]/"assignments.csv.gz")
        mapping=pd.Series(np.arange(len(data["row"])),index=data["row"])
        for (seed,protocol),group in splits.groupby(["seed","protocol"]):
            indices=[mapping[group.loc[group.role==role,"source_row"]].to_numpy() for role in ("fit","cal","test")]
            protocols=[protocol]
            if protocol=="scaffold_new" and e["file"] in MIX:
                protocols.append("mixed")
            for p in protocols:
                for m in args.models:
                    run_case(e,raw,data,sim,indices,seed,p,m)
if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()

