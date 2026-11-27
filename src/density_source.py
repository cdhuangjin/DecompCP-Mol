"""Compare fit-to-target with calibration-to-target odds using a label-blind structural representation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from features import ROOT
from rdkit import DataStructs
from risk import domain_ratio
from conformal import weighted_cutoff,class_sets

def cofeatures(x,fps,anchors,rows,seed):
    pca=PCA(n_components=16,random_state=seed,svd_solver="randomized")
    pca.fit(x[anchors].astype(np.float32))
    proj=pca.transform(x[rows].astype(np.float32))
    mahal=np.sqrt(np.sum(proj**2/(1e-4+pca.explained_variance_),axis=1))
    reference=[fps[i] for i in anchors]
    novelty=np.empty(len(rows))
    for pos,index in enumerate(rows):
        similarities=DataStructs.BulkTanimotoSimilarity(fps[index],reference)
        novelty[pos]=1-np.partition(similarities,-10)[-10:].mean()
    return np.column_stack([novelty,mahal])

def estimate(x,fps,fit,cal,test,seed):
    # Reserve a shared reference from FIT so the classifier cannot exploit self-matches.
    shuffled=np.random.default_rng(104729+seed).permutation(fit)
    anchors,source=np.array_split(shuffled,2)
    domain=np.r_[np.zeros(len(source)),np.ones(len(test))]
    z=cofeatures(x,fps,anchors,np.r_[source,test,cal],seed)
    held=np.empty(len(domain))
    transported=[]
    for train,hold in StratifiedKFold(5,shuffle=True,random_state=seed).split(z[:len(domain)],domain):
        model=make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=500))
        model.fit(z[train],domain[train])
        held[hold]=model.decision_function(z[hold])
        transported.append(model.decision_function(z[len(domain):]))
    logratio=np.r_[np.mean(transported,axis=0),held[len(source):]]
    ntest=len(test)
    test_z=z[len(source):len(source)+ntest]
    cal_z=z[len(domain):]
    comparable=domain_ratio(np.vstack([cal_z,test_z]),np.r_[np.zeros(len(cal)),np.ones(ntest)],seed)
    return np.exp(np.clip(logratio,np.log(.05),np.log(20))),comparable

def evaluate(folder,frame,weights):
    cls=json.loads((folder/"complete.json").read_text())["minority_class"]
    c=frame[frame.role=="cal"]
    t=frame[frame.role=="test"]
    assert frame.role.to_list()==["cal"]*len(c)+["test"]*len(t)
    wc,wt=np.split(weights,[len(c)])
    y=t.label.to_numpy()
    if cls is None:
        score=np.abs(c.label-c.pred)/c.full_scale
        q=weighted_cutoff(score,wc,wt,.1)
        radius=q*t.full_scale
        covered=np.abs(y-t.pred)<=radius
        return dict(coverage=covered.mean(),width=2*radius.mean())
    sets=[]
    for label in (0,1):
        mask=c.label==label
        score=np.abs(c.label[mask].to_numpy()-c.pred[mask].to_numpy())/c.full_scale[mask]
        q=weighted_cutoff(score,wc[mask],wt,.1)
        sets.append(np.abs(label-t.pred)/t.full_scale<=q)
    sets=np.asarray(sets).T
    covered=sets[np.arange(len(t)),y.astype(int)]
    return dict(coverage=covered.mean(),avg_set_size=sets.sum(axis=1).mean(),
                minority_coverage=covered[y==cls].mean() if (y==cls).any() else np.nan)

def main():
    records=[]
    for item in json.loads((ROOT/"records/manifest.json").read_text()):
        name=item["file"]
        directory=ROOT/"experiments"/name
        receipts=sorted(directory.glob("*/*/*/complete.json"))
        if not receipts:
            continue
        with np.load(ROOT/"features"/(name+".npz")) as archive:
            data={key:archive[key] for key in ("row","x")}
        fps=[DataStructs.CreateFromBinaryText(row.tobytes()) for row in np.packbits(data["x"],axis=1)]
        index=pd.Series(np.arange(len(data["row"])),index=data["row"])
        for receipt in receipts:
            folder=receipt.parent
            protocol,seed,model=folder.relative_to(directory).parts
            frame=pd.read_csv(folder/"predictions.csv.gz",float_precision="round_trip",
                              usecols=["source_row","role","label","pred","full_scale","ratio"])
            if model in ("GINE","AttentiveFP","XGBoost"):
                frame["pred"]=frame.pred.astype(np.float32)
            out=ROOT/"density-ratios"/name/protocol/f"{seed}-shared-reference.npz"
            if not out.exists():
                fit=index.loc[pd.read_csv(folder/"fit.csv.gz").source_row].to_numpy()
                cal=index.loc[frame.loc[frame.role=="cal","source_row"]].to_numpy()
                test=index.loc[frame.loc[frame.role=="test","source_row"]].to_numpy()
                weights,comparison=estimate(data["x"],fps,fit,cal,test,int(seed))
                out.parent.mkdir(parents=True,exist_ok=True)
                temp=out.with_suffix(".partial.npz")
                np.savez_compressed(temp,rows=frame.source_row,weights=weights,comparison=comparison,fit_rows=data["row"][fit])
                temp.replace(out)
            with np.load(out) as saved:
                assert np.array_equal(frame.source_row,saved["rows"])
                assert np.array_equal(pd.read_csv(folder/"fit.csv.gz").source_row,saved["fit_rows"])
                w=saved["weights"]
                comparable=saved["comparison"]
            for scheme,weights in (("fit_to_target",w),("calibration_to_target_same_anchors",comparable),("calibration_to_target",frame.ratio.to_numpy())):
                records.append(dict(dataset=name,protocol=protocol,seed=seed,model=model,weight_source=scheme,
                                    **evaluate(folder,frame,weights)))
        del fps,data
    dest=ROOT/"tables/density-source-sensitivity.csv"
    temp=dest.with_suffix(".partial.csv")
    result=pd.DataFrame(records)
    result.to_csv(temp,index=False)
    temp.replace(dest)
    keys=["dataset","protocol","model","seed"]
    gaps=result.assign(gap=(result.coverage-.9).abs()).pivot(index=keys,columns="weight_source",values="gap")
    diff=gaps.calibration_to_target_same_anchors-gaps.fit_to_target
    paired=diff.groupby(level=keys[:-1]).agg(mean_gap_difference="mean",paired_seeds="count")
    paired[paired.paired_seeds.eq(10)].to_csv(dest.with_name("density-source-paired-gaps.csv"))
    print(len(records),"weighted evaluations")
if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()


