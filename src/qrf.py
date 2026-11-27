"""Recover conditional-response quantiles from saved forest leaves without refitting a tree."""
import json
import joblib
import numpy as np
import pandas as pd
from features import ROOT,features
from functools import lru_cache

@lru_cache(maxsize=1)
def inputs(name):
    entry=next(e for e in json.loads((ROOT/"records/manifest.json").read_text()) if e["file"]==name)
    data=features(entry)
    raw=pd.read_csv(ROOT/"data"/name,sep=entry["sep"])
    return data["x"],pd.Series(np.arange(len(data["row"])),index=data["row"]),raw[entry["label"]]

def predictions(folder):
    frame=pd.read_csv(folder/"predictions.csv.gz",float_precision="round_trip")
    dataset,_,_,base=folder.relative_to(ROOT/"experiments").parts
    if base!="RF" or dataset in ("BBBP.csv","bace.csv","herg.csv","clintox.csv.gz"):
        return frame
    cache=folder/"qrf-conditional-quantiles.npz"
    if cache.exists():
        with np.load(cache) as z:
            assert np.array_equal(z["source_row"],frame.source_row)
            quantiles=z["quantiles"]
    else:
        x,index,labels=inputs(dataset)
        fit_rows=pd.read_csv(folder/"fit.csv.gz").source_row.to_numpy()
        fit_rows=fit_rows[np.argsort(labels.loc[fit_rows].to_numpy(),kind="stable")]
        fit=index.loc[fit_rows].to_numpy()
        query=index.loc[frame.source_row].to_numpy()
        _,bundle=joblib.load(folder/"checkpoint.joblib")
        forest=bundle[0][0]
        fit_leaf=forest.apply(x[fit])
        query_leaf=forest.apply(x[query])
        quantiles=[]
        for start in range(0,len(query),96):
            batch=query_leaf[start:start+96]
            weights=np.zeros((len(batch),len(fit)),dtype=np.float32)
            for t in range(fit_leaf.shape[1]):
                matches=batch[:,t,None]==fit_leaf[None,:,t]
                weights+=matches/matches.sum(axis=1,keepdims=True)
            cdf=np.cumsum(weights,axis=1)
            y=labels.loc[fit_rows].to_numpy()
            quantiles.extend(np.column_stack([y[np.argmax(cdf>=p*cdf[:,-1:],axis=1)] for p in (.05,.95)]))
        quantiles=np.asarray(quantiles)
        tmp=cache.with_suffix(".partial.npz")
        np.savez_compressed(tmp,source_row=frame.source_row,quantiles=quantiles)
        tmp.replace(cache)
    frame["qlo"],frame["qhi"]=quantiles.T
    frame["cqr_width"]=frame.qhi-frame.qlo
    return frame
