"""Endpoint-blind domain estimation and training-label-only neighborhood diagnostics."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from rdkit import DataStructs

def similarity_matrix(x):
    # Compute once per endpoint; rows follow the molecules.csv identity mapping.
    fps=[DataStructs.CreateFromBinaryText(row.tobytes()) for row in np.packbits(x,axis=1)]
    sim=np.empty((len(x),len(x)),dtype=np.float64)
    for i,fp in enumerate(fps):
        sim[i]=DataStructs.BulkTanimotoSimilarity(fp,fps)
    return sim

def neighborhood(sim,fit,query,labels,k=10):
    block=sim[np.ix_(query,fit)]
    # Stable ordering fixes ties by source row, including identical fingerprints.
    near=fit[np.argsort(-block,axis=1,kind="stable")[:,:k]]
    kernel=sim[query[:,None],near].mean(axis=1)
    a,b=np.triu_indices(k,1)
    rough=np.abs(labels[near[:,a]]-labels[near[:,b]])/np.maximum(.05,1-sim[near[:,a],near[:,b]])
    return 1-kernel,np.median(rough,axis=1),1-block.max(axis=1)

def domain_ratio(features,domains,seed):
    """Out-of-fold ratio from equal-prior domain classification, truncated to [0.05,20]."""
    values=np.zeros(len(domains))
    for train,hold in StratifiedKFold(5,shuffle=True,random_state=seed).split(features,domains):
        estimator=make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=500))
        estimator.fit(features[train],domains[train])
        values[hold]=np.exp(np.clip(estimator.decision_function(features[hold]),np.log(.05),np.log(20)))
    return values

def signals(x,sim,fit,cal,test,y,latent,seed):
    query=np.r_[cal,test]
    novelty,rough,max_distance=neighborhood(sim,fit,query,y)
    pca=PCA(n_components=min(16,latent.shape[1],len(fit)-1),svd_solver="randomized",random_state=seed)
    pca.fit(latent[fit].astype(np.float32))
    coordinates=pca.transform(latent[query].astype(np.float32))
    distance=np.sqrt(np.sum(coordinates**2/(pca.explained_variance_+1e-4),axis=1))
    # Cal-to-test odds enter the conformal cutoff; using fit-to-test odds would
    # target the wrong source whenever calibration uses a different scaffold regime.
    domains=np.r_[np.zeros(len(cal)),np.ones(len(test))]
    features=np.column_stack((novelty,distance))
    clipped=domain_ratio(features,domains,seed)
    tanimoto_only=domain_ratio(features[:,:1],domains,seed)
    # Rank combination relative to calibration inputs, independent of their labels.
    ranks=[np.searchsorted(np.sort(v[:len(cal)]),v,side="right")/(len(cal)+1) for v in (novelty,distance)]
    return dict(novelty=np.mean(ranks,axis=0),rough=rough,distance=distance,
                max_distance=max_distance,ratio=clipped,ratio_tan=tanimoto_only)

