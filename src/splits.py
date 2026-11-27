"""Build label-blind partitions after structure deduplication; retain raw row identifiers."""
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit.ML.Cluster import Butina

ROOT = Path(__file__).resolve().parents[1]
RDLogger.DisableLog("rdApp.warning")
fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def assign(groups, ratios, rng):
    order = sorted(rng.permutation(len(groups)), key=lambda i: -len(groups[i]))
    parts = [[] for _ in ratios]
    targets = np.asarray(ratios) * sum(map(len, groups))
    for i in order:
        k = int(np.argmax(targets - np.array(list(map(len,parts)))))
        parts[k].extend(groups[i])
    return [sorted(p) for p in parts]

def prepare(entry):
    path = ROOT/"data"/entry["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
    out = ROOT/"splits"/path.name
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(path, sep=entry["sep"])
    groups, fps, canon = defaultdict(list), [], []
    seen, excluded, ids = set(), [], []
    for i, row in df.iterrows():
        mol = Chem.MolFromSmiles(str(row[entry["smiles"]]))
        key = Chem.MolToSmiles(mol) if mol else None
        if not key or not np.isfinite(row[entry["label"]]) or key in seen:
            excluded.append(int(i))
            continue
        seen.add(key)
        ids.append(int(i))
        canon.append(key)
        groups[MurckoScaffoldSmiles(mol=mol)].append(len(fps))
        fps.append(fpgen.GetFingerprint(mol))
    pd.DataFrame(dict(source_row=ids, smiles=canon)).to_csv(out/"molecules.csv",index=False)
    (out/"exclusions.json").write_text(json.dumps(excluded))
    n=len(fps)
    sim=np.eye(n,dtype=np.float64)
    for i in range(1,n):
        sim[i,:i]=DataStructs.BulkTanimotoSimilarity(fps[i],fps[:i])
        sim[:i,i]=sim[i,:i]
    clusters=Butina.ClusterData(1-sim[np.tril_indices(n,-1)],n,0.6,isDistData=True)
    scaffold=list(groups.values())
    scaffolds={i:s for s,g in groups.items() for i in g}
    audit=[]
    rows=[]
    for seed in range(10):
        for protocol in ("scaffold_new","scaffold_known","butina"):
            rng=np.random.default_rng(seed)
            buffer=[]
            if protocol=="scaffold_known":
                pool,test=assign(scaffold,[.85,.15],rng)
                poolset=set(pool)
                candidates=[]
                for g in scaffold:
                    if g[0] in poolset:
                        candidates.extend(rng.permutation(g)[1:])
                cal=sorted(rng.permutation(candidates)[:round(.15*n)].tolist())
                fit=sorted(poolset-set(cal))
                assert {scaffolds[i] for i in cal} <= {scaffolds[i] for i in fit}
            else:
                fit,cal,test=assign(clusters if protocol=="butina" else scaffold,[.7,.15,.15],rng)
            if protocol=="butina":
                nearest=sim[np.ix_(test,fit)].max(axis=1)
                buffer=[i for i,s in zip(test,nearest) if s>.4]
                test=[i for i,s in zip(test,nearest) if s<=.4]
            else:
                assert not {scaffolds[i] for i in fit+cal} & {scaffolds[i] for i in test}
                if protocol=="scaffold_new":
                    assert not {scaffolds[i] for i in fit} & {scaffolds[i] for i in cal}
            parts=dict(fit=fit,cal=cal,test=test,buffer=buffer)
            assert sorted(sum(parts.values(),[]))==list(range(n))
            maximum=float(sim[np.ix_(test,fit)].max()) if test else None
            assert protocol!="butina" or maximum is None or maximum<=.4
            audit.append(dict(seed=seed,protocol=protocol,max_test_fit_similarity=maximum,
                              **{k:len(v) for k,v in parts.items()}))
            for role,idx in parts.items():
                rows.extend((seed,protocol,role,ids[i]) for i in idx)
    pd.DataFrame(rows,columns=["seed","protocol","role","source_row"]).to_csv(out/"assignments.csv.gz",index=False)
    pd.DataFrame(audit).to_csv(out/"audit.csv",index=False)
    print(path.name,n,flush=True)

if __name__=="__main__":
    for entry in json.loads((ROOT/"records/manifest.json").read_text()):
        if not (ROOT/"splits"/entry["file"]/"audit.csv").exists():
            prepare(entry)
