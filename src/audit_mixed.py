"""Freeze Table 3 mixed streams and independently audit actual scaffold membership."""
import json
import numpy as np
import pandas as pd
from features import ROOT
from triage import mixed_stream
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from rdkit import Chem

def main():
    records=[]
    parts=[]
    for name in ("Lipophilicity.csv","BBBP.csv","herg.csv"):
        path=ROOT/"splits"/name
        mol=pd.read_csv(path/"molecules.csv")
        scaffold=np.array([MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) for s in mol.smiles])
        byrow=pd.Series(np.arange(len(mol)),index=mol.source_row)
        source=pd.read_csv(path/"assignments.csv.gz")
        for seed,g in source[source.protocol=="scaffold_new"].groupby("seed"):
            indices=[byrow.loc[g.loc[g.role==r,"source_row"]].to_numpy() for r in ("fit","cal","test")]
            fit,cal,test=mixed_stream(*indices,scaffold,seed)
            known=np.isin(scaffold[test],scaffold[fit])
            assert sum(known)*2==len(test)
            assert len(set(np.r_[fit,cal,test]))==sum(map(len,(fit,cal,test)))
            for role,idx in (("fit",fit),("cal",cal),("test_known",test[known]),("test_new",test[~known])):
                parts.append(pd.DataFrame(dict(dataset=name,seed=seed,role=role,source_row=mol.source_row.to_numpy()[idx])))
            records.append(dict(dataset=name,seed=seed,fit=len(fit),cal=len(cal),
                                test_known=int(known.sum()),test_new=int((~known).sum()),
                                unused=len(mol)-len(fit)-len(cal)-len(test)))
    pd.DataFrame(records).to_csv(ROOT/"records/mixed-audit.csv",index=False)
    pd.concat(parts).to_csv(ROOT/"records/mixed-assignments.csv.gz",index=False)
if __name__=="__main__":
    main()
