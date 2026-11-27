"""Validate Table 3 denominators and novelty against independently regenerated molecular fingerprints."""
from collections import deque
import pandas as pd
import numpy as np
from rdkit import Chem,DataStructs,RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
from features import ROOT
RDLogger.DisableLog("rdApp.warning")
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)

def replay_priority(test_frame, fraction):
    """Rebuild the entire review order from the two queues, retaining source-row tie order."""
    queues=[deque(test_frame.sort_values([score,"source_row"],ascending=[False,True]).source_row)
            for score in ("cliff","novelty")]
    accepted={}
    novel_count=0
    for slot in range(1,len(test_frame)+1):
        target=int(np.floor(slot*fraction+0.5))
        use_novel=target>novel_count
        queue=queues[int(use_novel)]
        while queue[0] in accepted:
            queue.popleft()
        accepted[queue.popleft()]=(slot,3 if use_novel else 2)
        novel_count=target
    return pd.DataFrame.from_dict(accepted,orient="index",columns=["slot","zone"])

def main():
    rec=[]
    routes=pd.read_csv(ROOT/"tables/table3-route-details.csv")
    names=("Lipophilicity.csv","BBBP.csv","herg.csv")
    protocols=("scaffold_new","mixed")
    decisions=pd.concat(chunk[chunk.dataset.isin(names)&chunk.protocol.isin(protocols)]
                        for chunk in pd.read_csv(ROOT/"tables/table3-zones.csv.gz",chunksize=100000))
    summary=pd.read_csv(ROOT/"tables/table3-per-seed.csv")
    allocations=summary[summary.method=="DecompCP-Mol"].set_index(["dataset","protocol","seed","base","budget"])
    assignments=pd.read_csv(ROOT/"records/mixed-assignments.csv.gz")
    for name in ("Lipophilicity.csv","BBBP.csv","herg.csv"):
        df=pd.read_csv(ROOT/"splits"/name/"molecules.csv")
        fps={}
        scaffolds={}
        for r in df.itertuples():
            m=Chem.MolFromSmiles(r.smiles)
            fps[r.source_row]=gen.GetFingerprint(m)
            scaffolds[r.source_row]=MurckoScaffoldSmiles(mol=m)
        main_split=pd.read_csv(ROOT/"splits"/name/"assignments.csv.gz")
        for protocol in ("scaffold_new","mixed"):
            for seed in range(10):
                g=(assignments[(assignments.dataset==name)&(assignments.seed==seed)] if protocol=="mixed"
                   else main_split[(main_split.seed==seed)&(main_split.protocol=="scaffold_new")])
                fit=g[g.role=="fit"].source_row.to_list()
                test=g[g.role.str.startswith("test")].source_row.to_list()
                trainfp=[fps[i] for i in fit]
                train_scaf={scaffolds[i] for i in fit}
                s=pd.Series([max(DataStructs.BulkTanimotoSimilarity(fps[i],trainfp)) for i in test],index=test)
                known=np.array([scaffolds[i] in train_scaf for i in test])
                assert (2*known.sum()==len(test)) if protocol=="mixed" else not known.any()
                for base in ("RF","XGBoost","GINE","AttentiveFP"):
                    folder=ROOT/"experiments"/name/protocol/str(seed)/base
                    if not (folder/"complete.json").is_file():
                        continue
                    pred=pd.read_csv(folder/"predictions.csv.gz",float_precision="round_trip").set_index("source_row")
                    assert set(pred[pred.role=="test"].index)==set(test)
                    assert set(pd.read_csv(folder/"fit.csv.gz").source_row)==set(fit)
                    assert np.array_equal(known,pred.loc[test,"known"])
                    error=np.max(np.abs(s-pred.loc[test,"max_similarity"]))
                    assert error<1e-12
                    where=(decisions.dataset==name)&(decisions.protocol==protocol)&(decisions.seed==seed)&(decisions.base==base)
                    dr=decisions[where]
                    rows=routes[(routes.dataset==name)&(routes.protocol==protocol)&(routes.seed==seed)&(routes.base==base)&(routes.method=="DecompCP-Mol")]
                    if rows.empty:
                        assert dr.empty
                        continue
                    assert len(rows)==9 and not rows.duplicated(["budget","route"]).any()
                    for budget,group in rows.groupby("budget"):
                        report=allocations.loc[(name,protocol,seed,base,budget)]
                        fraction=report.dual_budget_novelty_fraction
                        priority=replay_priority(pred.loc[test].reset_index(),fraction).loc[test]
                        rho=(-priority.slot).rank().corr((1-s).rank())
                        assert np.allclose(group.score_novelty_spearman,rho,equal_nan=True)
                        expected=priority.zone.where(priority.slot<=int(len(test)*budget),1)
                        actual=dr[dr.budget==budget].set_index("source_row").zone
                        assert actual.index.is_unique and set(actual.index)==set(test)
                        assert np.array_equal(expected,actual.loc[test])
                        scored=pred.loc[test].loc[priority.sort_values("slot",ascending=False).index]
                        retained=scored.iloc[:len(scored)-int(len(scored)*budget)]
                        if name=="Lipophilicity.csv":
                            loss=(scored.label-scored.pred)**2
                            assert np.isclose(np.sqrt(((retained.label-retained.pred)**2).mean()),report.retained_rmse)
                        else:
                            loss=(scored.label!=(scored.pred>=.5)).astype(float)
                            positive=retained.label==1
                            n1=int(positive.sum())
                            n0=len(retained)-n1
                            auc=((retained.pred.rank()[positive].sum()-n1*(n1+1)/2)/(n1*n0)
                                 if n1 and n0 else np.nan)
                            assert np.isclose(auc,report.retained_auroc,equal_nan=True)
                        # At acceptance rank j, a molecule contributes its loss to all risk means from j to n.
                        weights=np.cumsum((1/np.arange(1,len(scored)+1))[::-1])[::-1]/len(scored)
                        assert np.isclose(np.dot(loss,weights),report.aurc)
                    for row in rows.itertuples():
                        z=dr[dr.budget==row.budget].set_index("source_row").loc[test,"zone"]
                        keep=z!=1 if row.route=="all_review" else z==(3 if row.route=="novelty_abstain" else 2)
                        assert keep.sum()==row.rejected
                        assert (s<=.4).sum()==row.fixed_eligible and ((s<=.4)&keep).sum()==row.fixed_captured
                        assert (s<=s.quantile(.25)).sum()==row.quartile_eligible
                        assert ((s<=s.quantile(.25))&keep).sum()==row.quartile_captured
                        if keep.any():
                            assert np.isclose((1-s[keep]).mean(),row.novelty_mean)
                    rec.append(dict(dataset=name,protocol=protocol,seed=seed,base=base,n_test=len(test),max_similarity_error=error))
    pd.DataFrame(rec).to_csv(ROOT/"records/table3-independent-audit.csv",index=False)
    print(len(rec),"validated representative experiment cells")
if __name__=="__main__":
    main()
