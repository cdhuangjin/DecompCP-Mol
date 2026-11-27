"""Reconcile each planned fit with its checkpoint, molecule assignments and row-level results."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from features import ROOT

BASES=("RF","XGBoost","GINE","AttentiveFP")
MIX={"Lipophilicity.csv","BBBP.csv","herg.csv"}
def main():
    records=[]
    contrasts=[]
    manifest=json.loads((ROOT/"records/manifest.json").read_text())
    mixed=pd.read_csv(ROOT/"records/mixed-assignments.csv.gz")
    for item in manifest:
        name=item["file"]
        labels=pd.read_csv(ROOT/"data"/name,sep=item["sep"],usecols=[item["label"]])[item["label"]]
        partition=pd.read_csv(ROOT/"splits"/name/"assignments.csv.gz")
        if name in MIX:
            extra=mixed[mixed.dataset==name].copy()
            extra["protocol"]="mixed"
            extra["role"]=extra.role.replace({"test_known":"test","test_new":"test"})
            partition=pd.concat([partition,extra],ignore_index=True)
        frozen={key:tuple(sorted(group.source_row)) for key,group in partition.groupby(["protocol","seed","role"])}
        protocols=["scaffold_new","scaffold_known","butina"]+(["mixed"] if name in MIX else [])
        for protocol in protocols:
            for seed in range(10):
                matched=[]
                metrics=[]
                for model in BASES:
                    dest=ROOT/"experiments"/name/protocol/str(seed)/model
                    rec=dest/"complete.json"
                    ck=dest/("checkpoint.pt" if model in BASES[2:] else "checkpoint.joblib")
                    state="pending"
                    if ck.is_file():
                        state="checkpoint"
                    if rec.is_file():
                        meta=json.loads(rec.read_text())
                        assert ck.is_file() and ck.stat().st_size>0
                        assert (meta["model"],meta["protocol"],meta["seed"])==(model,protocol,seed)
                        data=pd.read_csv(dest/"predictions.csv.gz",usecols=["source_row","role","pred","label"])
                        fit=pd.read_csv(dest/"fit.csv.gz").source_row
                        assert fit.is_unique and data.source_row.is_unique
                        assert not set(fit)&set(data.source_row)
                        test=data[data.role=="test"]
                        cal=data[data.role=="cal"]
                        assert (len(fit),len(cal),len(test))==(meta["n_fit"],meta["n_cal"],meta["n_test"])
                        assert np.isfinite(data[["pred","label"]].to_numpy()).all()
                        np.testing.assert_allclose(data.label,labels.loc[data.source_row],rtol=1e-12,atol=1e-12,
                                                   err_msg=f"Archived labels differ from source in {dest}")
                        scores=pd.read_csv(dest/"calibration.csv")
                        full=scores[(scores.method=="DecompCP-Mol")&(scores.level==.9)].iloc[0]
                        assert np.isclose(full.coverage*len(test),round(full.coverage*len(test)))
                        ids=(tuple(sorted(fit)),tuple(sorted(cal.source_row)),tuple(sorted(test.source_row)))
                        assert ids==tuple(frozen[protocol,seed,role] for role in ("fit","cal","test")), (name,protocol,seed,model)
                        matched.append(ids)
                        minority=meta["minority_class"]
                        metrics.append(dict(dataset=name,protocol=protocol,seed=seed,model=model,
                                            n_test=len(test),coverage=full.coverage,gap=full.coverage_gap,
                                            width=full.get("width",np.nan),set_size=full.get("set_size",np.nan),
                                            minority_class=minority,n_minority_test=(test.label==minority).sum() if minority is not None else np.nan,
                                            minority_coverage=full.get(f"coverage_class_{minority}",np.nan),
                                            empty_rate=full.get("empty_rate",np.nan),full_rate=full.get("full_rate",np.nan)))
                        state="verified_fit"
                    records.append(dict(dataset=name,protocol=protocol,seed=seed,model=model,state=state))
                if len(matched)>1:
                    assert all(ids==matched[0] for ids in matched), (name,protocol,seed)
                if len(matched)==4:
                    contrasts.extend(metrics)
    inventory=pd.DataFrame(records)
    expected=(3*len(manifest)+len(MIX))*10*len(BASES)
    assert len(inventory)==expected and not inventory.duplicated(["dataset","protocol","seed","model"]).any()
    inventory.to_csv(ROOT/"records/fit-inventory.csv",index=False)
    result=pd.DataFrame(contrasts)
    result.to_csv(ROOT/"tables/table4-matched-backbones-per-seed.csv",index=False)
    complete=[]
    measures=["coverage","gap","width","set_size","minority_coverage","empty_rate","full_rate"]
    for key,g in result.groupby(["dataset","protocol","model"]):
        if set(g.seed)==set(range(10)):
            complete.append(dict(zip(["dataset","protocol","model"],key),n_seeds=10,
                                 **g[measures].mean(skipna=False).to_dict(),
                                 minority_defined_seeds=int(g.minority_coverage.count())))
    pd.DataFrame(complete,columns=["dataset","protocol","model","n_seeds",*measures,"minority_defined_seeds"]).to_csv(
        ROOT/"tables/table4-matched-backbones-ten-seed.csv",index=False)
    print(inventory.groupby(["model","state"]).size().unstack(fill_value=0).to_string())
    print("Matched four-model seed blocks",len(result)//4,"complete ten-seed blocks",len(complete)//4)
if __name__=="__main__":
    main()
