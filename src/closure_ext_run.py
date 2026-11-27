"""Replay the D/E/F extensions from frozen prediction files."""
import argparse
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from closure_common import (ROOT, OUT as ARCHIVE, BUDGETS, inventory, load_case, audit, decision_view,
                            contrasts, loss, auroc, proportion, target_of)
from closure_selective import (apply_rule, restore_novelty, novelty_weights, kernel_distances,
                               fit_intervals, evaluation as coverage_metrics)
from closure_routing import GRID, EPS, ecdf, orders, pick, risk_curve
from conformal import weighted_cutoff

DEST = ROOT/"submission_target"/"extension_results"
KEYS=["dataset","protocol","model"]
D_NAMES=("full_split","full_decomp","reference_split","retained_split","retained_normalized",
         "mild_2","mild_4","strong_20","guard_split","guard_mild_2","guard_mild_4")
BASE=("random","tanimoto","spread","conformal_width")
E_NAMES=("legacy_dual","guard0","guard1",*BASE,"guard0_strict","guard1_strict","guard0_composite","guard1_composite")
PROXIES=("inclusive","strict","zero_composite")
F_NAMES=("roughness","fixed","gated","selected")

def frozen(name):
    path=ARCHIVE/(name+".csv")
    return pd.read_csv(path,float_precision="round_trip")

@lru_cache(maxsize=None)
def indexed(name, keys):
    return frozen(name).set_index(list(keys)).sort_index()

def subset(name, case):
    return indexed(name,tuple(case.key)).loc[tuple(case.key.values())]

def run_d(case):
    c,t=case.cal,case.test
    fit,kernel=kernel_distances(case.key["dataset"],case.key["protocol"],case.key["seed"])
    assert np.array_equal(fit,pd.read_csv(case.path/"fit.csv.gz").source_row)
    order=np.random.default_rng(case.key["seed"]+5049).permutation(np.argsort(c.source_row.to_numpy()))
    cut=max(1,int(.4*len(c)))
    tune=c.iloc[order[:cut]].reset_index(drop=True)
    ref=restore_novelty(c.iloc[order[cut:]].reset_index(drop=True),kernel,tune)
    bins,odds=novelty_weights(restore_novelty(tune,kernel,tune))
    raw_ref=odds[np.searchsorted(bins,ref.novelty,side="right")]
    allocation=subset("A-allocation",case).set_index("budget")
    rules={b:{z:(allocation.loc[b,f"zone{z}_score"],int(allocation.loc[b,f"zone{z}_tie"])) for z in (2,3)}
           for b in BUDGETS}
    kept={b:apply_rule(ref,v)==1 for b,v in rules.items()}
    assert all(kept[b].sum()==allocation.loc[b,"ref_zone1"] for b in BUDGETS)

    def decide(features):
        query=restore_novelty(features,kernel,tune)
        raw_query=odds[np.searchsorted(bins,query.novelty,side="right")]
        uc,ut,ur=np.ones(len(c)),np.ones(len(query)),np.ones(len(ref))
        legacy32=case.key["model"]!="RF"
        output={"rows":query.source_row.to_numpy(),"ref":ref.source_row.to_numpy(),"bins":bins,"odds":odds,
                "full_split":fit_intervals(c,query,case.cls,False,uc,ut,legacy32),
                "full_decomp":fit_intervals(c,query,case.cls,True,c.ratio.to_numpy(),query.ratio.to_numpy(),legacy32),
                "reference_split":fit_intervals(ref,query,case.cls,False,ur,ut)}
        for b in BUDGETS:
            keep=kept[b]
            output[f"{b}:retained"]=apply_rule(query,rules[b])==1
            output[f"{b}:boundaries"]=list(rules[b][2])+list(rules[b][3])
            for method,limit,scaled,guard in (
                ("retained_split",1,False,False),("retained_normalized",1,True,False),
                ("mild_2",2,True,False),("mild_4",4,True,False),("strong_20",20,True,False),
                ("guard_split",1,False,True),("guard_mild_2",2,True,True),("guard_mild_4",4,True,True)):
                weights=np.clip(raw_ref,1/limit,limit)
                wtest=np.clip(raw_query,1/limit,limit)
                cal_scale=ref.full_scale.to_numpy() if scaled else ur
                test_scale=query.full_scale.to_numpy() if scaled else ut
                labels=ref.label.to_numpy()
                residual=np.abs(labels-ref.pred.to_numpy())/cal_scale
                outputs, flags, ess_rows=[],[],[]
                for label in (0,1) if case.cls else (None,):
                    same=(labels==label) if case.cls else np.ones(len(ref),bool)
                    choose=same & keep
                    w=weights[choose]
                    ess=(w.sum()**2/(w@w)) if len(w) else 0.
                    fallback=guard and ess<20
                    scores=residual[same] if fallback else residual[choose]
                    cweights=ur[same] if fallback else w
                    q=weighted_cutoff(scores,cweights,ut if fallback else wtest,.1)
                    outputs.append(np.abs(label-query.pred.to_numpy())/test_scale<=q
                                   if case.cls else q*test_scale)
                    ess_rows.append(ess)
                    flags.append(fallback)
                output[f"{b}:{method}"]=np.stack(outputs,axis=1) if case.cls else outputs[0]
                output[f"{b}:{method}:fallback"]=flags
                output[f"{b}:{method}:ess"]=ess_rows
        return output

    checked=audit(case,decide)
    payload=decide(decision_view(t))
    old=subset("A-per-seed",case).query("cohort=='zone1'").set_index(["budget","method"])
    aliases={"full_split":"legacy_split","full_decomp":"legacy_full","retained_split":"selective_split",
             "retained_normalized":"selective_normalized","strong_20":"selective_weighted"}
    rows=[]
    for b in BUDGETS:
        keep=payload[f"{b}:retained"]
        assert keep.sum()==allocation.loc[b,"test_zone1"]
        for name in D_NAMES:
            pred=payload[name if name in D_NAMES[:3] else f"{b}:{name}"]
            metrics=coverage_metrics(pred,t,keep,case.receipt["minority_class"])
            if name in aliases:
                expected=old.loc[(b,aliases[name])]
                cols=["coverage","set_size"] if case.cls else ["coverage","infinite","finite_width"]
                np.testing.assert_allclose([metrics[k] for k in cols],expected[cols].astype(float),atol=1e-10,rtol=1e-9)
            rows.append(dict(**case.key,budget=b,method=name,reference_retained=int(kept[b].sum()),
                             fallback_classes=sum(payload.get(f"{b}:{name}:fallback",[])),
                             min_ess=min(payload.get(f"{b}:{name}:ess",[np.nan])),**metrics))
    return rows,checked


def ranks(values, tie):
    return np.lexsort((tie,-np.asarray(values)))

def proxy_state(cal, features, extra_cal, extra_query):
    threshold=float(np.quantile(cal.rough,.75))
    combined_cal=(ecdf(extra_cal.sigma,extra_cal.sigma)+ecdf(cal.perturbation,cal.perturbation))/2
    combined=(ecdf(extra_cal.sigma,extra_query.sigma)+ecdf(cal.perturbation,features.perturbation))/2
    composite_cut=float(np.quantile(combined_cal,.75))
    rough=features.rough.to_numpy()
    replacement=combined if threshold==0 else rough
    masks=np.stack([rough>=threshold,rough>threshold,replacement>(composite_cut if threshold==0 else threshold)])
    return masks,combined,threshold,composite_cut

def pick_strict(cal, idx, z, budget, mask, cls):
    prefix=idx[:,:int(budget*len(cal))]
    novelty=(cal.max_similarity.to_numpy()<=.4)
    if not novelty.any():
        novelty=cal.max_similarity.to_numpy()<=np.quantile(cal.max_similarity,.25)
    captured=novelty[prefix].sum(axis=1)
    capture_local=(mask[prefix]&(z[:,:prefix.shape[1]]==2)).sum(axis=1)
    a=risk_curve(loss(cal,cls),idx)
    result=[]
    for eps in (0,.01):
        good=np.flatnonzero(a[:21]<=a[21]*(1+eps)+EPS)
        result.append(min(good,key=lambda i:(-captured[i],-capture_local[i],a[i],i)) if len(good) else 21)
    return result

def run_e(case):
    c,t=case.cal,case.test
    extra=pd.read_csv(case.path/"predictions.csv.gz",usecols=["source_row","sigma","qlo","qhi"],
                      float_precision="round_trip").set_index("source_row")
    ec=extra.loc[c.source_row]
    cm,lc,threshold,comp_cut=proxy_state(c,c,ec,ec)
    cal_alt=c.assign(cliff=lc) if threshold==0 else c
    idx,z=orders(c,c.cliff)
    ai,az=orders(cal_alt,cal_alt.cliff)
    choices={}
    for b in BUDGETS:
        old,_,_=pick(loss(c,case.cls),c,idx,z,b,threshold)
        choices[b]=[old[k] for k in E_NAMES[:3]]+pick_strict(c,idx,z,b,cm[1],case.cls)+pick_strict(c,ai,az,b,cm[2],case.cls)
    cqr=np.maximum(ec.qlo.to_numpy()-c.label.to_numpy(),c.label.to_numpy()-ec.qhi.to_numpy())
    cqr_adjust=weighted_cutoff(cqr,np.ones(len(c)),np.ones(1),.1)[0]

    def decide(features):
        q=extra.loc[features.source_row]
        masks,local,_,_=proxy_state(c,features,ec,q)
        alternate=features.assign(cliff=local) if threshold==0 else features
        i,z=orders(features,c.cliff)
        a,az=orders(alternate,cal_alt.cliff)
        tie=features.source_row.to_numpy()
        if case.cls:
            sets=fit_intervals(c,features,True,False,np.ones(len(c)),np.ones(len(q)),case.key["model"]!="RF")
            width=sets.sum(axis=1)
        else:
            width=np.maximum(0,q.qhi.to_numpy()-q.qlo.to_numpy()+2*cqr_adjust)
        rng=np.random.default_rng(41977+case.key["seed"])
        random=np.stack([rng.permutation(len(q)) for _ in range(20)])
        return {"idx":i,"zone":z,"alternate":a,"alternate_zone":az,"random":random,"masks":masks,
                "tanimoto":i[22],"spread":ranks(q.sigma,tie),"conformal_width":ranks(width,tie),"width":width,
                "cutoffs":[threshold,comp_cut],"policy":list(choices.values()),"cal_masks":cm,"rows":tie}

    log=audit(case,decide)
    p=decide(decision_view(t))
    y=t.label.to_numpy()
    pred=t.pred.to_numpy()
    test_loss=loss(t,case.cls)
    fixed=t.max_similarity.to_numpy()<=.4
    quartile=t.max_similarity.to_numpy()<=np.quantile(t.max_similarity,.25)
    old=subset("B-per-seed",case).set_index(["budget","method"])
    rows=[]
    for b,chosen in choices.items():
        k=int(b*len(t))
        for method_idx,name in enumerate(E_NAMES):
            if name in BASE:
                ii=p[name] if name=="random" else p[name][None,:]
                zz=np.zeros_like(ii)
                used=np.nan
            else:
                j=chosen[method_idx if method_idx<3 else method_idx-4]
                group=("alternate","alternate_zone") if name.endswith("composite") else ("idx","zone")
                ii,zz=[p[x][[j]] for x in group]
                used=GRID[j] if j<21 else np.nan
            risk=risk_curve(test_loss,ii)
            rev,ret=ii[:,:k],ii[:,k:]
            z2=zz[:,:k]==2
            fixed_recall=proportion(fixed[rev].sum(axis=1).mean(),fixed.sum())
            quartile_recall=proportion(quartile[rev].sum(axis=1).mean(),quartile.sum())
            if name in (*E_NAMES[:3],"tanimoto"):
                expect=old.loc[(b,name)]
                np.testing.assert_allclose([risk.mean(),fixed_recall,quartile_recall,z2.sum()],
                    expect[["aurc","fixed_recall","quartile_recall","zone2"]].astype(float),atol=1e-12,rtol=1e-11)
            rmse=np.sqrt(test_loss[ret].mean(axis=1)).mean() if not case.cls else np.nan
            aucs=np.array([auroc(y[a],pred[a]) for a in ret]) if case.cls else np.array([np.nan])
            auc=aucs[np.isfinite(aucs)].mean() if np.isfinite(aucs).any() else np.nan
            for label,mask,cal_mask in zip(PROXIES,p["masks"],p["cal_masks"]):
                rows.append(dict(**case.key,budget=b,method=name,proxy=label,proxy_cutoff=threshold,
                                 test_proxy_n=int(mask.sum()),cal_proxy_n=int(cal_mask.sum()),
                                 proxy_fraction=mask.mean(),fixed_recall=fixed_recall,quartile_recall=quartile_recall,
                                 aurc=risk.mean(),rmse=rmse,auroc=auc,zone2=z2.sum(axis=1).mean(),
                                 novelty_share=used,
                                 local_capture=proportion((mask[rev]&z2).sum(axis=1).mean(),mask.sum()),
                                 overall_capture=proportion(mask[rev].sum(axis=1).mean(),mask.sum()),
                                 n_trials=len(ii)))
    return rows,log

def run_f(case):
    c,t=case.cal,case.test
    available=c.n_variants.gt(0).to_numpy()
    rough=c.rough.to_numpy()
    brics=c.perturbation.to_numpy()
    informative=int(available.sum())>=10 and np.unique(rough[available]).size>1 and np.unique(brics[available]).size>1
    rho=float(spearmanr(rough[available],brics[available]).statistic) if informative else np.nan
    delta=float(np.median(rough[~available])-np.median(rough[available])) if available.any() and (~available).any() else np.nan
    if not informative or available.mean()<.2 or rho<=0:
        chosen="roughness"
    elif np.isfinite(delta) and delta>=0:
        chosen="gated"
    else:
        chosen="fixed"

    def decide(features):
        local=features.rough.to_numpy()
        legacy=(local+features.perturbation.to_numpy())/2
        gate=np.where(features.n_variants.gt(0),legacy,local)
        options=dict(roughness=local,fixed=legacy,gated=gate)
        return {**options,"selected":options[chosen],"selection":[F_NAMES.index(chosen),available.mean(),rho,delta],
                "rows":features.source_row.to_numpy()}

    checked=audit(case,decide)
    payload=decide(decision_view(t))
    truth=t.cliff_reference.to_numpy()
    old=subset("C-per-seed",case).set_index("method")
    rows=[]
    for name in F_NAMES:
        value=payload[name]
        a=auroc(truth,value)
        ap=average_precision_score(truth,value) if truth.any() else np.nan
        if name!="selected":
            np.testing.assert_allclose([a,ap],old.loc[name,["auroc","ap"]].astype(float),atol=1e-12,rtol=1e-11)
        rows.append(dict(**case.key,target=target_of(case.key["dataset"]),method=name,selected=chosen,
                         cal_available=available.mean(),rho=rho,roughness_delta=delta,auroc=a,ap=ap,
                         test_n=len(t),positive_n=int(truth.sum())))
    return rows,checked

def write(name,table):
    DEST.mkdir(parents=True,exist_ok=True)
    path=DEST/(name+".csv")
    temp=path.with_suffix(".tmp")
    pd.DataFrame(table).to_csv(temp,index=False)
    temp.replace(path)

def infer(study, frame):
    if study=="D":
        methods=[(m,"retained_split") for m in D_NAMES if m!="retained_split"]
        methods += [("mild_2","retained_normalized"),("mild_4","retained_normalized"),
                    ("guard_split","retained_split"),("guard_mild_2","mild_2"),("guard_mild_4","mild_4")]
        methods=list(dict.fromkeys(methods))
        keys=KEYS+["budget"]
        metrics=("coverage","coverage_gap","minority_coverage","set_size","infinite","finite_width")
    elif study=="E":
        methods=[(m,b) for m in E_NAMES if m not in BASE for b in BASE]
        methods += [(m,"guard"+m[5]) for m in E_NAMES if m.endswith(("strict","composite"))]
        keys=KEYS+["budget","proxy"]
        metrics=("fixed_recall","quartile_recall","aurc","rmse","auroc","local_capture","overall_capture")
    else:
        methods=[("selected",m) for m in F_NAMES if m!="selected"]
        keys=KEYS+["target"]
        metrics=("auroc","ap")
        assay=frame.groupby(KEYS+["target","method"],as_index=False)[list(metrics)].mean()
        target=assay.groupby(["target","protocol","method"],as_index=False)[list(metrics)].mean()
        write("F-target-means",target)
        write("F-target-paired",contrasts(target,["protocol"],"method",methods,metrics,replicate="target"))
    write(study+"-paired",contrasts(frame,keys,"method",methods,metrics))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("study",choices=("D","E","F"))
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    functions={"D":run_d,"E":run_e,"F":run_f}
    cases=inventory(dict(D="A",E="B",F="C")[args.study])
    all_results,checks=[],[]
    for j,key in enumerate(cases[:3] if args.smoke else cases,1):
        rows,check=functions[args.study](load_case(key))
        all_results.extend(rows)
        checks.append(check)
        if j%120==0:
            print(args.study,j,"/",len(cases),flush=True)
    if args.smoke:
        print(args.study,"smoke cases",len(checks))
        return
    frame=pd.DataFrame(all_results)
    assert len(checks)==dict(D=1080,E=480,F=1320)[args.study]
    per_case=dict(D=3*len(D_NAMES),E=3*len(E_NAMES)*len(PROXIES),F=len(F_NAMES))
    assert len(frame)==len(checks)*per_case[args.study]
    write(args.study+"-per-seed",frame)
    write(args.study+"-blinding",checks)
    infer(args.study,frame)
    print(args.study,"done",len(frame),flush=True)

if __name__=="__main__":
    main()

