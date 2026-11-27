"""Derive Table 3 from completed per-molecule predictions, preserving cohort and rejection denominators."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from triage import triage, ordering
from qrf import predictions
from features import ROOT

def metrics(d, chosen, score):
    sim=d.max_similarity.to_numpy()
    dist=1-sim
    k=int(chosen.sum())
    row=dict(n=len(d),rejected=k,novelty_mean=float(dist[chosen].mean()) if k else np.nan,
             score_novelty_spearman=spearmanr(score,dist).statistic if np.ptp(score)>0 and np.ptp(dist)>0 else np.nan,
             q25=float(np.quantile(sim,.25)))
    for name,mask in (("fixed",sim<=.4),("quartile",sim<=row["q25"]),("new_scaffold",~d.known.to_numpy())):
        captured=int((mask&chosen).sum())
        row.update({name+"_eligible":int(mask.sum()),name+"_captured":captured,
                    name+"_purity":captured/k if k else np.nan,
                    name+"_recall":captured/int(mask.sum()) if mask.any() else np.nan})
    return row

def summarize_case(path):
    rows=[]
    summary=[]
    assignments=[]
    root=path.parent
    ds,protocol,seed,base=root.relative_to(ROOT/"experiments").parts
    frame=predictions(root)
    meta=json.loads(path.read_text())
    cls=meta["minority_class"] is not None
    if protocol!="mixed":
        frame=frame[(frame.role=="cal")|~frame.known].copy()
    if not cls:
        frame["standard_score"]=0.0  # constant residual CP width; suppress floating point cancellation
    else:
        frame["standard_score"]=frame.standard_score.round()
    test=frame[frame.role=="test"].reset_index(drop=True)
    assert protocol=="mixed" or not test.known.any()
    calibration=frame[frame.role=="cal"]
    cliff_distribution=np.sort(calibration.cliff.to_numpy())
    test["single_risk"]=(test.novelty.to_numpy()+np.searchsorted(cliff_distribution,test.cliff.to_numpy(),side="right")/(len(calibration)+1))/2
    core=dict(dataset=ds,protocol=protocol,seed=int(seed),base=base)
    table=triage(frame,cls)
    for _,r in table.iterrows():
        record=dict(core,**r.to_dict())
        summary.append(record)
        n=len(test)
        k=int(r.budget*n)
        tie=test.source_row.to_numpy()
        if r.method=="DecompCP-Mol":
            rank,zones=ordering(test.novelty.to_numpy(),test.cliff.to_numpy(),r.dual_budget_novelty_fraction,tie)
            label=np.ones(n,dtype=int)
            label[rank[:k]]=zones[:k]
            score=np.empty(n)
            score[rank]=np.arange(n,0,-1)
            assignments.append(pd.DataFrame(dict(**core,budget=r.budget,source_row=tie,zone=label)))
            selections={"all_review":label!=1,"novelty_abstain":label==3,"cliff_review":label==2}
        else:
            score=test[{"Standard CP":"standard_score","CQR":"cqr_width","Ensemble":"sigma","Tanimoto":"max_distance","Single risk score":"single_risk"}[r.method]].to_numpy()
            rank=np.lexsort((tie,-score))
            selected=np.zeros(n,dtype=bool)
            selected[rank[:k]]=True
            selections={"all_review":selected}
        for route,chosen in selections.items():
            rows.append(dict(**core,budget=r.budget,method=r.method,route=route,**metrics(test,chosen,score)))
    return pd.DataFrame(rows),pd.DataFrame(summary),pd.concat(assignments)


FILENAMES=("table3-route-details.csv","table3-per-seed.csv","table3-zones.csv.gz")

def cache_path(receipt,version):
    components=receipt.parent.relative_to(ROOT/"experiments")
    return ROOT/"table3-cache"/version/components/"tables.zip"

def compute(receipts,version):
    from zipfile import ZipFile,ZIP_DEFLATED
    for path in receipts:
        dest=cache_path(path,version)
        if dest.exists():
            continue
        frames=summarize_case(path)
        dest.parent.mkdir(parents=True,exist_ok=True)
        temp=dest.with_suffix(".partial")
        with ZipFile(temp,"w",compression=ZIP_DEFLATED) as archive:
            for filename,frame in zip(FILENAMES,frames):
                archive.writestr(filename,frame.to_csv(index=False).encode("utf8"))
        temp.replace(dest)

def collect():
    import gzip,hashlib,subprocess,sys,time
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from zipfile import ZipFile
    from shutil import copyfileobj
    dest=ROOT/"tables"
    dest.mkdir(exist_ok=True)
    version=hashlib.sha256(b"".join((ROOT/"src"/name).read_bytes() for name in ("triage.py","qrf.py","table3.py"))).hexdigest()[:16]
    paths=sorted((ROOT/"experiments").glob("*/*/*/*/complete.json"))
    todo=[p for p in paths if not cache_path(p,version).exists()]
    for start in range(0,len(todo),32):
        batch=todo[start:start+32]
        for attempt in range(3):
            run=subprocess.run([sys.executable,"-W","ignore",__file__,"--batch",version,*map(str,batch)],capture_output=True,text=True,errors="replace")
            if run.returncode==0:
                break
            if attempt==2 or "memory" not in run.stderr.lower():
                raise RuntimeError(run.stderr[-2000:])
            time.sleep(15)
    if not paths:
        return
    with TemporaryDirectory(dir=dest) as directory:
        stage=Path(directory)
        with ExitStack() as stack:
            files=[stack.enter_context((gzip.open if name.endswith(".gz") else open)(stage/name,"wb")) for name in FILENAMES]
            for index,path in enumerate(paths):
                with ZipFile(cache_path(path,version)) as archive:
                    for name,stream in zip(FILENAMES,files):
                        with archive.open(name) as src:
                            if index:
                                src.readline()
                            copyfileobj(src,stream)
        for name in FILENAMES:
            (stage/name).replace(dest/name)
    print(len(paths),"completed fits in Table 3")
if __name__=="__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="--batch":
        compute([Path(p) for p in sys.argv[3:]],sys.argv[2])
    else:
        collect()
