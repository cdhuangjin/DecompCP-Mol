"""Exact finite-support verification of test-mass handling, separate from molecular benchmarks."""
import json
from math import comb
from pathlib import Path
import numpy as np
from conformal import weighted_cutoff
ROOT=Path(__file__).resolve().parents[1]
def enumerate_calibration(n,p,q,alpha):
    source=np.array([1-p,p])
    target=np.array([1-q,q])
    methods={"unweighted":np.ones(2),"oracle":target/source,"clipped":np.clip(target/source,.05,20)}
    results={name:dict(coverage=0.,infinite_rate=0.) for name in methods}
    for high in range(n+1):
        probability=comb(n,high)*p**high*(1-p)**(n-high)
        labels=np.repeat([0,1],[n-high,high])
        for name,w in methods.items():
            # Response is deterministic given X, and the fixed predictor is zero.
            cutoff=weighted_cutoff(labels,w[labels],w,alpha)
            results[name]["coverage"]+=probability*np.sum(target*(np.arange(2)<=cutoff))
            results[name]["infinite_rate"]+=probability*np.sum(target*np.isinf(cutoff))
    assert results["oracle"]["coverage"]>=1-alpha-1e-12
    return dict(n=n,source_high_probability=p,target_high_probability=q,alpha=alpha,methods=results)
if __name__=="__main__":
    cases=[enumerate_calibration(40,p,q,.1) for p,q in ((.5,.5),(.05,.5),(.005,.8))]
    cases.append(enumerate_calibration(500,.0001,.12,.1))
    (ROOT/"records/oracle-weight-enumeration.json").write_text(json.dumps(cases,indent=2))
    for case in cases:
        print(case["source_high_probability"],case["target_high_probability"],case["methods"])

