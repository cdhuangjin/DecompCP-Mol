"""Shared frozen-data loading, blind evaluation and paired inference for the closure study."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission_JCIM" / "closure_results"
BUDGETS = (.1, .2, .3)
MODELS = ("RF", "XGBoost", "GINE", "AttentiveFP")
PROTOCOLS = ("scaffold_known", "scaffold_new", "butina")
MIX = {"Lipophilicity.csv", "BBBP.csv", "herg.csv"}
OUTCOMES = ("label", "cliff_reference")
FEATURES = ("source_row", "pred", "rough", "perturbation", "n_variants", "cliff", "distance",
            "novelty", "max_similarity", "max_distance", "base_scale", "full_scale", "ratio", "known")


@lru_cache(maxsize=1)
def manifest():
    return {row["file"]: row for row in json.loads((ROOT / "records/manifest.json").read_text())}


def inventory(study):
    """Use a portable staged reader with the same exhaustive scope assertions."""
    records = ROOT / "records"
    if (records / "fit-inventory.csv").exists():
        cases = pd.read_csv(records / "fit-inventory.csv")
        assert len(cases) == 2520 and set(cases.state) == {"verified_fit"}
    else:
        cases = pd.DataFrame([
            {"dataset": ds, "protocol": p, "model": m, "seed": seed}
            for ds in manifest() if ds != "ppbr_az.tab"
            for p in PROTOCOLS + (("mixed",) if ds in MIX else ())
            for m in MODELS for seed in range(10)])
    ace = cases.dataset.map(lambda ds: "published_cliff_fraction" in manifest()[ds])
    if study == "A":
        cases = cases[~ace & cases.protocol.isin(PROTOCOLS)]
        expected, groups = 1080, 108
    elif study == "B":
        cases = cases[~ace & cases.protocol.isin(("scaffold_new", "mixed"))]
        expected, groups = 480, 48
    elif study == "C":
        cases = cases[ace & cases.protocol.isin(PROTOCOLS)]
        expected, groups = 1320, 132
    else:
        raise ValueError(study)
    keys = ["dataset", "protocol", "seed", "model"]
    cases = cases[keys].sort_values(keys)
    assert len(cases) == expected and not cases.duplicated().any()
    blocks = cases.groupby(["dataset", "protocol", "model"]).seed.agg(list)
    assert len(blocks) == groups and all(block == list(range(10)) for block in blocks)
    return cases.to_dict("records")


@dataclass
class Case:
    key: dict
    path: Path
    receipt: dict
    cal: pd.DataFrame
    test: pd.DataFrame
    prediction_hash: str
    receipt_hash: str

    @property
    def cls(self):
        return self.receipt["minority_class"] is not None


def load_case(key):
    path = ROOT / "experiments" / key["dataset"] / key["protocol"] / str(key["seed"]) / key["model"]
    raw_receipt = (path / "complete.json").read_bytes()
    receipt = json.loads(raw_receipt)
    assert all(receipt[k] == key[k] for k in ("protocol", "model", "seed"))
    raw = (path / "predictions.csv.gz").read_bytes()
    frame = pd.read_csv(io.BytesIO(raw), compression="gzip", float_precision="round_trip",
                        usecols=["role", *FEATURES, *OUTCOMES])
    assert set(frame.role) == {"cal", "test"} and frame.source_row.is_unique
    assert np.isfinite(frame.select_dtypes(include="number").to_numpy()).all()
    cal, test = (frame[frame.role == role].drop(columns="role").reset_index(drop=True)
                 for role in ("cal", "test"))
    assert (len(cal), len(test)) == (receipt["n_cal"], receipt["n_test"])
    return Case(key, path, receipt, cal, test, hashlib.sha256(raw).hexdigest(),
                hashlib.sha256(raw_receipt).hexdigest())


def decision_view(frame):
    return frame.loc[:, FEATURES]


def fingerprint(payload):
    """Hash every decision array and scalar, retaining type and shape."""
    digest = hashlib.sha256()
    for name, part in sorted(payload.items()):
        data = np.ascontiguousarray(np.asarray(part))
        assert data.dtype.kind != "O"
        digest.update(repr((name, data.dtype.str, data.shape)).encode("utf8"))
        digest.update(data.tobytes())
    return digest.hexdigest()


def audit(case, decide):
    rng = np.random.default_rng(case.key["seed"] + 8822)
    test = case.test
    digest = fingerprint(decide(decision_view(test)))
    permutation = rng.permutation(len(test))
    permuted = test.copy()
    for field in OUTCOMES:
        permuted[field] = test[field].to_numpy()[permutation]
    masked = test.assign(**{field: np.nan for field in OUTCOMES})
    assert digest == fingerprint(decide(decision_view(permuted)))
    assert digest == fingerprint(decide(decision_view(masked)))
    return dict(**case.key, prediction_sha256=case.prediction_hash, receipt_sha256=case.receipt_hash,
                test_rows=len(test), permuted_label_changes=int((permuted.label != test.label).sum()),
                permuted_cliff_changes=int((permuted.cliff_reference != test.cliff_reference).sum()),
                blind_digest=digest, masked_match=True, permuted_match=True)


def loss(frame, classification):
    y, p = frame.label.to_numpy(), frame.pred.to_numpy()
    return (y != (p >= .5)).astype(float) if classification else (y-p)**2


def auroc(y, score):
    y = np.asarray(y, dtype=bool)
    n = int(y.sum())
    if not n or n == len(y):
        return np.nan
    return (rankdata(score)[y].sum()-n*(n+1)/2) / (n*(len(y)-n))


def proportion(n, d):
    return n/d if d else np.nan


def write(rows, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name + ".csv")
    temp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(path)


def exact_interval(values, rng, repetitions=4000):
    raw = np.asarray(values, dtype=float)
    valid = raw[np.isfinite(raw)]
    n = len(valid)
    if not n:
        return dict(n=0, change=np.nan, low=np.nan, high=np.nan, p=np.nan)
    estimate = valid.mean()
    draw = rng.integers(n, size=(repetitions, n))
    low, high = np.quantile(valid[draw].mean(axis=1), [.025, .975])
    if n > 14:
        raise ValueError("Exact sign flip intended for <=14 paired replicates")
    signs = 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) - 1
    null = np.abs((signs * valid).mean(axis=1))
    p = (null >= abs(estimate) - 1e-12).mean()
    return dict(n=n, change=estimate, low=low, high=high, p=p)


def holm(frame, families):
    result = frame.copy()
    result["p_holm"] = np.nan
    for _, family in result.groupby(families, sort=False):
        order = family.p.dropna().sort_values(kind="stable")
        adjusted = np.minimum(1, np.maximum.accumulate(order.to_numpy() * np.arange(len(order), 0, -1)))
        result.loc[order.index, "p_holm"] = adjusted
    return result


def contrasts(frame, keys, method, pairs, metrics, replicate="seed"):
    """Pair exact split identities before estimating changes, preserving undefined metrics."""
    rng = np.random.default_rng(20261127)
    wide = frame.set_index([*keys, replicate, method])[list(metrics)]
    assert wide.index.is_unique
    rows = []
    for trial, reference in pairs:
        delta = wide.xs(trial, level=method) - wide.xs(reference, level=method)
        grouped = delta.groupby(level=keys, sort=True) if keys else [((), delta)]
        for group, chunk in grouped:
            group = group if isinstance(group, tuple) else (group,)
            for metric in metrics:
                rows.append(dict(zip(keys, group), method=trial, comparator=reference, metric=metric,
                                 **exact_interval(chunk[metric], rng)))
    return holm(pd.DataFrame(rows), ["metric"])


def target_of(assay):
    return re.match(r"CHEMBL\d+", assay).group()

