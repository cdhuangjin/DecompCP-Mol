"""Study C: label-blind BRICS fusion and post-score MoleculeACE structure diagnosis."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator, rdMMPA
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import average_precision_score

from closure_common import ROOT, audit, auroc, contrasts, decision_view, holm, inventory, load_case, proportion, target_of, write

METHODS = ("roughness", "brics", "fixed", "gated", "adaptive")
PAIR_TYPES = ("stereoisomer", "single_cut_mmp", "scaffold_change", "other_similar")
GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def ring_systems(mol):
    systems = []
    for ring in mol.GetRingInfo().AtomRings():
        merged = set(ring)
        others = []
        for system in systems:
            if system & merged:
                merged |= system
            else:
                others.append(system)
        systems = [*others, merged]
    return len(systems)


def single_cut(mol):
    result = {}
    total = mol.GetNumHeavyAtoms()
    for _, fragment in rdMMPA.FragmentMol(mol, maxCuts=1, resultsAsMols=False):
        parts = [Chem.MolFromSmiles(s) for s in fragment.split(".")]
        if len(parts) != 2 or any(p is None for p in parts):
            continue
        for core, substituent in (parts, parts[::-1]):
            if 3*core.GetNumHeavyAtoms() >= 2*total:
                key = Chem.MolToSmiles(core)
                result.setdefault(key, set()).add(Chem.MolToSmiles(substituent))
    return result


def pair_type(i, j, isomeric, achiral, cores, cuts):
    if achiral[i] == achiral[j] and isomeric[i] != isomeric[j]:
        return "stereoisomer"
    if any(x != y for core in cuts[i].keys() & cuts[j].keys()
           for x in cuts[i][core] for y in cuts[j][core]):
        return "single_cut_mmp"
    if cores[i] and cores[j] and cores[i] != cores[j]:
        return "scaffold_change"
    return "other_similar"


@lru_cache(maxsize=1)
def panel(dataset):
    raw = pd.read_csv(ROOT/"data"/dataset, float_precision="round_trip")
    features_path = ROOT/"features"/(dataset+".npz")
    with np.load(features_path) as cache:
        source = cache["row"]
        counts = np.bincount(cache["owner"], minlength=len(source))
    smiles = raw.smiles.to_list()
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    assert all(mol is not None for mol in mols)
    isomeric = [Chem.MolToSmiles(m) for m in mols]
    achiral = [Chem.MolToSmiles(m, isomericSmiles=False) for m in mols]
    cores = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
    cuts = [single_cut(m) for m in mols]
    desc = pd.DataFrame(dict(mol_weight=[Descriptors.MolWt(m) for m in mols],
                             rotatable=[Lipinski.NumRotatableBonds(m) for m in mols],
                             ring_systems=[ring_systems(m) for m in mols],
                             ring_bearing=[bool(m.GetRingInfo().NumRings()) for m in mols]))
    desc["n_variants"] = pd.Series(counts, index=source)
    fp = [GENERATOR.GetFingerprint(m) for m in mols]
    generic = []
    for m in mols:
        try:
            skeleton = MurckoScaffold.MakeScaffoldGeneric(m)
        except (ValueError, RuntimeError):
            skeleton = MurckoScaffold.GetScaffoldForMol(m)
        generic.append(GENERATOR.GetFingerprint(skeleton))
    # Pinned upstream uses saved SMILES, normalized edit distance, and its generic
    # graph-framework implementation (not the Murcko cores used for classification).
    edit = process.cdist(smiles, smiles, scorer=Levenshtein.distance, dtype=np.int16, workers=1)
    length = np.array([len(s) for s in smiles])
    activity = raw["exp_mean [nM]"].to_numpy()
    assert np.isfinite(activity).all() and (activity > 0).all()
    official = raw.cliff_mol.to_numpy().astype(bool)
    reconstruction = np.zeros(len(raw), bool)
    pairs = []
    for i in range(len(raw)-1):
        js = np.arange(i+1, len(raw))
        fold = np.maximum(activity[i], activity[js])/np.minimum(activity[i], activity[js])
        mask = fold > 10
        js, fold = js[mask], fold[mask]
        structural = np.asarray(DataStructs.BulkTanimotoSimilarity(fp[i], [fp[j] for j in js])) >= .9
        framework = np.asarray(DataStructs.BulkTanimotoSimilarity(generic[i], [generic[j] for j in js])) >= .9
        string = 1-edit[i, js]/np.maximum(length[i], length[js]) >= .9
        eligible = structural | framework | string
        for j, fc, s, g, e in zip(js[eligible], fold[eligible], structural[eligible], framework[eligible], string[eligible]):
            reconstruction[[i,j]] = True
            pairs.append(dict(dataset=dataset, target=target_of(dataset), left=i, right=int(j), fold_change=fc,
                              ecfp_match=s, framework_match=g, smiles_match=e,
                              both_official=official[i] and official[j],
                              kind=pair_type(i, j, isomeric, achiral, cores, cuts)))
    pair_table = pd.DataFrame(pairs)
    agreement = dict(dataset=dataset, target=target_of(dataset), n=len(raw), pairs=len(pairs),
                     both_official_pairs=int(pair_table.both_official.sum()),
                     official_positive=int(official.sum()), reproduced_positive=int(reconstruction.sum()),
                     discordant_positive=int((reconstruction & ~official).sum()),
                     missed_official=int((official & ~reconstruction).sum()))
    return raw, desc, pair_table, agreement


def scores(features, adaptive):
    has_variant = features.n_variants.to_numpy() > 0
    roughness, brics = features.rough.to_numpy(), features.perturbation.to_numpy()
    fixed = .5*(roughness+brics)
    np.testing.assert_allclose(features.cliff, fixed, rtol=1e-13, atol=1e-13)
    return dict(row=features.source_row.to_numpy(), adaptive_weight=adaptive,
                roughness=roughness, brics=brics, fixed=fixed, gated=np.where(has_variant, fixed, roughness),
                adaptive=np.where(has_variant, (1-adaptive)*roughness+adaptive*brics, roughness))


def run_case(case, raw, desc):
    adaptive = .5*(case.cal.n_variants.to_numpy() > 0).mean()
    decision = lambda x: scores(x, adaptive)
    check = audit(case, decision)
    predicted = decision(decision_view(case.test))
    test = case.test
    source = test.source_row.to_numpy()
    truth = raw.loc[source, "cliff_mol"].to_numpy().astype(bool)
    assert np.array_equal(truth, test.cliff_reference.to_numpy())
    np.testing.assert_allclose(raw.loc[source, "y [pEC50/pKi]"], test.label, rtol=0, atol=1e-12)
    props = desc.loc[source]
    assert np.array_equal(props.n_variants, test.n_variants)
    available = props.n_variants.to_numpy() > 0
    meta = dict(**case.key, target=target_of(case.key["dataset"]), n=len(test), positives=int(truth.sum()),
                availability=available.mean(), avg_variants=props.n_variants.mean(), adaptive_weight=adaptive)
    result = [dict(**meta, method=method, auroc=auroc(truth, predicted[method]),
                   ap=average_precision_score(truth, predicted[method]) if truth.any() else np.nan)
              for method in METHODS]
    mechanics = []
    for cohort, subgroup in (("all", np.ones(len(test), dtype=bool)), ("official_cliff", truth), ("official_noncliff", ~truth)):
        for group, mask in (("all", subgroup), ("has_variants", subgroup & available),
                            ("no_variants", subgroup & ~available)):
            subset = props.iloc[mask]
            mechanics.append(dict(**case.key, target=meta["target"], cohort=cohort, variants=group,
                                  n=len(subset), prevalence=proportion(truth[mask].sum(), len(subset)),
                                  **subset.mean().to_dict()))
    return result, mechanics, check


def pair_distribution(dataset, protocol, seed, source, pair_table):
    left = pair_table.left.isin(source)
    right = pair_table.right.isin(source)
    selected = pair_table[(left | right) & pair_table.both_official]
    both = left & right
    return [dict(dataset=dataset, target=target_of(dataset), protocol=protocol, seed=seed, kind=kind,
                 pairs=int((selected.kind == kind).sum()), total=len(selected),
                 fraction=proportion((selected.kind == kind).sum(), len(selected)),
                 both_in_test=int((both & pair_table.both_official & (pair_table.kind == kind)).sum()))
            for kind in PAIR_TYPES]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.warning")
    cases = inventory("C")
    results, chemistry, checks, pairs, agreements, types = [], [], [], [], [], []
    target_inputs, seen = set(), set()
    for i, key in enumerate(cases[:2] if args.smoke else cases, 1):
        dataset = key["dataset"]
        raw, desc, pair_table, agreement = panel(dataset)
        if dataset not in target_inputs:
            target_inputs.add(dataset)
            agreements.append(agreement)
            pairs.append(pair_table)
        case = load_case(key)
        output, mechanics, check = run_case(case, raw, desc)
        results.extend(output)
        chemistry.extend(mechanics)
        checks.append(check)
        group = (dataset, key["protocol"], key["seed"])
        if group not in seen:
            seen.add(group)
            types.extend(pair_distribution(*group, case.test.source_row, pair_table))
        if i%120 == 0:
            print(f"C {i}/{len(cases)}", flush=True)
    if args.smoke:
        print("C smoke passed", len(results), agreements)
        return
    assert len(results) == 6600 and len(checks) == 1320 and len(types) == 1320 and len(agreements) == 11
    write(results, "C-per-seed")
    write(chemistry, "C-descriptors")
    write(checks, "C-blinding")
    write(pd.concat(pairs, ignore_index=True), "C-reconstructed-pairs")
    write(agreements, "C-reconstruction-audit")
    write(types, "C-pair-types")
    frame = pd.DataFrame(results)
    metrics = ["auroc", "ap"]
    comparisons = [(trial, ref) for trial, ref in (("fixed", "roughness"), ("brics", "roughness"),
                   ("gated", "fixed"), ("adaptive", "fixed"), ("gated", "roughness"), ("adaptive", "roughness"))]
    keys = ["dataset", "target", "protocol", "model"]
    assay = frame.groupby([*keys, "method"], as_index=False)[metrics + ["availability", "avg_variants"]].mean()
    target = assay.groupby(["target", "protocol", "model", "method"], as_index=False)[metrics + ["availability", "avg_variants"]].mean()
    assert len(target) == 10*3*4*5
    write(target, "C-target-means")
    write(contrasts(frame, keys, "method", comparisons, metrics), "C-assay-paired")
    targets = target.groupby(["target", "protocol", "method"], as_index=False)[metrics].mean()
    write(contrasts(targets, ["protocol"], "method", comparisons, metrics, replicate="target"), "C-target-paired")
    print("C completed", len(results), len(types), flush=True)


if __name__ == "__main__":
    main()

