"""Render post hoc MoleculeACE examples solely from frozen files."""
import io
import json
from hashlib import sha256

import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import BRICS, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.Scaffolds import MurckoScaffold

from closure_common import ROOT, OUT, load_case
from closure_figures import plt, save, DEST, SUB, target
from features import variants

POLICY = ("RF, seed 0, scaffold_new. Both endpoints must be in the frozen test fold, "
          "official positives, and at least 1.0 pKi units apart. For CHEMBL1862 use single-cut MMPs with "
          "at least one member having a valid variant, deletion sensitivity above the median among "
          "variant-bearing test molecules, and fixed-blend rank at or above percentile 75. "
          "For CHEMBL264 use scaffold-change pairs with at least one zero-variant member gaining "
          "at least 15 percentile points after gating. In each panel maximize measured pair separation, "
          "then sort ascending by the two source rows and focal row. Ranks are average-tie percentiles "
          "over all test molecules for each score. Selection is retrospective and illustrates the audited "
          "failure modes. It was performed after all benchmark decisions and metrics were frozen.")


def select():
    pairs = pd.read_csv(OUT/"C-reconstructed-pairs.csv", float_precision="round_trip")
    results, inputs = [], {}
    for ds, kind in (("CHEMBL1862_Ki.csv","single_cut_mmp"), ("CHEMBL264_Ki.csv","scaffold_change")):
        case = load_case(dict(dataset=ds, protocol="scaffold_new",seed=0,model="RF"))
        data_file = ROOT/"data"/ds
        raw = pd.read_csv(data_file, float_precision="round_trip")
        assert raw.index.is_unique
        inputs[ds] = {"data_sha256":sha256(data_file.read_bytes()).hexdigest(),
                      "prediction_sha256":case.prediction_hash}
        t = case.test.set_index("source_row").copy()
        t["gated"] = t.cliff.where(t.n_variants.gt(0),t.rough)
        t["fixed_rank"] = t.cliff.rank(pct=True)
        t["gated_rank"] = t.gated.rank(pct=True)
        t["gain"] = t.gated_rank-t.fixed_rank
        assert np.array_equal(raw.loc[t.index,"cliff_mol"].astype(bool),t.cliff_reference)
        np.testing.assert_allclose(raw.loc[t.index,"y [pEC50/pKi]"], t.label, atol=1e-12,rtol=0)
        med = t.loc[t.n_variants.gt(0),"perturbation"].median()
        if kind=="single_cut_mmp":
            eligible = t.n_variants.gt(0)&t.perturbation.gt(med)&t.fixed_rank.ge(.75)
        else:
            eligible = t.n_variants.eq(0)&t.gain.ge(.15)
        options=[]
        pool=pairs.query("dataset==@ds and kind==@kind and both_official")
        for pair in pool.itertuples():
            if pair.left not in t.index or pair.right not in t.index:
                continue
            delta = abs(t.loc[pair.left,"label"]-t.loc[pair.right,"label"])
            np.testing.assert_allclose(delta,np.log10(pair.fold_change),atol=1e-11,rtol=0)
            if delta>=1:
                options.extend((-delta,pair.left,pair.right,row) for row in (pair.left,pair.right) if eligible.loc[row])
        negative_delta,left,right,focal=min(options)
        assert bool(raw.loc[left,"cliff_mol"]) and bool(raw.loc[right,"cliff_mol"])
        for row in (focal,right if focal==left else left):
            info=t.loc[row]
            canonical=Chem.MolToSmiles(Chem.MolFromSmiles(raw.loc[row,"smiles"]),isomericSmiles=True)
            assert len(variants(Chem.MolFromSmiles(canonical)))==int(info.n_variants)
            results.append(dict(target=ds.split("_")[0],dataset=ds,pair_type=kind,source_row=row,
                                focal=row==focal,smiles=canonical,pki=float(raw.loc[row,"y [pEC50/pKi]"]),
                                delta_pki=-negative_delta,variants=int(info.n_variants),
                                **{k:float(info[k]) for k in ("rough","perturbation","cliff","gated","fixed_rank","gated_rank")},
                                positive_variant_median=float(med),eligible_oriented_pairs=len(options)))
    return results,inputs


def accepted_cut(mol, partner):
    kept = {Chem.MolToSmiles(x) for x in variants(mol)}
    candidates=[]
    for (a,b),_ in BRICS.FindBRICSBonds(mol,randomizeOrder=False):
        bond=mol.GetBondBetweenAtoms(a,b).GetIdx()
        broken=Chem.FragmentOnBonds(mol,[bond],addDummies=False)
        mapping=[]
        try:
            fragments=Chem.GetMolFrags(broken,asMols=True,sanitizeFrags=True,fragsMolAtomMapping=mapping)
        except ValueError:
            continue
        if len(fragments)!=2:
            continue
        core=max(range(2),key=lambda i:fragments[i].GetNumHeavyAtoms())
        key=Chem.MolToSmiles(fragments[core])
        if key in kept:
            shared = partner.HasSubstructMatch(fragments[1-core])
            candidates.append((shared,key,bond,mapping[1-core]))
    shared,_,bond,atoms=min(candidates)
    assert not shared, 'Expected an accepted focal deletion of a fragment absent from the partner'
    return list(atoms),[bond]


def draw(row, partner):
    mol=Chem.MolFromSmiles(row["smiles"])
    rdDepictor.Compute2DCoords(mol,canonOrient=True)
    atoms,bonds=[],[]
    color=(.82,.37,.10)
    if row["pair_type"]=="single_cut_mmp" and row["focal"]:
        atoms,bonds=accepted_cut(mol,Chem.MolFromSmiles(partner["smiles"]))
    elif row["pair_type"]=="scaffold_change":
        core=MurckoScaffold.GetScaffoldForMol(mol)
        atoms=list(mol.GetSubstructMatch(core))
        assert atoms
        atom_set=set(atoms)
        bonds=[b.GetIdx() for b in mol.GetBonds() if {b.GetBeginAtomIdx(),b.GetEndAtomIdx()}<=atom_set]
        color=(.17,.52,.61) if row["focal"] else (.48,.31,.63)
    canvas=rdMolDraw2D.MolDraw2DCairo(1120,720)
    opts=canvas.drawOptions()
    opts.bondLineWidth=4.5
    opts.minFontSize=40
    opts.maxFontSize=56
    opts.padding=.08
    canvas.DrawMolecule(mol,highlightAtoms=atoms,highlightBonds=bonds,
                        highlightAtomColors=dict.fromkeys(atoms,color),highlightBondColors=dict.fromkeys(bonds,color))
    canvas.FinishDrawing()
    return np.asarray(Image.open(io.BytesIO(canvas.GetDrawingText())).convert("RGB"))


def render(rows):
    fig=plt.figure(figsize=(7,5.4),layout="constrained")
    top,bottom=fig.subfigures(2,1,height_ratios=[1.13,1])
    target(top)
    for panel, pair in zip(bottom.subfigures(1,2), (rows[:2],rows[2:])):
        focal,partner=pair
        positive=focal["pair_type"]=="single_cut_mmp"
        label="C  CHEMBL1862 · Single-cut MMP" if positive else "D  CHEMBL264 · Scaffold change"
        detail=(f"BRICS {focal['perturbation']:.3f} vs median {focal['positive_variant_median']:.3f}"
                if positive else f"Focal rank {100*focal['fixed_rank']:.0f}% → {100*focal['gated_rank']:.0f}% after gating")
        panel.suptitle(f"{label}\nΔpKi {focal['delta_pki']:.2f}  ·  {detail}",fontsize=8.5)
        for ax,row,other in zip(panel.subplots(1,2),pair,reversed(pair)):
            ax.imshow(draw(row,other))
            ax.set_axis_off()
            role="Focal" if row["focal"] else "Partner"
            ax.text(.5,-.015,f"{role} {row['source_row']}  ·  pKi {row['pki']:.2f}\n{row['variants']} variants",
                    transform=ax.transAxes,ha="center",va="top",fontsize=8)
    save(fig,DEST/"fig5-targets")



def render_toc():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig = plt.figure(figsize=(3.25,1.75))
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    ink="#162C3A"

    def box(x,y,w,h,label,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.006,rounding_size=.018",
                                   lw=.75,edgecolor=ink,facecolor=color))
        ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=8,color=ink)

    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",lw=.85,mutation_scale=7,color=ink))

    box(.04,.76,.43,.17,"Chemical novelty","#D9EAF5")
    box(.53,.76,.43,.17,"Local sensitivity","#F9EAD4")
    arrow((.25,.75),(.37,.65))
    arrow((.75,.75),(.63,.65))
    box(.18,.47,.64,.17,"Dual-channel stress test","#E9EEF1")
    outcomes = ((.025,"Routing\ncollapse","#D9EAF5"),(.355,"Selective\ncoverage cost","#DDEFE7"),
                (.685,"MMP vs\nscaffold cliffs","#F9EAD4"))
    for x,label,color in outcomes:
        arrow((.5,.455),(x+.145,.337))
        box(x,.08,.29,.245,label,color)
    save(fig,SUB/"TOC-graphic")
    with Image.open(SUB/"TOC-graphic.png") as source:
        source.convert("RGB").save(SUB/"TOC-graphic.tif",dpi=(600,600),compression="tiff_lzw")


if __name__=="__main__":
    rows,inputs=select()
    render(rows)
    render_toc()
    result=dict(policy=POLICY, inputs=inputs,
                pairs_sha256=sha256((OUT/"C-reconstructed-pairs.csv").read_bytes()).hexdigest(), molecules=rows)
    (SUB/"moleculeace-case-evidence.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

