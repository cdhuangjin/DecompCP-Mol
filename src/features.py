"""Construct reproducible ECFP4 arrays and predictions under single BRICS side-chain deletions."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, rdFingerprintGenerator
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

ROOT = Path(__file__).resolve().parents[1]
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def variants(mol, limit=4):
    """Cut one non-ring BRICS bond, retain at least 75% of heavy atoms, H-cap and sanitize."""
    if len(Chem.GetMolFrags(mol)) != 1:
        return []
    cleaned = {}
    for (a,b),_ in BRICS.FindBRICSBonds(mol,randomizeOrder=False):
        bond = mol.GetBondBetweenAtoms(a,b)
        cut = Chem.FragmentOnBonds(mol,[bond.GetIdx()],addDummies=False)
        try:
            pieces = Chem.GetMolFrags(cut,asMols=True,sanitizeFrags=True)
            if len(pieces) != 2:
                continue
            core = max(pieces,key=lambda m:m.GetNumHeavyAtoms())
            if core.GetNumHeavyAtoms() < .75*mol.GetNumHeavyAtoms():
                continue
            key = Chem.MolToSmiles(core)
            if any(atom.GetNumRadicalElectrons() for atom in core.GetAtoms()):
                continue
            cleaned[key] = core
        except ValueError:
            continue
    return [cleaned[key] for key in sorted(cleaned)[:limit]]

def features(entry):
    name = entry["file"]
    folder = ROOT/"features"
    folder.mkdir(exist_ok=True)
    out = folder/(name+".npz")
    if not out.exists():
        RDLogger.DisableLog("rdApp.warning")
        mols = pd.read_csv(ROOT/"splits"/name/"molecules.csv")
        x, alternate, owner, scaffold = [],[],[],[]
        for i,smiles in enumerate(mols.smiles):
            mol=Chem.MolFromSmiles(smiles)
            x.append(GEN.GetFingerprintAsNumPy(mol))
            scaffold.append(MurckoScaffoldSmiles(mol=mol))
            for alt in variants(mol):
                alternate.append(GEN.GetFingerprintAsNumPy(alt))
                owner.append(i)
        temp=out.with_suffix(".partial.npz")
        np.savez_compressed(temp,x=x,alternate=np.array(alternate,dtype=np.uint8).reshape(-1,2048),
                            owner=np.array(owner,dtype=int),row=mols.source_row.to_numpy(),scaffold=scaffold)
        os.replace(temp,out)
    with np.load(out) as z:
        return dict(z)

if __name__=="__main__":
    import json
    for item in json.loads((ROOT/"records/manifest.json").read_text()):
        vals=features(item)
        print(item["file"],len(vals["row"]),len(vals["alternate"]),flush=True)
