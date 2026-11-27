from pathlib import Path
import hashlib
import json
import pandas as pd

def human_endpoint(root,entry):
    dest=root/"data/ppbr_az_human.tsv"
    raw=pd.read_csv(root/"data"/entry["file"],sep="\t")
    human=raw.loc[raw.Species=="Homo sapiens"].rename_axis("original_row").reset_index()
    tmp=dest.with_suffix(".verify.tmp")
    human.to_csv(tmp,sep="\t",index=False)
    if dest.exists():
        assert dest.read_bytes()==tmp.read_bytes(),"human PPBR endpoint differs from archived input"
        tmp.unlink()
    else:
        tmp.replace(dest)
    return dict(entry,file=dest.name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                rows=len(human),raw_file=entry["file"],raw_sha256=entry["sha256"],
                filter="Species == Homo sapiens, default PyTDC ADME loader")
