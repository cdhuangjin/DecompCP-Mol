"""Verify or acquire the pinned public inputs. This command does not train models."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(path, checksum):
    if not path.is_file() or digest(path.read_bytes()) != checksum:
        raise ValueError(f"Absent or mismatched input: {path}")


def fetch(path, url, checksum):
    if path.exists():
        verify(path, checksum)
        return
    with urlopen(url, timeout=90) as response:
        raw = response.read()
    for payload in (raw, raw.replace(b"\r\n", b"\n"), raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")):
        if digest(payload) == checksum:
            path.write_bytes(payload)
            return
    raise ValueError(f"Upstream bytes do not match the archived version: {url}")


def main():
    app = argparse.ArgumentParser(description=__doc__)
    app.add_argument("--data-dir", type=Path, default=ROOT/"data")
    app.add_argument("--download", action="store_true")
    args = app.parse_args()
    records = json.loads((ROOT/"records/manifest.json").read_text(encoding="utf-8"))
    if args.download:
        args.data_dir.mkdir(parents=True, exist_ok=True)
    for row in records:
        dest = args.data_dir/row["file"]
        if row.get("raw_file"):
            raw = args.data_dir/row["raw_file"]
            if args.download:
                fetch(raw, row["source"], row["raw_sha256"])
                if not dest.exists():
                    import pandas as pd
                    source = pd.read_csv(raw, sep="\t")
                    human = source.loc[source.Species.eq("Homo sapiens")].rename_axis("original_row").reset_index()
                    for ending in ("\n", "\r\n"):
                        payload = human.to_csv(sep="\t", index=False, lineterminator=ending).encode()
                        if digest(payload) == row["sha256"]:
                            dest.write_bytes(payload)
                            break
            verify(raw, row["raw_sha256"])
        elif args.download:
            fetch(dest, row["source"], row["sha256"])
        verify(dest, row["sha256"])
    print(f"{len(records)} analysis inputs verified")


if __name__ == "__main__":
    main()
