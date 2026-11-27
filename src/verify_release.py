"""Verify the release hashes and headline row counts with the standard library."""
import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
lines = (root/"records/release-sha256.txt").read_text(encoding="utf-8").splitlines()
for line in lines:
    checksum, path = line.split("  ", 1)
    assert hashlib.sha256((root/path).read_bytes()).hexdigest() == checksum, path
for name, count in {"table1-regression":1372,"table2-classification":392,
                    "table3-representative-panels":36,"moleculeace-target-weighted":40,
                    "table4-paired-ablations":2772}.items():
    with (root/"tables"/(name+".csv")).open(encoding="utf-8",newline="") as f:
        assert sum(1 for _ in csv.DictReader(f)) == count, name
print(f"{len(lines)} hashes and 5 table row counts verified")
