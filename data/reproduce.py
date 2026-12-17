"""Recompute image means and paired counts. Run with Python 3.8+."""
import csv
from math import isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
METHODS = "raw boxcar goldstein nlinsar dncnn monet no_prior fixed025 swin".split()


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def scores(rows, key):
    values = [float(r[key]) for r in rows]
    if not all(isfinite(x) and x >= 0 for x in values):
        raise ValueError(key)
    return values


patches = []
for path in sorted(ROOT.glob("N*E*.csv")):
    rows = read(path)
    assert all(r["tile_id"] == path.stem for r in rows)
    patches.extend(rows)
regions = read(ROOT / "terrain.csv")
assert len(patches) == len({r["sample"] for r in patches}) == 1450
assert len(regions) == len({r["region"] for r in regions}) == 6

for title, rows, suffix in [
    ("Wishart wrapped", patches, "_wrapped"),
    ("Wishart unwrapped", patches, "_unwrapped"),
    ("Sentinel-1 terrain reference", regions, ""),
]:
    print(f"\n{title}: mean RMSE (rad) | number with lower Swin-InSAR RMSE")
    adaptive = scores(rows, "swin" + suffix)
    for method in METHODS:
        values = scores(rows, method + suffix)
        wins = sum(a < b for a, b in zip(adaptive, values))
        count = "-" if method == "swin" else f"{wins}/{len(rows)}"
        print(f"{method:12} {mean(values):.4f} | {count}")
