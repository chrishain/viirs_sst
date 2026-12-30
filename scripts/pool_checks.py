"""Combine the ACSPO, channel and buoy checks of several cases.

    python scripts/pool_checks.py data/*/n2?_earthaccess
"""
import csv
import sys
from pathlib import Path
import numpy as np
import xarray as xr

VAPOUR = (0, 8, 12, 16, 22, 30, 60)
COLS = {"I5": "sst_I5", "M15": "sst_M15", "M16": "sst_M16", "M15+M16": "split", "I5 adj": "i5_fixed"}
SKIN = -0.17


def med(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return f"{np.median(d):+.2f} ({1.4826 * np.median(np.abs(d - np.median(d))):.2f})" if d.size else "-"


def sd(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return f"{np.median(d):+.2f} ({d.std():.2f}) {d.size:3d}" if d.size else "-"


dirs = [Path(p) for a in sys.argv[1:] for p in sorted(Path().glob(a)) if (Path(p) / "channel_match.nc").exists()]
print("SATELLITE MINUS ACSPO, skin adjusted: median (robust spread) [K]")
print(f"{'case':20s}{'vapour':>8s}{'pixels':>9s}" + "".join(f"{c:>15s}" for c in COLS))
pool = {}
for d in dirs:
    m = xr.open_dataset(d / "channel_match.nc").load()
    ref, v = m.acspo.values + SKIN, m.pwat.values
    for lo, hi in ((0, 60), *zip(VAPOUR[:-1], VAPOUR[1:])):
        k = (v >= lo) & (v < hi)
        if k.sum() < 2000:
            continue
        diff = {c: m[n].values[k] - ref[k] for c, n in COLS.items()}
        name = d.parent.name if hi - lo == 60 else ""
        print(f"{name:20s}{'all' if name else f'{lo}-{hi}':>8s}{k.sum():9,}" + "".join(f"{med(x):>15s}" for x in diff.values()))
        if not name:
            pool.setdefault((lo, hi), []).append({c: np.nanmedian(x) for c, x in diff.items()})
print("\nscene medians by vapour: mean over scenes [lowest, highest]")
for (lo, hi), rows in sorted(pool.items()):
    print(f"{lo:3d}-{hi:<3d} mm, {len(rows)} scenes" + "".join(
        f"{np.mean(x):+8.2f} [{min(x):+.2f},{max(x):+.2f}]" for x in ([r[c] for r in rows] for c in ("I5", "M15", "M15+M16", "I5 adj"))))

rows = []
for d in dirs:
    if (d / "buoy_match.csv").exists():
        rows += [dict(r, case=d.parent.name) for r in csv.DictReader(open(d / "buoy_match.csv"))]
val = lambda c, k: [float(r[c]) for r, u in zip(rows, k) if u]
cols = ("I5", "ACSPO", "M15", "M15+M16", "I5 adj")
print(f"\nSATELLITE MINUS BUOY: {len(rows)} matches, {len({r['id'] for r in rows})} different buoys; median (sd) count [K]")
print(f"{'':26s}" + "".join(f"{c:>19s}" for c in cols))
v = np.array([float(r["vapour"]) for r in rows])
groups = [("all", v > -1), ("drifters", np.array([r["kind"] == "drifter" for r in rows]))]
groups += [(f"vapour {lo}-{hi} mm", (v >= lo) & (v < hi)) for lo, hi in zip(VAPOUR[:-1], VAPOUR[1:])]
groups += [(c, np.array([r["case"] == c for r in rows])) for c in sorted({r["case"] for r in rows})]
for name, k in groups:
    if k.any():
        print(f"{name:26s}" + "".join(f"{sd(val(c, k)):>19s}" for c in cols))
