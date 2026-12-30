"""Compare SST made with HRRR and with GFS, on the same pixels and the same buoys.

    python scripts/compare_atmospheres.py config/case_gulf_20260707.yml [more cases]
Run check_case.sh for each case first, without and with `--atmosphere gfs`.
"""
import csv
import sys
import numpy as np
import xarray as xr
from viirs_sst.case import Case

SKIN = -0.17        # skin minus the depth ACSPO and buoys report [K]
COLS = {"I5": "sst_I5", "M15": "sst_M15", "M15+M16": "split", "I5 adj": "i5_fixed"}


def spread(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def text(x):
    x = x[np.isfinite(x)]
    return f"{np.median(x):+.2f} ({spread(x):.2f})" if x.size > 2 else "-"


def common(a, b):
    """Rows of two channel_match files at the same ACSPO pixel."""
    ka, kb = (np.rint(np.stack([d.lat.values, d.lon.values], 1).astype("f8") * 1e4).astype("i8") @ [10_000_000, 1] for d in (a, b))
    _, i, j = np.intersect1d(ka, kb, return_indices=True)
    return a.isel(match=i), b.isel(match=j)


def buoys(case):
    with open(case.dir / "buoy_match.csv") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


pool = []
for path in sys.argv[1:]:
    h, g = Case.load(path, atmosphere="hrrr"), Case.load(path, atmosphere="gfs")
    a, b = (xr.open_dataset(c.dir / "channel_match.nc").load() for c in (h, g))
    na, nb = a.sizes["match"], b.sizes["match"]
    a, b = common(a, b)
    ref = a.acspo.values.astype("f8") + SKIN
    print(f"\n{h.cfg['name']}: {ref.size:,} pixels in both ({na:,} HRRR, {nb:,} GFS)")
    d = b.pwat.values - a.pwat.values
    print(f"  vapour HRRR {np.nanmedian(a.pwat.values):.1f} mm; GFS minus HRRR {text(d)} mm, {text(100 * d / a.pwat.values)} %")
    print("  minus ACSPO skin, median (robust spread) [K]" + "".join(f"{c:>16s}" for c in COLS))
    diff = {}
    for name, m in (("HRRR", a), ("GFS", b)):
        diff[name] = {c: m[v].values - ref for c, v in COLS.items()}
        print(f"    {name:42s}" + "".join(f"{text(x):>16s}" for x in diff[name].values()))
    print(f"    {'GFS minus HRRR':42s}" + "".join(f"{text(diff['GFS'][c] - diff['HRRR'][c]):>16s}" for c in COLS))
    x, y = diff["HRRR"]["I5"], diff["GFS"]["I5"]
    k = np.isfinite(x) & np.isfinite(y)
    print(f"    I5 error, HRRR against GFS: correlation {np.corrcoef(x[k], y[k])[0, 1]:.2f}; GFS closer on {100 * np.mean(abs(y[k]) < abs(x[k])):.0f}% of pixels")
    ba, bb = buoys(h), buoys(g)
    ids = [i for i in ba if i in bb]
    pool += [(h.cfg["name"], ba[i], bb[i]) for i in ids]

print("\nminus buoys (skin adjusted), same buoys in both: median (standard deviation) [K]")
for label in ["all", *dict.fromkeys(p[0] for p in pool)]:
    rows = [p for p in pool if label in ("all", p[0])]
    for name, n in (("HRRR", 1), ("GFS", 2)):
        cells = []
        for f in COLS:
            v = np.array([[float(r[k][f]) for k in (1, 2)] for r in rows])
            v = v[np.isfinite(v).all(1), n - 1]
            cells.append(f"{np.median(v):+.2f} ({v.std():.2f}) n={v.size:<3d}" if v.size else "-")
        print(f"{label if name == 'HRRR' else '':22s}{name:5s}" + "".join(f"{c:>22s}" for c in cells))
