"""Stage A (weather model humidity) against Stage B (humidity from M15 and M16), on the same pixels and buoys.

    python scripts/compare_correction.py 'data/*/n20_earthaccess'
For each case first run make_sst.py, compare_acspo.py and compare_buoys.py, then again corrected:
    make_sst.py CASE --correct;  compare_acspo.py CASE --sst sst_corrected_swath.nc;  compare_buoys.py likewise
"""
import csv
import sys
from pathlib import Path
import numpy as np
import xarray as xr
from scipy.ndimage import uniform_filter

SKIN = -0.17
VAPOUR = ((0, 12), (12, 20), (20, 30), (30, 40), (40, 70))


def text(x):
    x = np.asarray(x, "f8")
    x = x[np.isfinite(x)]
    return f"{np.median(x):+.2f} ({1.4826 * np.median(np.abs(x - np.median(x))):.2f})" if x.size > 2 else "-"


def load(folder):
    a, b = (xr.open_dataset(folder / f"acspo_match{t}.nc").load() for t in ("", "_corrected"))
    key = lambda d: np.rint(np.stack([d.lat.values, d.lon.values], 1).astype("f8") * 1e4).astype("i8") @ [10_000_000, 1]
    _, i, j = np.intersect1d(key(a), key(b), return_indices=True)
    return a.isel(match=i), b.isel(match=j), a.sizes["match"], b.sizes["match"]


def fronts(folder):
    """Does the correction change 375 m structure? Compare SST minus its 3 km mean in both products."""
    a, b = (xr.open_dataset(folder / f"sst{t}_swath.nc")[["sst", "quality_level", "transmittance"]].load() for t in ("", "_corrected"))
    s = [np.where((a.quality_level == 3) & (b.quality_level == 3), d.sst, np.nan) for d in (a, b)]
    n = uniform_filter(np.isfinite(s[0]).astype("f8"), 9)
    detail = [v - uniform_filter(np.nan_to_num(v - 290.0).astype("f8"), 9) - 290.0 for v in s]
    k = n > 0.999
    x, y = detail[0][k], detail[1][k]
    return np.corrcoef(x, y)[0, 1], y.std() / x.std(), float(np.median((a.transmittance / b.transmittance).values[k]))


folders = [p for a in sys.argv[1:] for p in sorted(Path().glob(a)) if (p / "acspo_match_corrected.nc").exists()]
print("minus ACSPO as skin temperature, same pixels: median (robust spread) [K]")
print(f"{'case':20s}{'vapour':>8s}{'pixels':>9s}{'model humidity':>16s}{'corrected':>15s}{'predicted 1 sigma':>19s}{'inside 2 sigma':>16s}   detail: correlation, size, tau ratio")
pool = []
for f in folders:
    a, b, na, nb = load(f)
    ref = a.acspo.values.astype("f8") + SKIN
    x, y, u = a.sst.values - ref, b.sst.values - ref, b.uncertainty.values
    pool.append((x, y, u, a.uncertainty.values, a.pwat.values))
    r, size, ratio = fronts(f)
    print(f"{f.parent.name:20s}{np.nanmedian(a.pwat.values):8.0f}{ref.size:9,}{text(x):>16s}{text(y):>15s}{np.median(u):19.2f}"
          f"{100 * np.mean(np.abs(y) < 2 * u):15.0f}%   {r:.3f}, {size:.2f}, {ratio:.2f}")
x, y, u, ua, v = map(np.concatenate, zip(*pool))
print("\nall cases by vapour [mm]")
for lo, hi in VAPOUR:
    k = (v >= lo) & (v < hi)
    if k.sum() > 500:
        print(f"  {lo:2d}-{hi:<3d}{k.sum():11,}   model {text(x[k])}, predicted {np.median(ua[k]):.2f};  corrected {text(y[k])}, "
              f"predicted {np.median(u[k]):.2f}, inside 2 sigma {100 * np.mean(np.abs(y[k]) < 2 * u[k]):.0f}%")

rows = []
for f in folders:
    if not all((f / f"buoy_match{t}.csv").exists() for t in ("", "_corrected")):
        continue
    a, b = ({r["id"]: r for r in csv.DictReader(open(f / f"buoy_match{t}.csv"))} for t in ("", "_corrected"))
    rows += [(f.parent.name, *(float(d["I5"]) for d in (a[i], b[i])), float(a[i]["ACSPO"]), float(a[i]["vapour"])) for i in a if i in b]
print("\nminus buoys as skin temperature, same buoys: median (standard deviation) [K]")
d = np.array([r[1:] for r in rows])
for title, k in [("all", d[:, 3] > -1), *((f"vapour {lo}-{hi} mm", (d[:, 3] >= lo) & (d[:, 3] < hi)) for lo, hi in VAPOUR),
                 *((n, np.array([r[0] == n for r in rows])) for n in dict.fromkeys(r[0] for r in rows))]:
    if k.any():
        print(f"  {title:22s} n={k.sum():<4d}" + "".join(f"{name} {np.median(d[k, c]):+.2f} ({d[k, c].std():.2f})   "
                                                       for c, name in enumerate(("model", "corrected", "ACSPO"))))
