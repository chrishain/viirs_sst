"""Maps of a composite: SST, age of the observation, number of good observations and their spread.

    python scripts/plot_composite.py data/gulf/composite/gulf_20260701_8d_night.nc [--zoom LON0 LON1 LAT0 LAT1] [--range MIN MAX]
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import ListedColormap
from viirs_sst.grid import HRRR_375M

PASSES = {"night": "night only", "day": "day only", "all": "day and night"}
INK, MUTED, LAND, EMPTY = "#222222", "#666666", "#8c8c8c", "#d9d9d9"

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("file")
p.add_argument("--zoom", nargs=4, type=float, metavar=("LON0", "LON1", "LAT0", "LAT1"))
p.add_argument("--range", nargs=2, type=float, metavar=("MIN", "MAX"), help="SST color limits [K]")
p.add_argument("--min-quality", type=int, choices=(2, 3), default=2)
p.add_argument("--pixels", type=int, default=1600, help="largest map dimension before thinning")
p.add_argument("--out")
a = p.parse_args()

ds = xr.open_dataset(a.file)[["sst", "age", "good_count", "sst_spread", "quality_level", "surface"]].load()
if a.zoom:
    x, y = np.meshgrid(np.linspace(*a.zoom[:2], 50), np.linspace(*a.zoom[2:], 50))
    i, j = HRRR_375M.ij(x, y)
    ds = ds.sel(x=slice(i.min(), i.max()), y=slice(j.min(), j.max()))
if not ds.sizes["x"] or not ds.sizes["y"]:
    raise SystemExit("the area is outside the composite")
thin = max(1, int(np.ceil(max(ds.sizes["x"], ds.sizes["y"]) / a.pixels)))
ds = ds.isel(x=slice(None, None, thin), y=slice(None, None, thin))
lon, lat = HRRR_375M.lonlat(*np.meshgrid(ds.x.values, ds.y.values))
sea, ok = ds.surface.values == 1, ds.quality_level.values >= a.min_quality
if not ok.any():
    raise SystemExit("no SST of the requested quality in this area")
base = np.where(sea, 1.0, np.where(ds.surface.values == 2, 0.0, np.nan))
sst = np.where(ok, ds.sst.values, np.nan)
lo, hi = a.range or np.nanpercentile(sst, [1, 99])
days = int(round(float((np.datetime64(ds.period_end[:19]) - np.datetime64(ds.period_start[:19])) / np.timedelta64(1, "D"))))
count = np.where(sea, ds.good_count.values, np.nan).astype("f4")
spread = ds.sst_spread.values
top = np.nanpercentile(spread, 98) if np.isfinite(spread).any() else 1
panels = [("SST (skin), newest usable value", sst, "K", dict(cmap="inferno", vmin=lo, vmax=hi)),
          ("Age at the end of the target day", np.where(ok, ds.age.values / 24, np.nan), "days",
           dict(cmap=plt.get_cmap("Blues", days), vmin=0, vmax=days)),
          ("Good observations in the period", count, "", dict(cmap="Blues", vmin=0, vmax=max(1, np.nanpercentile(count, 99)))),
          ("Spread of the good observations", spread, "K", dict(cmap="Blues", vmin=0, vmax=top))]

fig, axes = plt.subplots(2, 2, figsize=(14, 12.5 * sst.shape[0] / sst.shape[1] + 0.6), layout="constrained")
span = max(np.ptp(lon), np.ptp(lat))
step = next(s for s in (0.1, 0.25, 0.5, 1, 2, 5) if span / s <= 7)
for ax, (title, data, unit, kw) in zip(axes.ravel(), panels):
    ax.imshow(base, origin="lower", cmap=ListedColormap([LAND, EMPTY]), vmin=0, vmax=1, interpolation="nearest")
    im = ax.imshow(data, origin="lower", interpolation="nearest", **kw)
    for v, neg, pos in ((lon, "W", "E"), (lat, "S", "N")):
        c = ax.contour(v, np.arange(np.ceil(v.min() / step), np.floor(v.max() / step) + 1) * step, colors=INK,
                       linewidths=0.4, alpha=0.4, linestyles="solid")
        ax.clabel(c, fmt=lambda t, n=neg, q=pos: f"{abs(t):g}°{n if t < 0 else q}", fontsize=7)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#bbbbbb")
    bar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.015)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=MUTED)
    bar.set_label(unit, fontsize=8, color=MUTED)
fig.suptitle(f"VIIRS 375 m SST composite for {ds.target_day}, last {days} days, {ds.scenes} scenes ({PASSES[ds.passes]}); "
             f"map cells {0.375 * thin:g} km. Dark gray land, light gray no value", fontsize=11, color=INK, x=0.01, ha="left")
out = a.out or Path(a.file).with_suffix("").as_posix() + ("_zoom" if a.zoom else "") + ".png"
fig.savefig(out, dpi=120)
print(out)
