"""Maps for checking a case by eye: raw I5 brightness temperature, SST, their difference and quality.

Before RTTOV has been run, or with --bt-only, just the brightness temperature is drawn.
With --zoom LON0 LON1 LAT0 LAT1 the area is drawn at the full 375 m where the image size allows.
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap
from viirs_sst import cli
from viirs_sst.grid import HRRR_375M, nearest_pixels
from viirs_sst.masking import FLAGS, WATER_TYPES

INK, MUTED, LAND, CLOUD = "#222222", "#666666", "#8c8c8c", "#d9d9d9"
QUALITY = ["#ffffff", CLOUD, "#86b6ef", "#1c5cab"]
QUALITY_TEXT = ["none / land", "cloud", "care", "good"]


def window(box):
    """375 m grid cells enclosing lon0, lon1, lat0, lat1."""
    x, y = np.meshgrid(np.linspace(box[0], box[1], 50), np.linspace(box[2], box[3], 50))
    i, j = HRRR_375M.ij(x, y)
    w = (max(0, int(i.min())), min(HRRR_375M.nx, int(i.max()) + 1),
         max(0, int(j.min())), min(HRRR_375M.ny, int(j.max()) + 1))
    if w[0] >= w[1] or w[2] >= w[3]:
        sys.exit("the area is outside the HRRR domain")
    return w


def graticule(ax, lon, lat):
    span = max(np.ptp(lon), np.ptp(lat))
    step = next(s for s in (0.1, 0.25, 0.5, 1, 2, 5, 10) if span / s <= 7)
    for v, unit in ((lon, "E"), (lat, "N")):
        levels = np.arange(np.ceil(v.min() / step), np.floor(v.max() / step) + 1) * step
        if len(levels):
            c = ax.contour(v, levels, colors=INK, linewidths=0.4, alpha=0.45)
            ax.clabel(c, fmt=lambda x, u=unit: f"{abs(x):g}°{'W' if u == 'E' and x < 0 else u}", fontsize=7)


def panel(fig, ax, data, title, lon, lat, land, cloud=None, label="K", **kw):
    ax.set_facecolor("white")
    base = np.full(data.shape, np.nan)
    if cloud is not None:
        base[cloud] = 1
    base[land] = 0
    ax.imshow(base, origin="lower", cmap=ListedColormap([LAND, CLOUD]), vmin=0, vmax=1, interpolation="nearest")
    im = ax.imshow(data, origin="lower", interpolation="nearest", **kw)
    graticule(ax, lon, lat)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#bbbbbb")
    bar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.015)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8, colors=MUTED)
    bar.set_label(label, fontsize=8, color=MUTED)
    return bar


p = cli.case_parser(__doc__)
p.add_argument("--corrected", action="store_true", help="plot the SST made with make_sst.py --correct")
p.add_argument("--surrogate", action="store_true", help="plot the TESTING ONLY SST made with the surrogate")
p.add_argument("--bt-only", action="store_true", help="plot only brightness temperature")
p.add_argument("--zoom", nargs=4, type=float, metavar=("LON0", "LON1", "LAT0", "LAT1"))
p.add_argument("--range", nargs=2, type=float, metavar=("MIN", "MAX"), help="shared BT and SST color limits [K]")
p.add_argument("--min-quality", type=int, choices=(1, 2, 3), default=2, help="lowest SST quality shown (default 2)")
p.add_argument("--pixels", type=int, default=1200, help="largest map dimension before thinning")
p.add_argument("--out", help="output PNG")
a = p.parse_args()

case = cli.load(a)
tag = ("_corrected" if a.corrected else "") + ("_SURROGATE" if a.surrogate else "")
path = case.dir / f"sst{tag}_swath.nc"
bt_only = a.bt_only or (not path.exists() and not a.surrogate and not a.corrected)
if bt_only:
    scene = case.scene()
    v = {"lat": scene.lat, "lon": scene.lon, "bt": scene.bt}
    land = (np.zeros(scene.bt.shape, bool) if scene.water_type is None
            else ~np.isin(scene.water_type, WATER_TYPES))
    good = (scene.cloud == 0) & ~land
    when, model, sst = f"{scene.time:%Y-%m-%d %H:%M}", "", None
    if not a.bt_only:
        print(f"{path.name} not found: plotting brightness temperature only")
else:
    if not path.exists():
        sys.exit(f"{path} not found; run scripts/make_sst.py first")
    ds = xr.open_dataset(path).load()
    v = {"lat": ds.lat.values, "lon": ds.lon.values, "bt": ds.bt_i5.values, "sst": ds.sst.values,
         "q": ds.quality_level.values}
    land = (ds.flags.values & FLAGS["land"]) != 0
    good = v["q"] == 3
    when, model = ds.attrs["time"][:16].replace("T", " "), ds.attrs.get("rt_model", "")

w = window(a.zoom or case.box)
use = np.isfinite(v["bt"])
k = nearest_pixels(HRRR_375M, np.where(use, v["lon"], np.nan), np.where(use, v["lat"], np.nan), w)
thin = max(1, int(np.ceil(max(k.shape) / a.pixels)))
k = k[::thin, ::thin]
if (k < 0).all():
    sys.exit("no VIIRS pixels in this area")
take = lambda x, fill: np.where(k >= 0, x.ravel()[k], fill)
lon, lat = HRRR_375M.lonlat(*np.meshgrid(np.arange(w[0], w[1], thin), np.arange(w[2], w[3], thin)))
bt, land, good = take(v["bt"], np.nan), take(land, False).astype(bool), take(good, False).astype(bool)

ref = bt[good] if good.any() else bt[np.isfinite(bt)]
if bt_only:
    lo, hi = a.range or np.percentile(ref, [1, 99])
    fig, axes = plt.subplots(1, 1, figsize=(8, 8 * k.shape[0] / k.shape[1]), layout="constrained", squeeze=False)
else:
    q, sst = take(v["q"], 0), take(v["sst"], np.nan)
    sst = np.where(q >= a.min_quality, sst, np.nan)
    if not np.isfinite(sst).any():
        sys.exit("no SST of the requested quality in this area; try --bt-only")
    fine = sst[good] if good.any() else sst[np.isfinite(sst)]
    lo, hi = a.range or (np.percentile(ref, 1), np.percentile(fine, 99))
    fig, axes = plt.subplots(2, 2, figsize=(13, 12 * k.shape[0] / k.shape[1]), layout="constrained")

ax = axes.ravel()
none = np.zeros(land.shape, bool)
# One light-to-dark-ordered scale shared by BT and SST, so the two maps compare directly.
temperature = dict(cmap="inferno", vmin=lo, vmax=hi)
bar = panel(fig, ax[0], bt, "I5 brightness temperature, unmasked (clouds are cold)", lon, lat, none, **temperature)
if not bt_only:
    cloud = q == 1
    panel(fig, ax[1], sst, "SST (skin)" + (" - SURROGATE, NOT RTTOV" if a.surrogate else ""), lon, lat, land, cloud,
          **temperature)
    d = sst - bt
    ok = d[np.isfinite(d)]
    panel(fig, ax[2], d, "SST minus BT (atmosphere and emissivity)", lon, lat, land, cloud,
          cmap="Blues", vmin=np.percentile(ok, 1), vmax=np.percentile(ok, 99))
    b = panel(fig, ax[3], np.where(k >= 0, q, np.nan), "Quality level", lon, lat, none, label="",
              cmap=ListedColormap(QUALITY), norm=BoundaryNorm(np.arange(-0.5, 4), 4))
    b.set_ticks(range(4), labels=[f"{n} {t}" for n, t in enumerate(QUALITY_TEXT)])
scale = f"{0.375 * thin:g} km map cells" + (f" (every {thin}th of 375 m)" if thin > 1 else "")
head = f"{case.sensor.name} VIIRS, {when} UTC, {case.cfg['source']}, {scale}"
if a.surrogate and not bt_only:
    head += "\nSURROGATE atmosphere: for software testing, not a real SST"
fig.suptitle(head, fontsize=11, color=INK, x=0.01, ha="left")
kind = "bt" if bt_only else f"sst{tag}"
out = a.out or case.dir / f"plot_{kind}{'_zoom' if a.zoom else ''}.png"
fig.savefig(out, dpi=130)
print(out)
