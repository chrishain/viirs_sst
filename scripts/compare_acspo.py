"""Compare a case's SST with NOAA ACSPO (L2P, 750 m) from the same overpass.

Downloads the ACSPO file from PO.DAAC (Earthdata login), averages our 375 m pixels onto ACSPO pixels,
prints statistics, and writes acspo_match.nc and plot_acspo.png to the case folder.
ACSPO is a sub-skin SST regressed to buoys; a skin SST should be about 0.17 K colder.
"""
import sys
from datetime import datetime, timedelta
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap
from scipy.spatial import cKDTree
from viirs_sst import cli, io_nasa
from viirs_sst.grid import HRRR, HRRR_375M, nearest_pixels

PRODUCT = {"snpp": "VIIRS_NPP-STAR-L2P-v2.80", "n20": "VIIRS_N20-STAR-L2P-v2.80", "n21": "VIIRS_N21-STAR-L2P-v2.80"}
SKIN = -0.17            # skin minus sub-skin [K], Donlon et al. (2002) at moderate wind
MAX_KM = 0.8


def fetch(case):
    """ACSPO files (10 minutes each) that overlap the 6-minute NASA granule."""
    import earthaccess
    start = datetime.fromisoformat(case.selection()["start"])
    lon0, lon1, lat0, lat1 = case.box
    t = [(start + timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M:%S") for m in (0.1, 5.9)]
    found = earthaccess.search_data(short_name=PRODUCT[case.sensor.key], temporal=tuple(t),
                                    bounding_box=(lon0, lat0, lon1, lat1), count=10)
    if not found:
        sys.exit(f"no ACSPO file for this overpass in {PRODUCT[case.sensor.key]} (NOAA-21 was missing at NASA in 2026)")
    return io_nasa.download(found, case.dir.parent / "acspo")


def read(path, box):
    d = xr.open_dataset(path, decode_times=False).squeeze("time")
    use = ((d.lon > box[0]) & (d.lon < box[1]) & (d.lat > box[2]) & (d.lat < box[3])).values
    pick = lambda k: d[k].values[use]
    q = np.nan_to_num(pick("quality_level"), nan=0).astype("u1")
    return dict(lat=pick("lat"), lon=pick("lon"), sst=pick("sea_surface_temperature").astype("f8"), q=q,
                bias=pick("sses_bias").astype("f8"), wind=pick("wind_speed").astype("f8"))


def xyz(lon, lat):
    a, b = np.radians(lon), np.radians(lat)
    return 6371.0 * np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], -1)


def stats(d):
    d = d[np.isfinite(d)]
    m = np.median(d)
    return dict(n=d.size, median=m, mean=d.mean(), rsd=1.4826 * np.median(np.abs(d - m)), sd=d.std(),
                p1=np.percentile(d, 1), p99=np.percentile(d, 99))


def show(name, d):
    if np.isfinite(d).sum() < 100:
        return
    s = stats(d)
    print(f"{name:<34}{s['n']:>9,}  median {s['median']:+.2f}  mean {s['mean']:+.2f}  robust sd {s['rsd']:.2f}  "
          f"sd {s['sd']:.2f}  1-99% {s['p1']:+.2f} {s['p99']:+.2f}")


def main():
    p = cli.case_parser(__doc__)
    p.add_argument("--sst", default="sst_swath.nc", help="our swath file, in the case folder")
    a = p.parse_args()
    case = cli.load(a)
    tag = a.sst.removeprefix("sst").removesuffix("_swath.nc")          # "" or "_corrected"
    ds = xr.open_dataset(case.dir / a.sst).load()
    when = datetime.fromisoformat(ds.attrs["time"])
    files = fetch(case)
    parts = [read(f, case.box) for f in files]
    ac = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}

    # Every 375 m pixel goes to the nearest ACSPO pixel; averages use only our "good" pixels.
    q, sst = ds.quality_level.values, ds.sst.values
    known = np.isfinite(ds.lat.values) & np.isfinite(ds.bt_i5.values)
    dist, k = cKDTree(xyz(ac["lon"], ac["lat"])).query(xyz(ds.lon.values[known], ds.lat.values[known]), workers=-1)
    near = dist < MAX_KM
    k, n = k[near], ac["sst"].size
    pixels = np.bincount(k, minlength=n)
    good = q[known][near] == 3
    count = np.bincount(k[good], minlength=n)

    def average(v):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.bincount(k[good], v[known][near][good].astype("f8"), minlength=n) / count

    ours, zen, tau, unc = (average(v) for v in (sst, ds.satellite_zenith_angle.values, ds.transmittance.values,
                                                ds.sst_uncertainty.values))
    full = (count == pixels) & (count >= 2)        # every 375 m pixel inside is good
    clear = ac["q"] == 5
    m = full & clear & np.isfinite(ac["sst"])
    if not m.any():
        sys.exit("no pixels in common")

    column = xr.open_dataset(case.dir / "rttov_in.nc")
    grid = lambda v: _to_grid(column, v)
    i, j = HRRR.ij(ac["lon"][m], ac["lat"][m])
    i, j = (np.clip(np.rint(v).astype(int), 0, top - 1) for v, top in ((i, HRRR.nx), (j, HRRR.ny)))
    pwat, tskin = grid("pwat")[j, i], grid("tskin")[j, i]
    path = pwat / np.cos(np.radians(zen[m]))
    d = ours[m] - ac["sst"][m]

    print(f"\n{case.sensor.name} {when:%Y-%m-%d %H:%M} UTC: our SST minus ACSPO [K]")
    show("all matched pixels", d)
    show("  after skin adjustment", d - SKIN)
    show("  against ACSPO bias-corrected", ours[m] - (ac["sst"][m] - ac["bias"][m]))
    show("HRRR skin T minus ACSPO", tskin - ac["sst"][m])
    print(f"our median predicted uncertainty: {np.median(unc[m]):.2f} K")
    for title, v, edges in (("water vapour path [mm]", path, (0, 10, 15, 20, 30, 40, 60)),
                            ("zenith angle [deg]", zen[m], (0, 15, 30, 45, 60, 70)),
                            ("ACSPO SST [K]", ac["sst"][m], (270, 283, 288, 293, 297, 305)),
                            ("wind speed [m/s]", ac["wind"][m], (0, 3, 6, 10, 15, 25))):
        for lo, hi in zip(edges[:-1], edges[1:]):
            show(f"  {title} {lo}-{hi}", d[(v >= lo) & (v < hi)])
    seen = pixels > 0
    ours_clear, water = count >= pixels / 2, seen & (np.isfinite(ac["sst"]) | (count > 0))
    print(f"cloud screening on {water.sum():,} water pixels: both clear {np.mean(ours_clear[water] & clear[water]):.1%}, "
          f"only ours {np.mean(ours_clear[water] & ~clear[water]):.1%}, only ACSPO {np.mean(~ours_clear[water] & clear[water]):.1%}")

    xr.Dataset({k: ("match", np.asarray(v, "f4")) for k, v in dict(
        lat=ac["lat"][m], lon=ac["lon"][m], sst=ours[m], acspo=ac["sst"][m], acspo_bias=ac["bias"][m], zenith=zen[m],
        transmittance=tau[m], pwat=pwat, hrrr_tskin=tskin, wind=ac["wind"][m], uncertainty=unc[m]).items()},
        attrs={"title": "375 m SST averaged to ACSPO pixels", "sensor": case.sensor.name,
               "acspo_files": " ".join(f.name for f in files)}).to_netcdf(case.dir / f"acspo_match{tag}.nc")
    print(plot(case, when, ac, ours, m, d, path, tag))


def _to_grid(column, name):
    out = np.full((HRRR.ny, HRRR.nx), np.nan)
    w = column.is_water.values.astype(bool)
    out[column.hrrr_j.values.astype(int)[w], column.hrrr_i.values.astype(int)[w]] = column[name].values[w]
    return out


def plot(case, when, ac, ours, m, d, path, tag):
    x, y = HRRR_375M.ij(ac["lon"], ac["lat"])
    w = (int(np.nanmin(x)), int(np.nanmax(x)) + 1, int(np.nanmin(y)), int(np.nanmax(y)) + 1)
    k = nearest_pixels(HRRR_375M, ac["lon"], ac["lat"], w)[::4, ::4]
    take = lambda v: np.where(k >= 0, np.asarray(v, "f8")[k], np.nan)
    diff = np.where(m, ours - ac["sst"], np.nan)
    fig, axes = plt.subplots(2, 2, figsize=(13, 12), layout="constrained")
    lo, hi = np.percentile(ac["sst"][m], [1, 99])
    centre = np.median(d)
    cool_warm = LinearSegmentedColormap.from_list("bgr", ["#1c5cab", "#86b6ef", "#e6e6e6", "#f0a08c", "#b3261e"])
    for ax, v, title, kw in (
            (axes[0, 0], np.where(m, ours, np.nan), "Our SST, averaged to 750 m", dict(cmap="inferno", vmin=lo, vmax=hi)),
            (axes[0, 1], np.where(m, ac["sst"], np.nan), "ACSPO SST", dict(cmap="inferno", vmin=lo, vmax=hi)),
            (axes[1, 0], diff, "Our SST minus ACSPO", dict(cmap=cool_warm, vmin=-2, vmax=2))):
        im = ax.imshow(take(v), origin="lower", interpolation="nearest", **kw)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
        fig.colorbar(im, ax=ax, shrink=0.85, label="K", extend="both").outline.set_visible(False)
    ax = axes[1, 1]
    edges = np.linspace(*np.nanpercentile(path, [0.5, 99.5]), 25)
    mid, b = 0.5 * (edges[1:] + edges[:-1]), np.digitize(path, edges) - 1
    qs = np.array([np.percentile(d[b == n], [16, 50, 84]) if (b == n).sum() > 50 else [np.nan] * 3 for n in range(24)])
    ax.fill_between(mid, qs[:, 0], qs[:, 2], color="#86b6ef", alpha=0.5, lw=0, label="middle 68% of pixels")
    ax.plot(mid, qs[:, 1], color="#1c5cab", lw=2, label="median")
    ax.axhline(SKIN, color="#666666", lw=1, ls="--", label="expected for skin SST")
    ax.set_xlabel("HRRR water vapour along the view [mm]"), ax.set_ylabel("Our SST minus ACSPO [K]")
    ax.set_title("Difference against water vapour", loc="left", fontsize=10)
    ax.grid(color="#e6e6e6", lw=0.6), ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{case.sensor.name} VIIRS, {when:%Y-%m-%d %H:%M} UTC: {m.sum():,} pixels clear in both, "
                 f"median difference {centre:+.2f} K", x=0.01, ha="left", fontsize=11)
    out = case.dir / f"plot_acspo{tag}.png"
    fig.savefig(out, dpi=120)
    return out


if __name__ == "__main__":
    main()
