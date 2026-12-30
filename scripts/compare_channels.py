"""Retrieve SST separately from I5, M15 and M16 on 750 m pixels and compare each with ACSPO.

Shows whether a difference from ACSPO belongs to I5 alone or to the atmosphere. Run compare_acspo.py first.
Downloads the M-band files (about 260 MB, Earthdata login). NASA source only.
"""
import sys
from datetime import datetime, timedelta
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from viirs_sst import cli, collocate, io_nasa, rt_interface as rt
from viirs_sst.retrieval import invert

BANDS = ("I5", "M15", "M16")


def fetch(case, start):
    out = []
    for role in ("mod", "modgeo"):
        found = [g for g in io_nasa.search(case.sensor, role, start, start + timedelta(minutes=5), case.box)
                 if io_nasa.start_time(io_nasa.filename(g)) == start]
        if len(found) != 1:
            sys.exit(f"expected one {role} file for {start}, found {len(found)}")
        out += found
    return io_nasa.download(out, case.viirs_dir / "mband")


def xyz(lon, lat):
    a, b = np.radians(lon), np.radians(lat)
    return 6371.0 * np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], -1)


def mean2x2(x):
    return x.reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2).mean((1, 3))


def slope_lnq(bt, a, planck, h=0.02):
    """Change of retrieved SST per unit change of ln(humidity) [K]."""
    b = dict(a, tau=a["tau"] * np.exp(-a["dod_dlnq"] * h), l_up=a["l_up"] + a["dl_up_dlnq"] * h,
             l_dn=a["l_dn"] + a["dl_dn_dlnq"] * h)
    return (invert(bt, b, planck) - invert(bt, a, planck)) / h


def main():
    case = cli.load(cli.case_parser(__doc__).parse_args())
    if case.cfg["source"] != "earthaccess":
        sys.exit("needs --source earthaccess")
    match = xr.open_dataset(case.dir / "acspo_match.nc").load()
    out = xr.open_dataset(case.dir / "rttov_out.nc").load()
    import json
    sel = json.loads((case.viirs_dir / "selection.json").read_text())
    mod, modgeo = fetch(case, datetime.fromisoformat(sel["start"]))
    geo = io_nasa.read_geo(modgeo)
    img = case.viirs_dir / "viirs" / sel["files"]["img"]
    bt = {"I5": mean2x2(io_nasa.read_bt(img)), "M15": io_nasa.read_bt(mod, "M15"), "M16": io_nasa.read_bt(mod, "M16")}

    # ACSPO pixels are M-band pixels: find each one in the granule.
    ok = np.flatnonzero(np.isfinite(geo["lat"]) & np.isfinite(bt["I5"]) & np.isfinite(bt["M15"]) & np.isfinite(bt["M16"]))
    dist, k = cKDTree(xyz(geo["lon"].ravel()[ok], geo["lat"].ravel()[ok])).query(
        xyz(match.lon.values, match.lat.values), workers=-1)
    use = dist < 0.4                    # NOAA and NASA geolocation differ by 0.1 km, up to 0.3 km
    print(f"{use.sum():,} of {use.size:,} ACSPO matches found in the M-band file, median offset {np.median(dist[use]) * 1000:.0f} m")
    k = ok[k[use]]
    match = match.isel(match=use)
    lon, lat = match.lon.values, match.lat.values
    sst, slope = {}, {}
    for c in BANDS:
        a, _ = collocate.to_pixels(out, lon, lat, c)
        t = bt[c].ravel()[k].astype("f8")
        planck = rt.band_planck(out, c)
        sst[c], slope[c] = invert(t, a, planck), slope_lnq(t, a, planck)
    ref = match.acspo.values.astype("f8") - 0.17                     # ACSPO as a skin temperature
    dq = -(sst["M15"] - sst["M16"]) / (slope["M15"] - slope["M16"])   # ln(q) change that makes M15 and M16 agree
    split = sst["M15"] + slope["M15"] * dq
    i5fix = sst["I5"] + slope["I5"] * dq
    # Shift of the M15+M16 result if M16 brightness temperature were 0.1 K too low.
    a, _ = collocate.to_pixels(out, lon, lat, "M16")
    m16 = invert(bt["M16"].ravel()[k].astype("f8") + 0.1, a, rt.band_planck(out, "M16"))
    shift = slope["M15"] * (m16 - sst["M16"]) / (slope["M15"] - slope["M16"])
    pw, zen = match.pwat.values, match.zenith.values
    print(f"check: I5 here minus the main retrieval {np.nanmedian(sst['I5'] - match.sst.values):+.3f} K")

    cols = {"I5": sst["I5"] - ref, "M15": sst["M15"] - ref, "M16": sst["M16"] - ref, "M15+M16": split - ref,
            "I5 fixed": i5fix - ref, "I5-M15": sst["I5"] - sst["M15"], "M15-M16": sst["M15"] - sst["M16"], "M16+0.1K": shift}
    print("\nmedian differences [K]; the first five are minus ACSPO as skin temperature; "
          "M16+0.1K is the change in M15+M16 if M16 read 0.1 K higher")
    print(f"{'':22s}{'n':>8s}" + "".join(f"{c:>10s}" for c in cols) + f"{'humidity':>10s}")

    def row(name, m):
        m = m & np.isfinite(sum(cols.values()))
        if m.sum() > 500:
            print(f"{name:22s}{m.sum():8,}" + "".join(f"{np.median(v[m]):+10.2f}" for v in cols.values())
                  + f"{100 * np.median(np.expm1(np.clip(dq[m], -3, 3))):+9.0f}%")

    everything = np.ones(pw.size, bool)
    row("all", everything)
    for lo, hi in ((0, 8), (8, 10), (10, 12), (12, 15), (15, 18), (18, 22), (22, 40)):
        row(f"vapour {lo}-{hi} mm", (pw >= lo) & (pw < hi))
    for lo, hi in ((0, 20), (20, 40), (40, 50), (50, 60)):
        for v, w in ((0, 12), (12, 40)):
            row(f"zenith {lo}-{hi}, {'dry' if v == 0 else 'moist'}", (zen >= lo) & (zen < hi) & (pw >= v) & (pw < w))
    good = np.isfinite(sum(cols.values()))
    print("robust spread:        " + " " * 8 + "".join(
        f"{1.4826 * np.median(np.abs(v[good] - np.median(v[good]))):10.2f}" for v in cols.values()))
    res = {k: ("match", np.asarray(v, "f4")) for k, v in dict(
        lat=lat, lon=lon, acspo=match.acspo.values, pwat=pw, zenith=zen, dlnq=dq, split=split, i5_fixed=i5fix,
        **{f"sst_{c}": sst[c] for c in BANDS}, **{f"bt_{c}": bt[c].ravel()[k] for c in BANDS}).items()}
    xr.Dataset(res).to_netcdf(case.dir / "channel_match.nc")


if __name__ == "__main__":
    main()
