"""GFS 0.25 degree profiles as an alternative to HRRR's, put on the HRRR columns.

HRRR's grid, pressures and land mask are kept; temperature, humidity, wind and skin temperature come from GFS.
So two runs of the same scene differ only in the atmosphere.
"""
from datetime import datetime, timedelta
from pathlib import Path

import eccodes
import numpy as np
import xarray as xr

from .io_hrrr import fetch_messages

BUCKET = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
# Pressure levels [hPa], surface first. They reach above HRRR's top, near 20 hPa.
LEVELS = (1000, 975, 950, 925, 900, *range(850, 50, -50), 70, 50, 40, 30, 20, 15, 10)
# output name -> (GRIB variable, level text in the .idx file, (category, number))
SURFACE = {
    "psfc": ("PRES", "surface", (3, 0)),
    "tskin": ("TMP", "surface", (0, 0)),
    "t2m": ("TMP", "2 m above ground", (0, 0)),
    "q2m": ("SPFH", "2 m above ground", (1, 0)),
    "u10": ("UGRD", "10 m above ground", (2, 2)),
    "v10": ("VGRD", "10 m above ground", (2, 3)),
    "land": ("LAND", "surface", (0, 0)),
    "icec": ("ICEC", "surface", (2, 0)),
    "pwat": ("PWAT", "entire atmosphere (considered as a single layer)", (1, 3)),
}
PROFILE = {"t": ("TMP", (0, 0)), "q": ("SPFH", (1, 0))}


def cycle_for(valid: datetime):
    """Newest 6-hourly GFS cycle at or before a time, and the forecast hour."""
    c = valid.replace(hour=valid.hour // 6 * 6, minute=0, second=0, microsecond=0)
    return c, int((valid - c).total_seconds() // 3600)


def url(cycle, fhr):
    return f"{BUCKET}/gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/gfs.t{cycle:%H}z.pgrb2.0p25.f{fhr:03d}"


def decode(msg):
    """One message as (721, 1440) values, south to north and 0 to 359.75 east, with its identity."""
    h = eccodes.codes_new_from_message(msg)
    try:
        g = lambda k: eccodes.codes_get(h, k)
        if (g("gridType"), g("Ni"), g("Nj"), g("iScansNegatively"), g("jScansPositively"),
                g("latitudeOfFirstGridPointInDegrees"), g("longitudeOfFirstGridPointInDegrees")) != \
                ("regular_ll", 1440, 721, 0, 0, 90.0, 0.0):
            raise ValueError("unexpected GFS grid")
        eccodes.codes_set(h, "missingValue", 9.999e20)
        v = eccodes.codes_get_values(h).reshape(721, 1440)[::-1]
        if g("bitmapPresent"):
            v = np.where(v > 9e20, np.nan, v)
        return v, ((g("parameterCategory"), g("parameterNumber")), (g("validityDate"), g("validityTime")))
    finally:
        eccodes.codes_release(h)


def download(valid, path, box, workers=8):
    """Save the GFS fields valid at an hour, for box = (lon0, lon1, lat0, lat1) plus a margin."""
    cycle, fhr = cycle_for(valid)
    fields = {k: v[:2] for k, v in SURFACE.items()}
    ident = {k: v[2] for k, v in SURFACE.items()}
    for n, (var, number) in PROFILE.items():
        for p in LEVELS:
            fields[f"{n}{p}"], ident[f"{n}{p}"] = (var, f"{p} mb"), number
    msgs = fetch_messages(url(cycle, fhr), fields, workers=workers)
    lon = np.arange(np.floor(box[0]) - 1, np.ceil(box[1]) + 1.25, 0.25)
    lat = np.arange(np.floor(box[2]) - 1, np.ceil(box[3]) + 1.25, 0.25)
    pick = np.ix_(np.rint((lat + 90) * 4).astype(int), np.rint((lon % 360) * 4).astype(int) % 1440)
    want = (int(f"{valid:%Y%m%d}"), int(f"{valid:%H%M}"))
    data = {}
    for name, msg in msgs.items():
        v, (number, when) = decode(msg)
        if (name != "land" and number != ident[name]) or when != want:
            raise ValueError(f"{name}: got parameter {number} valid {when}, wanted {ident[name]} at {want}")
        data[name] = v[pick]
    ds = xr.Dataset({k: (("lat", "lon"), data[k]) for k in SURFACE}, {"level": list(LEVELS), "lat": lat, "lon": lon})
    for n in PROFILE:
        ds[n] = (("level", "lat", "lon"), np.stack([data[f"{n}{p}"] for p in LEVELS]))
    ds.attrs = {"source": url(cycle, fhr), "cycle": f"{valid:%Y-%m-%dT%H:%M:%S}"}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    ds.to_netcdf(tmp)
    tmp.replace(path)
    return path


def interp_time(ds0, ds1, when):
    t0, t1 = (np.datetime64(d.attrs["cycle"]) for d in (ds0, ds1))
    w = float((np.datetime64(when.replace(tzinfo=None)) - t0) / (t1 - t0))
    if not 0 <= w <= 1:
        raise ValueError(f"{when} is outside {t0}..{t1}")
    out = ds0 * (1 - w) + ds1 * w
    out["land"] = ds0["land"]
    out.attrs = {"gfs_files": f"{ds0.attrs['source']} {ds1.attrs['source']}", "gfs_weight_second": w}
    return out


def corners(gfs, lon, lat):
    """Indices (4, n) and weights (4, n) of the surrounding GFS points."""
    x = (np.asarray(lon, "f8") - float(gfs.lon[0])) * 4
    y = (np.asarray(lat, "f8") - float(gfs.lat[0])) * 4
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    if i.min() < 0 or j.min() < 0 or i.max() + 1 >= gfs.sizes["lon"] or j.max() + 1 >= gfs.sizes["lat"]:
        raise ValueError("points outside the GFS window")
    a, b = x - i, y - j
    return (np.stack([j, j, j + 1, j + 1]), np.stack([i, i + 1, i, i + 1]),
            np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]))


def to_pressures(p, psfc, t, q, t2m, q2m):
    """GFS level values (level, n) at pressures p (m, n) [Pa]: linear in ln p, humidity as ln q.

    Levels at or below the GFS surface are invented by GFS, so the 2 m values at surface pressure replace them.
    """
    lev = np.array(LEVELS, "f8")[:, None] * 100
    under = lev >= psfc
    # The surface first, then every level; buried levels collapse onto the surface.
    x = np.log(np.concatenate([psfc[None], np.where(under, psfc, lev)]))
    vals = [np.concatenate([s[None], np.where(under, s, v)]) for s, v in
            ((t2m, t), (np.log(np.maximum(q2m, 1e-8)), np.log(np.maximum(q, 1e-8))))]
    lp = np.log(p)
    k = np.clip((x[None] >= lp[:, None]).sum(1) - 1, 0, len(x) - 2)      # last node at or below the target
    x0, x1 = np.take_along_axis(x, k, 0), np.take_along_axis(x, k + 1, 0)
    w = np.clip((x0 - lp) / np.maximum(x0 - x1, 1e-12), 0, 1)
    out = [(1 - w) * np.take_along_axis(v, k, 0) + w * np.take_along_axis(v, k + 1, 0) for v in vals]
    return out[0], np.exp(out[1])


def replace_atmosphere(hrrr, gfs):
    """The HRRR dataset with GFS temperature, humidity, wind and precipitable water."""
    shape = hrrr.land.shape
    j, i, w = corners(gfs, hrrr.lon.values.ravel(), hrrr.lat.values.ravel())
    # Near-surface values change sharply at the coast: use GFS points of the same kind where there are any.
    same = (gfs.land.values[j, i] > 0.5) == (hrrr.land.values.ravel() > 0.5)
    ws = w * same
    total = ws.sum(0)
    ws = np.where(total > 1e-6, ws / np.maximum(total, 1e-6), w)
    s = {k: (gfs[k].values[j, i] * ws).sum(0) for k in ("psfc", "tskin", "t2m", "q2m", "u10", "v10")}
    s |= {k: (np.nan_to_num(gfs[k].values)[j, i] * w).sum(0) for k in ("pwat", "icec")}
    prof = [(gfs[n].values[:, j, i] * w).sum(1) for n in ("t", "q")]
    p = hrrr.p.values.reshape(hrrr.sizes["level"], -1).astype("f8")
    t, q = np.empty_like(p), np.empty_like(p)
    for a in range(0, p.shape[1], 20000):                # in blocks, to bound memory
        b = slice(a, a + 20000)
        t[:, b], q[:, b] = to_pressures(p[:, b], s["psfc"][b], prof[0][:, b], prof[1][:, b], s["t2m"][b], s["q2m"][b])
    out = hrrr.copy()
    out["t"] = (hrrr.t.dims, t.reshape(hrrr.t.shape).astype("f4"))
    out["q"] = (hrrr.q.dims, q.reshape(hrrr.q.shape).astype("f4"))
    for k in ("tskin", "t2m", "q2m", "u10", "v10", "pwat", "icec"):
        out[k] = (("j", "i"), s[k].reshape(shape).astype("f4"))
    out.attrs = {**hrrr.attrs, **gfs.attrs, "atmosphere": "gfs"}
    return out
