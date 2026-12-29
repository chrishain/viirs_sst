"""HRRR access: byte-range download of selected GRIB fields, and decoding."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import eccodes
import numpy as np
import requests
import xarray as xr
from requests.adapters import HTTPAdapter, Retry

from .grid import HRRR

BUCKET = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
NLEV = 50

# output name -> (GRIB variable, level text) as written in the .idx file
SURFACE_FIELDS = {
    "psfc": ("PRES", "surface"),
    "zsfc": ("HGT", "surface"),
    "tskin": ("TMP", "surface"),
    "t2m": ("TMP", "2 m above ground"),
    "q2m": ("SPFH", "2 m above ground"),
    "u10": ("UGRD", "10 m above ground"),
    "v10": ("VGRD", "10 m above ground"),
    "land": ("LAND", "surface"),
    "icec": ("ICEC", "surface"),
    "pwat": ("PWAT", "entire atmosphere (considered as a single layer)"),
    "tcdc": ("TCDC", "entire atmosphere"),
}
LEVEL_FIELDS = {"p": "PRES", "t": "TMP", "q": "SPFH"}


def session():
    s = requests.Session()
    s.mount("https://", HTTPAdapter(pool_maxsize=16, max_retries=Retry(
        4, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])))
    return s


def grib_url(cycle: datetime, product="wrfnat", fhr=0):
    return f"{BUCKET}/hrrr.{cycle:%Y%m%d}/conus/hrrr.t{cycle:%H}z.{product}f{fhr:02d}.grib2"


def parse_idx(text):
    """Return {(var, level): (start, end)}; end is None for the last message."""
    rows = [ln.split(":") for ln in text.strip().splitlines()]
    out = {}
    for k, r in enumerate(rows):
        start = int(r[1])
        # Submessages share an offset, so the end is the next *different* offset.
        end = next((int(n[1]) for n in rows[k + 1:] if int(n[1]) > start), None)
        out.setdefault((r[3], r[4]), (start, None if end is None else end - 1))
    return out


def wanted_fields(nlev=NLEV):
    want = dict(SURFACE_FIELDS)
    for name, var in LEVEL_FIELDS.items():
        for k in range(1, nlev + 1):
            want[f"{name}{k}"] = (var, f"{k} hybrid level")
    return want


def fetch_messages(url, fields, sess=None, workers=8):
    """Download {name: (var, level)} and return {name: GRIB message bytes}."""
    sess = sess or session()
    r = sess.get(url + ".idx", timeout=60)
    r.raise_for_status()
    idx = parse_idx(r.text)
    missing = [k for k, v in fields.items() if v not in idx]
    if missing:
        raise KeyError(f"not in {url}.idx: {missing}")

    def get(name):
        a, b = idx[fields[name]]
        resp = sess.get(url, headers={"Range": f"bytes={a}-{'' if b is None else b}"}, timeout=120)
        resp.raise_for_status()
        msg = resp.content
        if resp.status_code != 206 or msg[:4] != b"GRIB" or msg[-4:] != b"7777":
            raise IOError(f"bad GRIB range for {name} from {url}")
        return name, msg

    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(get, fields))


def decode(msg):
    """Decode one message to (2-D float32 array with j northward, key dict)."""
    h = eccodes.codes_new_from_message(msg)
    try:
        g = lambda k: eccodes.codes_get(h, k)
        ny, nx = g("Ny"), g("Nx")
        if g("gridType") != "lambert" or g("iScansNegatively") or not g("jScansPositively"):
            raise ValueError("unexpected HRRR grid type or scan order")
        eccodes.codes_set(h, "missingValue", 9.999e20)
        v = eccodes.codes_get_values(h).reshape(ny, nx)
        if g("bitmapPresent"):
            v = np.where(v > 9e20, np.nan, v)
        meta = {
            "nx": nx, "ny": ny, "dx": g("DxInMetres"),
            "lat1": g("latitudeOfFirstGridPointInDegrees"),
            "lon1": g("longitudeOfFirstGridPointInDegrees"),
            "lat0": g("LaDInDegrees"), "lon0": g("LoVInDegrees"),
            "category": g("parameterCategory"), "number": g("parameterNumber"),
            "level": g("level"), "date": g("dataDate"), "time": g("dataTime"),
        }
        return v.astype("f4"), meta
    finally:
        eccodes.codes_release(h)


def download(cycle, path, box=None, nlev=NLEV, workers=8):
    """Download one HRRR analysis and save a compact NetCDF subset.

    box = (i0, i1, j0, j1), half-open HRRR indices. Level 1 is nearest the surface.
    """
    path = Path(path)
    msgs = fetch_messages(grib_url(cycle), wanted_fields(nlev), workers=workers)
    i0, i1, j0, j1 = box or (0, HRRR.nx, 0, HRRR.ny)
    data = {}
    for name, msg in msgs.items():
        v, m = decode(msg)
        if (m["nx"], m["ny"], m["dx"]) != (HRRR.nx, HRRR.ny, HRRR.dx):
            raise ValueError(f"unexpected HRRR grid: {m}")
        if (m["date"], m["time"]) != (int(f"{cycle:%Y%m%d}"), int(f"{cycle:%H%M}")):
            raise ValueError(f"{name}: wrong time {m['date']} {m['time']}")
        data[name] = v[j0:j1, i0:i1].copy()   # drop the full grid
    ds = xr.Dataset(coords={"j": np.arange(j0, j1), "i": np.arange(i0, i1),
                            "level": np.arange(1, nlev + 1)})
    for name in SURFACE_FIELDS:
        ds[name] = (("j", "i"), data[name])
    for name in LEVEL_FIELDS:
        ds[name] = (("level", "j", "i"), np.stack([data[f"{name}{k}"] for k in range(1, nlev + 1)]))
    ii, jj = np.meshgrid(ds.i, ds.j)
    lon, lat = HRRR.lonlat(ii, jj)
    ds["lon"], ds["lat"] = (("j", "i"), lon), (("j", "i"), lat)
    ds.attrs = {"source": grib_url(cycle), "cycle": f"{cycle:%Y-%m-%dT%H:%M:%S}"}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    ds.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 1} for v in ds.data_vars})
    tmp.replace(path)
    return path
