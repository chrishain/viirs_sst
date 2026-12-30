"""NASA Level-1B granules (all three VIIRS sensors, whole archive) through earthaccess.

Searching needs no account. Downloading uses the Earthdata login earthaccess finds:
EARTHDATA_TOKEN, EARTHDATA_USERNAME / EARTHDATA_PASSWORD, or a .netrc file.
"""
from datetime import datetime, timedelta, timezone

import netCDF4
import numpy as np

RESERVED_MIN = 65528       # scaled integers above 65527 are fill or error codes
# Saturation, Bowtie_Deleted, Missing_EV, Cal_Fail, Dead_Detector
BAD_FLAGS = 4 | 256 | 512 | 1024 | 2048


def search(sensor, role, t0, t1, box=None):
    import earthaccess
    short, version = sensor.nasa[role]
    fmt = "%Y-%m-%dT%H:%M:%S"
    q = dict(short_name=short, version=version, temporal=(t0.strftime(fmt), t1.strftime(fmt)), count=200)
    if box:
        q["bounding_box"] = (box[0], box[2], box[1], box[3])
    newest = {}      # reprocessed granules are listed more than once; the name ends in a production stamp
    for g in earthaccess.search_data(**q):
        key = start_time(filename(g))
        if key not in newest or filename(g) > filename(newest[key]):
            newest[key] = g
    return [newest[k] for k in sorted(newest)]


def filename(result):
    return result.data_links()[0].rsplit("/", 1)[1]


def start_time(name):
    """Start time from a LAADS name such as VJ102IMG.A2026356.1824.021.2026357005619.nc."""
    parts = name.split(".")
    return datetime.strptime(parts[1] + parts[2], "A%Y%j%H%M").replace(tzinfo=timezone.utc)


def outline(result):
    """(lon, lat) polygon from the granule's search metadata."""
    geom = result["umm"]["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]
    pts = geom["GPolygons"][0]["Boundary"]["Points"]
    return np.array([p["Longitude"] for p in pts]), np.array([p["Latitude"] for p in pts])


def login():
    import earthaccess
    auth = earthaccess.login(strategy="all") if _interactive() else _quiet_login(earthaccess)
    if auth is None or not auth.authenticated:
        raise RuntimeError(
            "No Earthdata login found. Create a free account at https://urs.earthdata.nasa.gov, then run "
            "earthaccess.login(persist=True) once in Python, or set EARTHDATA_TOKEN.")
    return earthaccess


def _interactive():
    import sys
    return sys.stdin is not None and sys.stdin.isatty()


def _quiet_login(earthaccess):
    """Try stored credentials only, so batch jobs fail clearly instead of waiting for input."""
    for strategy in ("environment", "netrc"):
        try:
            auth = earthaccess.login(strategy=strategy)
            if auth.authenticated:
                return auth
        except Exception:      # earthaccess raises different types per strategy
            continue
    return None


def download(results, folder):
    from pathlib import Path
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    todo = [r for r in results if not (folder / filename(r)).exists()]
    if todo:
        # Fetch into a scratch folder so an interrupted file is never taken for a complete one.
        part = folder / ".part"
        for p in login().download(todo, str(part), threads=min(4, len(todo))):
            p = Path(p)
            with netCDF4.Dataset(p):       # raises if truncated or an HTML error page
                pass
            p.replace(folder / p.name)
        if part.exists() and not any(part.iterdir()):
            part.rmdir()
    paths = [folder / filename(r) for r in results]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise IOError(f"download failed: {missing}")
    return paths


def _raw(f, name, rows, cols):
    v = f[name]
    v.set_auto_maskandscale(False)
    return v[rows, cols]


def _angle(f, name, rows, cols):
    raw = _raw(f, name, rows, cols)
    return np.where(raw == -32768, np.nan, raw * 0.01).astype("f4")


def read_geo(path, rows=slice(None), cols=slice(None)):
    with netCDF4.Dataset(path) as f:
        g = "geolocation_data/"
        out = {k: _raw(f, g + n, rows, cols).astype("f4") for k, n in (("lat", "latitude"), ("lon", "longitude"))}
        for v in out.values():
            v[v < -900] = np.nan
        out["satzen"] = _angle(f, g + "sensor_zenith", rows, cols)
        out["solzen"] = _angle(f, g + "solar_zenith", rows, cols)
        out["water_type"] = _raw(f, g + "land_water_mask", rows, cols)
        t = f["scan_line_attributes/scan_start_time"][:]
        base = datetime.strptime(f.time_coverage_start[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        # Scan times are TAI-93; using differences from the first scan avoids leap seconds.
        out["scan_time"] = [base + timedelta(seconds=float(s)) for s in np.ma.filled(t - t[0], np.nan)
                            if np.isfinite(s)]
        return out


def read_bt(path, band="I05", rows=slice(None), cols=slice(None)):
    """Brightness temperature [K] from the scaled integers and the file's lookup table."""
    with netCDF4.Dataset(path) as f:
        g = "observation_data/"
        raw = _raw(f, g + band, rows, cols)
        qf = _raw(f, g + band + "_quality_flags", rows, cols)
        lut = f[g + band + "_brightness_temperature_lut"]
        lut.set_auto_mask(False)
        bt = lut[:][raw].astype("f4")
        bt[(raw >= RESERVED_MIN) | (bt < 0) | ((qf & BAD_FLAGS) != 0)] = np.nan
        return bt


def read_cloud(path, rows=slice(None), cols=slice(None)):
    """Cloud class on the I-band grid: 0 clear, 1 probably clear, 2 probably cloudy, 3 cloudy, 255 none.

    NASA's own numbering runs the other way (3 = clear). The 375 m mask is used where it has values; it has
    none at night, and NOAA-21 files have none at all, so the 750 m mask fills in.
    """
    def classes(v):
        return np.where((v >= 0) & (v <= 3), 3 - v.astype("i2"), 255).astype("u1")

    with netCDF4.Dataset(path) as f:
        fine = None
        if "geophysical_data_hires" in f.groups:
            fine = classes(_raw(f, "geophysical_data_hires/Integer_Cloud_Mask", rows, cols))
            if (fine != 255).any():
                fix_scan_edge(fine, rows.start or 0)
        v = f["geophysical_data/Integer_Cloud_Mask"]
        v.set_auto_maskandscale(False)
        coarse = classes(np.repeat(np.repeat(v[:], 2, 0), 2, 1)[rows, cols])
    if fine is None or not (fine != 255).any():
        return coarse, "NASA CLDMSK 750 m"
    gaps = fine == 255
    cloud = np.where(gaps, coarse, fine)
    used = np.mean(gaps & (coarse != 255))
    return cloud, "NASA CLDMSK 375 m" + (" and 750 m" if used > 0.01 else "")


ARTEFACT_DETECTOR = 28


def fix_scan_edge(cloud, first_row=0):
    """Remove false cloud on one detector row per scan of the 375 m mask, in place.

    Beside the bow-tie-deleted rows, detector 28 (0-based) is often flagged cloudy over clear
    water with normal temperatures. Seen for NOAA-20 (2026-12-22), where isolated flags there were 8
    times as common as on other rows; not evident for Suomi NPP (2026-03-14). A cloud flag on that row is kept only if the row before or after it supports it.
    """
    r = np.arange(cloud.shape[0])
    r = r[((r + first_row) % 32 == ARTEFACT_DETECTOR) & (r > 0) & (r < len(r) - 1)]
    a, b, c = (cloud[k].astype("i2") for k in (r - 1, r, r + 1))
    a, c = (np.where(x == 255, 0, x) for x in (a, c))
    cloud[r] = np.where(b == 255, 255, np.minimum(b, np.maximum(a, c)))
