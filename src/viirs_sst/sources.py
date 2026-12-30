"""Find, download and read one overpass from either archive, in one common form.

earthaccess  NASA Level-1B: snpp, n20, n21; whole mission; Earthdata login to download.
aws          NOAA SDR: n20, n21; no login, available sooner; cloud mask only from September 2026.
"""
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
from matplotlib.path import Path as Polygon

from . import io_nasa, io_viirs
from .sensors import get_sensor

SCAN = 32     # I-band lines per scan


@dataclass
class Overpass:
    sensor: str
    source: str
    start: datetime
    coverage: float              # fraction of the box inside the granule outline
    centre_km: float             # box centre to granule centre; small means near nadir
    files: dict = field(repr=False)   # role -> search result


@dataclass
class Scene:
    """I-band pixels around the box. Missing values are NaN, or 255 for the class arrays."""
    sensor: str
    source: str
    time: datetime
    lat: np.ndarray
    lon: np.ndarray
    satzen: np.ndarray
    solzen: np.ndarray
    bt: np.ndarray
    cloud: np.ndarray            # 0 clear, 1 probably clear, 2 probably cloudy, 3 cloudy
    water_type: np.ndarray | None    # NASA land_water_mask classes; None from aws
    cloud_source: str
    window: tuple | None = None      # (rows, columns) of the I-band granule this was cut from


def _overlap(lon, lat, box):
    if np.ptp(lon) > 180:
        return 0.0, np.inf
    x, y = np.meshgrid(np.linspace(box[0], box[1], 40), np.linspace(box[2], box[3], 40))
    pts = np.column_stack([x.ravel(), y.ravel()])
    poly = np.column_stack([lon, lat])
    c = float(Polygon(np.vstack([poly, poly[:1]]), closed=True).contains_points(pts).mean())
    x0, y0 = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    dx = ((lon.min() + lon.max()) / 2 - x0) * np.cos(np.radians(y0))
    return c, float(111.2 * np.hypot(dx, (lat.min() + lat.max()) / 2 - y0))


def _find_earthaccess(sensor, t0, t1, box):
    out = []
    for g in io_nasa.search(sensor, "img", t0, t1, box):
        start = io_nasa.start_time(io_nasa.filename(g))
        if t0 - timedelta(minutes=6) < start < t1:
            c, d = _overlap(*io_nasa.outline(g), box)
            out.append(Overpass(sensor.key, "earthaccess", start, c, d, {"img": g}))
    return out


def _find_aws(sensor, t0, t1, box):
    if not sensor.aws:
        raise ValueError(f"{sensor.name} is not available from aws; use source earthaccess")
    sess = io_viirs.session()
    return [Overpass(sensor.key, "aws", g.start, *_overlap(*io_viirs.footprint(g, sess), box), {"img": g})
            for g in io_viirs.find_granules(sensor.key, t0, t1, box, sess)]


FIND = {"earthaccess": _find_earthaccess, "aws": _find_aws}


def find(sensor, source, t0, t1, box, min_coverage=0.0):
    """Overpasses in a time window, best first: most of the box, then nearest to nadir."""
    if source not in FIND:
        raise ValueError(f"unknown source {source!r}; choose from {', '.join(FIND)}")
    hits = [o for o in FIND[source](get_sensor(sensor), t0, t1, box) if o.coverage > min_coverage]
    return sorted(hits, key=lambda o: (-round(o.coverage, 1), o.centre_km))


AWS_ROLES = {"img": "VIIRS-I5-SDR", "geo": "VIIRS-IMG-GEO-TC", "cloud": "VIIRS-JRR-CloudMask"}


def download(over, folder):
    """Fetch the files for an overpass and return {role: path}."""
    sensor = get_sensor(over.sensor)
    roles = ("img", "geo", "cloud")
    if over.source == "earthaccess":
        found = {"img": over.files["img"]}
        for role in roles[1:]:
            t = over.start
            hits = [g for g in io_nasa.search(sensor, role, t + timedelta(minutes=1), t + timedelta(minutes=5))
                    if io_nasa.start_time(io_nasa.filename(g)) == t]
            if not hits:
                raise LookupError(f"no {sensor.nasa[role][0]} granule at {t:%Y-%m-%d %H:%M}")
            found[role] = hits[0]
        return dict(zip(roles, io_nasa.download([found[r] for r in roles], folder)))
    out, sess, pad = {}, io_viirs.session(), timedelta(seconds=2)
    for role in roles:
        g = [over.files["img"]] if role == "img" else io_viirs.list_granules(
            over.sensor, AWS_ROLES[role], over.start - pad, over.start + pad, sess)
        if not g:
            hint = " (NOAA's bucket holds cloud masks only from September 2026)" if role == "cloud" else ""
            raise LookupError(f"no {AWS_ROLES[role]} at {over.start:%Y-%m-%d %H:%M:%S}{hint}; try earthaccess")
        out[role] = io_viirs.download(g[0], folder, sess)
    return out


def _window(lat, lon, box):
    """Rows (whole scans) and columns (even) that enclose the box."""
    inside = (lon >= box[0]) & (lon <= box[1]) & (lat >= box[2]) & (lat <= box[3])
    r, c = np.flatnonzero(inside.any(1)), np.flatnonzero(inside.any(0))
    if not len(r):
        raise ValueError("the granule does not cover the box")
    return slice(r[0] // SCAN * SCAN, (r[-1] // SCAN + 1) * SCAN), slice(c[0] // 2 * 2, (c[-1] // 2 + 1) * 2)


def read(sensor, source, files, box, start=None):
    """Read downloaded files into a Scene limited to the box."""
    if source == "earthaccess":
        g = io_nasa.read_geo(files["geo"])
        w = _window(g["lat"], g["lon"], box)
        scans = g["scan_time"][w[0].start // SCAN: w[0].stop // SCAN]
        cloud, label = io_nasa.read_cloud(files["cloud"], *w)
        bt, water, time = io_nasa.read_bt(files["img"], "I05", *w), g["water_type"][w].copy(), scans[len(scans) // 2]
    else:
        g = io_viirs.read_geo(files["geo"])
        w = _window(g["lat"], g["lon"], box)
        s = io_viirs.read_sdr(files["img"])
        bt = np.where(s["qf"][w] & 3, np.nan, s["bt"][w]).astype("f4")
        m = np.repeat(np.repeat(io_viirs.read_cloudmask(files["cloud"])["mask"], 2, 0), 2, 1)[w].astype("i2")
        cloud, label = np.where((m >= 0) & (m <= 3), m, 255).astype("u1"), "NOAA JRR 750 m"
        water = None
        time = (start or io_viirs.parse_name(str(files["img"]))[0]) + timedelta(
            seconds=1.78 * (w[0].start + w[0].stop) / 2 / SCAN)
    return Scene(sensor, source, time, *(g[k][w].copy() for k in ("lat", "lon", "satzen", "solzen")),
                 bt, cloud, water, label, w)
