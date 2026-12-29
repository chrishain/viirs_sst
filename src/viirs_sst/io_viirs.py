"""NOAA SDR granules on the public AWS buckets (NOAA-20 and NOAA-21): find, download, read."""
import io
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np

from .io_hrrr import session
from .sensors import SENSORS

BUCKETS = {k: v.aws for k, v in SENSORS.items() if v.aws}
PRODUCTS = ("VIIRS-I5-SDR", "VIIRS-IMG-GEO-TC", "VIIRS-JRR-CloudMask",
            "VIIRS-M15-SDR", "VIIRS-M16-SDR", "VIIRS-MOD-GEO-TC")
DETECTORS = 32            # I-band lines per scan
UINT16_FILL_MIN = 65528   # 65528-65535 are SDR fill codes (includes bow-tie deletion)

_SDR = re.compile(r"_d(\d{8})_t(\d{6})(\d)_e(\d{6})(\d)_b(\d+)_c(\d+)")
_JRR = re.compile(r"_s(\d{14})(\d)_e(\d{14})(\d)_c(\d+)")


@dataclass(frozen=True)
class Granule:
    sat: str
    start: datetime
    url: str
    size: int
    created: str

    @property
    def name(self):
        return self.url.rsplit("/", 1)[1]


def parse_name(name):
    """Return (start time, creation stamp) from an SDR or JRR file name."""
    m = _SDR.search(name)
    if m:
        t, tenth, created = m[1] + m[2], m[3], m[7]
    else:
        m = _JRR.search(name)
        if not m:
            raise ValueError(f"unrecognised VIIRS name: {name}")
        t, tenth, created = m[1], m[2], m[5]
    start = datetime.strptime(t, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return start + timedelta(milliseconds=100 * int(tenth)), created


def list_granules(sat, product, t0, t1, sess=None):
    """Granules starting in [t0, t1), newest version of each, sorted by time."""
    sess = sess or session()
    best = {}
    day = t0.date()
    while day <= t1.date():
        token = None
        while True:
            q = {"list-type": 2, "prefix": f"{product}/{day:%Y/%m/%d}/"}
            if token:
                q["continuation-token"] = token
            r = sess.get(BUCKETS[sat], params=q, timeout=60)
            r.raise_for_status()
            for key, size in zip(re.findall("<Key>([^<]+)", r.text), re.findall("<Size>([^<]+)", r.text)):
                start, created = parse_name(key)
                if t0 <= start < t1:
                    g = Granule(sat, start, BUCKETS[sat] + key, int(size), created)
                    if start not in best or created > best[start].created:
                        best[start] = g
            m = re.search("<NextContinuationToken>([^<]+)", r.text)
            if not m:
                break
            token = m[1]
        day += timedelta(days=1)
    return [best[k] for k in sorted(best)]


class RemoteFile(io.RawIOBase):
    """Read-only HTTP range file, so HDF5 metadata can be read without a download."""
    BLOCK = 1 << 16

    def __init__(self, url, size, sess):
        self.url, self.size, self.sess, self.pos, self.cache = url, size, sess, 0, {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: 0, 1: self.pos, 2: self.size}[whence] + off
        return self.pos

    def _block(self, k):
        if k not in self.cache:
            a = k * self.BLOCK
            r = self.sess.get(self.url, timeout=60, headers={
                "Range": f"bytes={a}-{min(a + self.BLOCK, self.size) - 1}"})
            r.raise_for_status()
            self.cache[k] = r.content
        return self.cache[k]

    def readinto(self, buf):
        # HDF5 treats a short read as valid data, so always fill the buffer.
        n, done = max(0, min(len(buf), self.size - self.pos)), 0
        while done < n:
            k, off = divmod(self.pos, self.BLOCK)
            d = self._block(k)[off:off + n - done]
            if not d:
                raise IOError(f"empty range read from {self.url}")
            buf[done:done + len(d)] = d
            done += len(d)
            self.pos += len(d)
        return n


def _gran_attrs(h):
    grp = next(iter(h["Data_Products"].values()))
    return next(o for n, o in grp.items() if n.endswith("_Gran_0")).attrs


def footprint(gran, sess=None):
    """(lon, lat) outline of an SDR granule, read remotely from its metadata."""
    with RemoteFile(gran.url, gran.size, sess or session()) as f, h5py.File(f, "r") as h:
        a = _gran_attrs(h)
        return np.ravel(a["G-Ring_Longitude"]), np.ravel(a["G-Ring_Latitude"])


def find_granules(sat, t0, t1, box, sess=None):
    """I5 granules whose lat/lon bounds overlap box = (lon0, lon1, lat0, lat1)."""
    sess = sess or session()
    grans = list_granules(sat, "VIIRS-I5-SDR", t0, t1, sess)

    def hit(g):
        lon, lat = footprint(g, sess)
        if np.ptp(lon) > 180:      # crosses the date line; never over the HRRR domain's box
            return False
        return (lon.min() < box[1] and lon.max() > box[0]
                and lat.min() < box[3] and lat.max() > box[2])

    with ThreadPoolExecutor(6) as ex:
        return [g for g, ok in zip(grans, ex.map(hit, grans)) if ok]


def download(gran, folder, sess=None):
    path = Path(folder) / gran.name
    if path.exists() and path.stat().st_size == gran.size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with (sess or session()).get(gran.url, stream=True, timeout=120) as r, open(tmp, "wb") as f:
        r.raise_for_status()
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    if tmp.stat().st_size != gran.size:
        raise IOError(f"incomplete download: {gran.name}")
    tmp.replace(path)
    return path


def _scaled(h, group, name):
    raw = h[f"All_Data/{group}/{name}"][:]
    scale, offset = h[f"All_Data/{group}/{name}Factors"][:2]
    out = raw.astype("f4") * scale + offset
    out[raw >= UINT16_FILL_MIN] = np.nan
    return out


def read_sdr(path, band="I5"):
    """Radiance [W m-2 sr-1 um-1], brightness temperature [K] and pixel quality flag."""
    with h5py.File(path, "r") as h:
        g = f"VIIRS-{band}-SDR_All"
        qf = "QF1_VIIRSIBANDSDR" if band[0] == "I" else "QF1_VIIRSMBANDSDR"
        return {"rad": _scaled(h, g, "Radiance"), "bt": _scaled(h, g, "BrightnessTemperature"),
                "qf": h[f"All_Data/{g}/{qf}"][:]}


def read_geo(path):
    """Terrain-corrected geolocation; fill values (< -900) become NaN."""
    names = {"lat": "Latitude", "lon": "Longitude", "satzen": "SatelliteZenithAngle",
             "solzen": "SolarZenithAngle"}
    with h5py.File(path, "r") as h:
        g = next(v for k, v in h["All_Data"].items() if k.endswith("_All"))
        out = {}
        for k, n in names.items():
            v = g[n][:]
            v[v < -900] = np.nan
            out[k] = v
        return out


def read_cloudmask(path):
    """750 m enterprise cloud mask: 0 clear, 1 probably clear, 2 probably cloudy, 3 cloudy."""
    import netCDF4
    with netCDF4.Dataset(path) as f:
        f.set_auto_mask(False)
        mask = f["CloudMask"][:]
        prob = f["CloudProbability"][:].astype("f4")
        prob[(prob < 0) | (prob > 1)] = np.nan
        return {"mask": mask, "prob": prob, "lat": f["Latitude"][:], "lon": f["Longitude"][:]}
