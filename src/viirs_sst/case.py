"""One case: configuration, chosen overpass, and file locations.

    data/<name>/hrrr/                    shared by every sensor
    data/<name>/gfs/                     only if `atmosphere: gfs` is used
    data/<name>/<sensor>_<source>/       selection.json, viirs/, rttov_in.nc, rttov_out.nc, sst files
    data/<name>/<sensor>_<source>_gfs/   the same results with GFS; the VIIRS files stay in the folder above
"""
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from . import sources
from .grid import HRRR
from .sensors import get_sensor

ATMOSPHERES = ("hrrr", "gfs")


def utc(text):
    t = datetime.fromisoformat(str(text))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


@dataclass
class Case:
    cfg: dict
    root: Path

    @classmethod
    def load(cls, path, sensor=None, source=None, data="data", atmosphere=None):
        """`sensor`, `source` and `atmosphere` override the configuration file."""
        cfg = yaml.safe_load(Path(path).read_text())
        cfg["sensor"] = get_sensor(sensor or cfg["sensor"]).key
        cfg["source"] = source or cfg.get("source", "earthaccess")
        if cfg["source"] not in sources.FIND:
            raise ValueError(f"unknown source {cfg['source']!r}; choose from {', '.join(sources.FIND)}")
        cfg["atmosphere"] = atmosphere or cfg.get("atmosphere", "hrrr")
        if cfg["atmosphere"] not in ATMOSPHERES:
            raise ValueError(f"unknown atmosphere {cfg['atmosphere']!r}; choose from {', '.join(ATMOSPHERES)}")
        return cls(cfg, Path(data) / cfg["name"])

    @property
    def sensor(self):
        return get_sensor(self.cfg["sensor"])

    @property
    def viirs_dir(self):
        """Observations, shared by every atmosphere."""
        return self.root / f"{self.cfg['sensor']}_{self.cfg['source']}"

    @property
    def dir(self):
        """Results for this atmosphere."""
        gfs = self.cfg.get("atmosphere", "hrrr") == "gfs"
        return self.viirs_dir.with_name(self.viirs_dir.name + "_gfs") if gfs else self.viirs_dir

    @property
    def box(self):
        return tuple(self.cfg["box"])

    def find(self):
        t0, t1 = map(utc, self.cfg["window"])
        return sources.find(self.cfg["sensor"], self.cfg["source"], t0, t1, self.box)

    def fetch_viirs(self):
        """Pick the best overpass in the window, or the one named by `granule`, and download it."""
        hits = self.find()
        pin = (self.cfg.get("granule") or {}).get(self.cfg["sensor"])
        if pin:
            hits = [o for o in hits if abs(o.start - utc(pin)) < timedelta(seconds=30)]
        if not hits:
            raise LookupError(f"no {self.sensor.name} overpass of the box in {self.cfg['window']}")
        o = hits[0]
        files = sources.download(o, self.viirs_dir / "viirs")
        (self.viirs_dir / "selection.json").write_text(json.dumps({
            "sensor": o.sensor, "source": o.source, "start": o.start.isoformat(),
            "coverage": round(o.coverage, 3), "files": {k: p.name for k, p in files.items()}}, indent=1))
        return o

    def selection(self):
        p = self.viirs_dir / "selection.json"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run scripts/get_case.py first")
        return json.loads(p.read_text())

    def scene(self):
        s = self.selection()
        files = {k: self.viirs_dir / "viirs" / n for k, n in s["files"].items()}
        return sources.read(s["sensor"], s["source"], files, self.box, utc(s["start"]))

    def fetch_mband(self):
        """Path of the M-band file (about 235 MB) of the chosen overpass, downloaded if needed."""
        from . import io_nasa
        if self.cfg["source"] != "earthaccess":
            raise ValueError("M15 and M16 are read only from source earthaccess")
        start = utc(self.selection()["start"])
        name = f"A{start:%Y%j.%H%M}."
        have = [p for p in (self.viirs_dir / "mband").glob("V??02MOD.*.nc") if name in p.name]
        if have:
            return max(have)
        hits = [g for g in io_nasa.search(self.sensor, "mod", start, start + timedelta(minutes=5), self.box)
                if io_nasa.start_time(io_nasa.filename(g)) == start]
        if not hits:
            raise LookupError(f"no {self.sensor.nasa['mod'][0]} granule at {start:%Y-%m-%d %H:%M}")
        return io_nasa.download(hits[:1], self.viirs_dir / "mband")[0]

    def mband(self, scene):
        """{M15, M16} brightness temperatures [K] on the 750 m pixels that the scene's I-band pixels nest in."""
        from . import io_nasa
        path, (rows, cols) = self.fetch_mband(), scene.window
        half = lambda s: slice(s.start // 2, s.stop // 2)
        return {c: io_nasa.read_bt(path, c, half(rows), half(cols)) for c in ("M15", "M16")}

    def hrrr_times(self, when):
        t0 = when.replace(minute=0, second=0, microsecond=0)
        return t0, t0 + timedelta(hours=1)

    def hrrr_path(self, t):
        return self.root / "hrrr" / f"hrrr_{t:%Y%m%d%H}.nc"

    def hrrr(self, when):
        """HRRR window interpolated to a time."""
        from .rt_interface import interp_time
        return interp_time(*(xr.open_dataset(self.hrrr_path(t)).load() for t in self.hrrr_times(when)), when)

    def gfs_path(self, t):
        return self.root / "gfs" / f"gfs_{t:%Y%m%d%H}.nc"

    def atmosphere(self, when):
        """HRRR columns at a time, with GFS temperature and humidity if the case asks for them."""
        h = self.hrrr(when)
        if self.cfg.get("atmosphere", "hrrr") == "hrrr":
            return h
        from . import io_gfs
        g = io_gfs.interp_time(*(xr.open_dataset(self.gfs_path(t)).load() for t in self.hrrr_times(when)), when)
        return io_gfs.replace_atmosphere(h, g)

    def hrrr_bounds(self):
        """(lon0, lon1, lat0, lat1) of the HRRR window, which reaches past the box because the grid is curved."""
        i0, i1, j0, j1 = self.hrrr_box()
        lon, lat = HRRR.lonlat(*np.meshgrid(np.arange(i0, i1), np.arange(j0, j1)))
        return lon.min(), lon.max(), lat.min(), lat.max()

    def hrrr_box(self, pad=5):
        """Half-open HRRR index window enclosing the lat/lon box."""
        lon0, lon1, lat0, lat1 = self.box
        x, y = np.meshgrid(np.linspace(lon0, lon1, 200), np.linspace(lat0, lat1, 200))
        i, j = HRRR.ij(x, y)
        return (max(0, int(i.min()) - pad), min(HRRR.nx, int(i.max()) + pad + 1),
                max(0, int(j.min()) - pad), min(HRRR.ny, int(j.max()) + pad + 1))
