"""One case: configuration, chosen overpass, and file locations.

    data/<name>/hrrr/                    shared by every sensor
    data/<name>/<sensor>_<source>/       selection.json, viirs/, rttov_in.nc, rttov_out.nc, sst files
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


def utc(text):
    t = datetime.fromisoformat(str(text))
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


@dataclass
class Case:
    cfg: dict
    root: Path

    @classmethod
    def load(cls, path, sensor=None, source=None, data="data"):
        """`sensor` and `source` override the configuration file."""
        cfg = yaml.safe_load(Path(path).read_text())
        cfg["sensor"] = get_sensor(sensor or cfg["sensor"]).key
        cfg["source"] = source or cfg.get("source", "earthaccess")
        if cfg["source"] not in sources.FIND:
            raise ValueError(f"unknown source {cfg['source']!r}; choose from {', '.join(sources.FIND)}")
        return cls(cfg, Path(data) / cfg["name"])

    @property
    def sensor(self):
        return get_sensor(self.cfg["sensor"])

    @property
    def dir(self):
        return self.root / f"{self.cfg['sensor']}_{self.cfg['source']}"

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
        files = sources.download(o, self.dir / "viirs")
        (self.dir / "selection.json").write_text(json.dumps({
            "sensor": o.sensor, "source": o.source, "start": o.start.isoformat(),
            "coverage": round(o.coverage, 3), "files": {k: p.name for k, p in files.items()}}, indent=1))
        return o

    def selection(self):
        p = self.dir / "selection.json"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; run scripts/get_case.py first")
        return json.loads(p.read_text())

    def scene(self):
        s = self.selection()
        files = {k: self.dir / "viirs" / n for k, n in s["files"].items()}
        return sources.read(s["sensor"], s["source"], files, self.box, utc(s["start"]))

    def hrrr_times(self, when):
        t0 = when.replace(minute=0, second=0, microsecond=0)
        return t0, t0 + timedelta(hours=1)

    def hrrr_path(self, t):
        return self.root / "hrrr" / f"hrrr_{t:%Y%m%d%H}.nc"

    def hrrr(self, when):
        """HRRR window interpolated to a time."""
        from .rt_interface import interp_time
        return interp_time(*(xr.open_dataset(self.hrrr_path(t)).load() for t in self.hrrr_times(when)), when)

    def hrrr_box(self, pad=5):
        """Half-open HRRR index window enclosing the lat/lon box."""
        lon0, lon1, lat0, lat1 = self.box
        x, y = np.meshgrid(np.linspace(lon0, lon1, 200), np.linspace(lat0, lat1, 200))
        i, j = HRRR.ij(x, y)
        return (max(0, int(i.min()) - pad), min(HRRR.nx, int(i.max()) + pad + 1),
                max(0, int(j.min()) - pad), min(HRRR.ny, int(j.max()) + pad + 1))
