"""A region processed scene by scene onto one fixed 375 m grid, ready for compositing.

    data/<region>/hrrr/                              shared by all scenes
    data/<region>/scenes/<sensor>_<date>_<time>/     one VIIRS granule: input files, RTTOV files, logs
    data/<region>/grids/<sensor>_<date>_<time>.nc    its corrected SST on the region's grid
    data/<region>/composite/                         composites
"""
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import yaml

from . import chain, io_hrrr, product, sources
from .case import Case, utc
from .sensors import get_sensor

# Reasons to have nothing to grid, as raised by the readers; anything else is a failure.
EMPTY = ("the granule does not cover the box", "no HRRR columns selected")
GRID_VARS = ("sst", "sst_uncertainty", "quality_level", "flags", "satellite_zenith_angle")


@dataclass
class SceneCase(Case):
    """A Case for one granule of a region."""
    name: str = ""

    @property
    def viirs_dir(self):
        return self.root / "scenes" / self.name

    @property
    def grid_path(self):
        return self.root / "grids" / f"{self.dir.name}.nc"

    @property
    def empty_path(self):
        return self.dir / "empty.txt"

    @property
    def done(self):
        return self.grid_path.exists() or self.empty_path.exists()


@dataclass
class Region:
    cfg: dict
    root: Path

    @classmethod
    def load(cls, path, data="data"):
        cfg = yaml.safe_load(Path(path).read_text())
        for s in cfg["sensors"]:
            get_sensor(s)
        return cls(cfg, Path(data) / cfg["name"])

    def scene(self, sensor, start):
        start = utc(start.isoformat())
        minute = timedelta(minutes=1)
        cfg = {"atmosphere": "hrrr", **self.cfg, "sensor": sensor, "source": "earthaccess",
               "window": [(start - minute).isoformat(), (start + minute).isoformat()], "granule": {sensor: start.isoformat()}}
        return SceneCase(cfg, self.root, f"{sensor}_{start:%Y%m%d_%H%M}")

    def find(self, t0, t1, sensors=None):
        """Scenes starting in [t0, t1), newest first."""
        out = []
        for s in sensors or self.cfg["sensors"]:
            hits = sources.find(s, "earthaccess", t0, t1, tuple(self.cfg["box"]), self.cfg.get("min_coverage", 0.03))
            out += [self.scene(s, o.start) for o in hits if t0 <= o.start < t1]
        return sorted(out, key=lambda c: c.cfg["window"][0], reverse=True)


def _empty(case, error):
    if not any(e in str(error) for e in EMPTY):
        raise error
    case.dir.mkdir(parents=True, exist_ok=True)
    case.empty_path.write_text(str(error))
    return f"{case.name}: nothing to retrieve ({error})"


def download(case):
    """Fetch everything the scene needs. Not for parallel use: scenes share HRRR files. Returns a note if empty."""
    case.fetch_viirs()
    try:
        when = case.scene().time
    except ValueError as e:
        return _empty(case, e)
    case.fetch_mband()
    for t in case.hrrr_times(when):
        if not case.hrrr_path(t).exists():
            io_hrrr.download(t, case.hrrr_path(t), case.hrrr_box())
    return ""


def process(case):
    """Downloaded files to the gridded SST. Finished steps are skipped. Returns a line of text."""
    if case.done:
        return f"{case.name}: already done"
    scene = case.scene()
    if not (case.dir / "rttov_out.nc").exists():
        try:
            chain.make_input(case, scene, skip_cloudy=True)
        except ValueError as e:
            return _empty(case, e)
        chain.run_rttov(case)
    sw, text = chain.retrieve(case, scene, correct=True)
    gr = product.to_grid(sw, chain.grid_window(case))
    gr = gr[[*GRID_VARS, "humidity_correction"]].assign_attrs(scene=case.name, granule_start=case.selection()["start"],
                                                             night=int(float(sw.attrs["solar_zenith"]) > 90))
    case.grid_path.parent.mkdir(parents=True, exist_ok=True)
    part = case.grid_path.with_suffix(".part")
    # Whole rows per chunk, so composites can read the stack in blocks of rows.
    gr.to_netcdf(part, encoding={v: {"zlib": True, "complevel": 1, "shuffle": True,
                                     "chunksizes": (min(256, gr.sizes["y"]), gr.sizes["x"])} for v in gr.data_vars})
    part.replace(case.grid_path)
    good = int((gr.quality_level.values == 3).sum())
    return f"{case.name}: {good:,} good cells of 375 m; {text}"
