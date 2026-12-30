"""Most-recent-observation composites of gridded scenes.

For a target day, each cell takes the newest usable SST of the last few days:

1. Newest quality 3 ("good") observation.
2. If there is none in the whole period, the newest quality 2 ("use with care").

Cloud that the mask missed is cold, and the newest value would hide good older ones. So a value more than
`cold_limit_k` below the median of all the cell's good values is passed over, unless another good value,
taken within `support_hours` in a different pass, agrees with it to within the limit. Real cooling
is seen more than once; stray cloud seldom is. The test needs at least `min_values` good values.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

from .grid import HRRR_375M
from .masking import FLAGS

NONE = 65535


@dataclass(frozen=True)
class Options:
    days: int = 8                    # the target day and the days before it
    cold_limit_k: float = 2.0
    support_hours: float = 36.0
    min_values: int = 3
    use: str = "night"               # night | day | all; daytime adds surface warming and larger errors
    rows: int = 256                  # rows read at once, to bound memory; the scene files are chunked by 256


@dataclass(frozen=True)
class GridScene:
    path: Path
    sensor: str
    time: datetime                   # UTC, mid-scene
    night: bool


def _utc(text):
    t = datetime.fromisoformat(text)
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t


def period(day, days):
    """[start, end) of the composite whose last day is `day`, a datetime at 00 UTC."""
    end = day + timedelta(days=1)
    return end - timedelta(days=days), end


def scan(folder, day, opt):
    """Gridded scenes in the period, newest first."""
    t0, t1 = period(day, opt.days)
    out = []
    for p in Path(folder).glob("*.nc"):
        with netCDF4.Dataset(p) as f:
            s = GridScene(p, f.sensor, _utc(f.time), bool(f.night))
        if t0 <= s.time < t1 and (opt.use == "all" or s.night == (opt.use == "night")):
            out.append(s)
    return sorted(out, key=lambda s: s.time, reverse=True)


def _median(v, good, n):
    """Median over scenes of the good values in each column; much faster than nanmedian."""
    s = np.sort(np.where(good, v, np.inf).T, axis=1)
    k = np.arange(len(s))
    return (s[k, (n - 1) // 2] + s[k, n // 2]) / 2


def choose(sst, quality, hours, opt=Options()):
    """Pick one scene per cell. `sst` and `quality` are (scene, ...), newest first; `hours` is each scene's age.

    Returns (scene index or -1, number of good values, True where a newer good value was passed over as too cold).
    """
    good = (quality == 3) & np.isfinite(sst)
    count = good.sum(0)
    kept = good.copy()
    busy = count >= opt.min_values
    if busy.any():
        v, g, n = sst[:, busy], good[:, busy], count[busy]
        cold = g & (v < _median(v, g, n) - opt.cold_limit_k)
        some = cold.any(0)                       # few cells have one, so only those are looked at further
        if some.any():
            v, g, cold = v[:, some], g[:, some], cold[:, some]
            hours = np.asarray(hours, "f8")
            supported = np.zeros_like(cold)
            for a in np.flatnonzero(cold.any(1)):
                k, gap = np.flatnonzero(cold[a]), np.abs(hours - hours[a])
                # Adjacent granules of one pass share their clouds, so they are no support for each other.
                for b in np.flatnonzero((gap <= opt.support_hours) & (gap > 0.25)):
                    with np.errstate(invalid="ignore"):
                        supported[a, k] |= g[b, k] & (np.abs(v[b, k] - v[a, k]) <= opt.cold_limit_k)
            where = np.flatnonzero(busy.ravel())[some]
            kept.reshape(len(sst), -1)[:, where] &= ~(cold & ~supported)
    first = lambda m: np.where(m.any(0), m.argmax(0), -1)
    pick = first(kept)
    newest_good = first(good)
    skipped = (newest_good >= 0) & (pick != newest_good)
    # A cell with good values never falls back to quality 2: that would prefer a doubtful value.
    fallback = first((quality == 2) & np.isfinite(sst))
    return np.where((pick < 0) & (count == 0), fallback, pick), count, skipped


def build(scenes, day, opt=Options()):
    """Composite dataset for the target day from scenes listed newest first."""
    if not scenes:
        raise ValueError("no scenes in the period")
    files = [netCDF4.Dataset(s.path) for s in scenes]
    try:
        x, y = files[0]["x"][:], files[0]["y"][:]
        for f, s in zip(files, scenes):
            f.set_auto_mask(False)
            if len(f["x"]) != len(x) or len(f["y"]) != len(y) or f["x"][0] != x[0] or f["y"][0] != y[0]:
                raise ValueError(f"{s.path.name} is on a different grid")
        shape, end = (len(y), len(x)), period(day, opt.days)[1]
        hours = np.array([(end - s.time).total_seconds() / 3600 for s in scenes], "f4")
        out = {k: np.full(shape, np.nan, "f4") for k in ("sst", "sst_uncertainty", "satellite_zenith_angle", "age", "sst_spread")}
        out |= {"quality_level": np.zeros(shape, "u1"), "scene": np.full(shape, NONE, "u2"),
                "good_count": np.zeros(shape, "u1"), "newer_cold_value_skipped": np.zeros(shape, "u1"),
                "surface": np.zeros(shape, "u1")}
        for a in range(0, shape[0], opt.rows):
            r = slice(a, min(a + opt.rows, shape[0]))
            sst, q = (np.stack([f[k][r] for f in files]) for k in ("sst", "quality_level"))
            # Shorelines move a little between passes: a cell is water if any scene saw water there.
            for f in files:
                fl = f["flags"][r]
                got = (fl & FLAGS["no_data"]) == 0
                water = got & ((fl & FLAGS["land"]) == 0)
                out["surface"][r] = np.where(water, 1, np.where(got & (out["surface"][r] == 0), 2, out["surface"][r]))
            parts = [choose(sst[..., c:c + 512], q[..., c:c + 512], hours, opt) for c in range(0, shape[1], 512)]
            pick, count, skipped = (np.concatenate(p, axis=-1) for p in zip(*parts))
            have, k = pick >= 0, np.maximum(pick, 0)[None]
            take = lambda v: np.take_along_axis(v, k, 0)[0]
            out["sst"][r] = np.where(have, take(sst), np.nan)
            out["quality_level"][r] = np.where(have, take(q), 0)
            for name in ("sst_uncertainty", "satellite_zenith_angle"):
                # Read only the scenes that were chosen somewhere in this block.
                for n in np.unique(pick[have]):
                    m = pick == n
                    out[name][r][m] = files[n][name][r][m]
            out["age"][r] = np.where(have, hours[k[0]], np.nan)
            out["scene"][r] = np.where(have, pick, NONE)
            out["good_count"][r] = np.minimum(count, 255)
            out["newer_cold_value_skipped"][r] = skipped
            several = count >= 2
            v = np.where((q == 3) & several, sst, np.nan)[:, several]
            if v.size:
                out["sst_spread"][r][several] = np.nanstd(v, axis=0)
    finally:
        for f in files:
            f.close()
    about = {
        "sst": ("K", "sea surface skin temperature, newest usable observation of the period"),
        "sst_uncertainty": ("K", "total 1-sigma uncertainty of that observation; does not include change since then"),
        "quality_level": ("1", "3 good, 2 use with care (only where no good value exists), 0 none"),
        "age": ("hours", "time from the observation to the end of the target day"),
        "scene": ("1", "index into scene_name, scene_time and scene_sensor; 65535 none"),
        "good_count": ("1", "number of good observations in the period"),
        "sst_spread": ("K", "standard deviation of the good observations, where there are two or more"),
        "newer_cold_value_skipped": ("1", "1 where a newer value was passed over as probable cloud"),
        "surface": ("1", "1 water, 2 land, 0 never viewed in the period"),
        "satellite_zenith_angle": ("degree", "satellite zenith angle of the observation"),
    }
    ds = xr.Dataset({k: (("y", "x"), v, {"units": about[k][0], "long_name": about[k][1]}) for k, v in out.items()},
                    {"y": y, "x": x})
    lon, lat = HRRR_375M.lonlat(*np.meshgrid(x, y))
    ds["lat"] = (("y", "x"), lat.astype("f4"), {"units": "degrees_north"})
    ds["lon"] = (("y", "x"), lon.astype("f4"), {"units": "degrees_east"})
    ds["scene_name"] = ("n", [s.path.stem for s in scenes])
    ds["scene_time"] = ("n", [s.time.isoformat() for s in scenes])
    ds["scene_sensor"] = ("n", [s.sensor for s in scenes])
    ds["scene_night"] = ("n", np.array([s.night for s in scenes], "i1"))
    t0, t1 = period(day, opt.days)
    ds.attrs = {"title": "VIIRS 375 m SST composite, most recent observation", "target_day": f"{day:%Y-%m-%d}",
                "period_start": t0.isoformat(), "period_end": t1.isoformat(), "passes": opt.use, "options": str(opt), "scenes": len(scenes)}
    return ds
