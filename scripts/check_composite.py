"""Check a composite and the scenes in it, with buoys and against each other.

    python scripts/check_composite.py config/region_gulf.yml --date 2026-07-01
Prints: scenes against buoys; the composite against each buoy's mean on the target day; how far an older
value is from a new one, by age; and differences between satellites that passed close together.
Needs data/iquam/iquam_YYYYMM.nc for drifters (see compare_buoys.py). Buoy data are saved in data/<region>/buoys.
"""
import argparse
import csv
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import netCDF4
import numpy as np
import requests
import xarray as xr
from viirs_sst import composite, region
from viirs_sst.case import utc
from viirs_sst.grid import HRRR_375M

sys.path.insert(0, str(Path(__file__).parent))
from compare_buoys import DRIFTER, NDBC, _ndbc_text                        # noqa: E402

SKIN = -0.17            # skin minus buoy depth [K]
HALF = 3                # cells each side of a buoy: a box of 7 x 7 cells, 2.6 km


def stats(d):
    d = np.asarray(d, "f8")
    d = d[np.isfinite(d)]
    if d.size < 3:
        return f"n={d.size}"
    m = np.median(d)
    return f"median {m:+.2f}  sd {d.std():.2f}  robust sd {1.4826 * np.median(np.abs(d - m)):.2f}  n={d.size:,}"


def months(t0, t1):
    out = [t0.replace(day=1)]
    while (n := (out[-1] + timedelta(days=32)).replace(day=1)) < t1:
        out.append(n)
    return out


def buoy_reports(folder, box, t0, t1):
    """Rows of (id, kind, lat, lon, seconds, K) in the box and period: NDBC moorings and iQuam drifters."""
    saved = folder / f"reports_{t0:%Y%m%d}_{t1:%Y%m%d}.csv"
    if not saved.exists():
        rows = _moorings(box, t0, t1) + [r for m in months(t0, t1) for r in _drifters(folder, box, m, t0, t1)]
        folder.mkdir(parents=True, exist_ok=True)
        with open(saved, "w", newline="") as f:
            csv.writer(f).writerows(rows)
    with open(saved) as f:
        return [(r[0], r[1], *map(float, r[2:])) for r in csv.reader(f)]


def _moorings(box, t0, t1):
    root = ET.fromstring(requests.get(NDBC + "activestations.xml", timeout=30).content)
    stations = [s.attrib for s in root if s.attrib.get("type") == "buoy" and s.attrib.get("met") == "y"
                and box[0] < float(s.attrib["lon"]) < box[1] and box[2] < float(s.attrib["lat"]) < box[3]]

    def one(job):
        s, month = job
        lines = _ndbc_text(s["id"], month.replace(tzinfo=None))
        if not lines:
            return []
        col, rows = lines[0].lstrip("#").split().index("WTMP"), []
        for w in map(str.split, lines[2:]):
            t = datetime(*map(int, w[:5]), tzinfo=timezone.utc)
            if t0 <= t < t1 and w[col] not in ("MM", "999.0"):
                rows.append((s["id"], "mooring", float(s["lat"]), float(s["lon"]), t.timestamp(), float(w[col]) + 273.15))
        return rows

    with ThreadPoolExecutor(4) as pool:
        return [r for rows in pool.map(one, [(s, m) for s in stations for m in months(t0, t1)]) for r in rows]


def _drifters(folder, box, month, t0, t1):
    path = folder.parents[1] / "iquam" / f"iquam_{month:%Y%m}.nc"
    if not path.exists():
        print(f"no {path}: drifters of that month are left out")
        return []
    with netCDF4.Dataset(path) as f:
        get = lambda k, at=slice(None): np.ma.filled(f[k][:][at].astype("f8"), np.nan)
        day = get("day")
        first = (t0 - month).days + 1
        k = np.flatnonzero((day >= first) & (day < first + (t1 - t0).days))
        lat, lon = get("lat", k), get("lon", k)
        inside = (lon > box[0]) & (lon < box[1]) & (lat > box[2]) & (lat < box[3])
        k, lat, lon = k[inside], lat[inside], lon[inside]
        if not len(k):
            return []
        sec = month.timestamp() + ((get("day", k) - 1) * 24 + get("hour", k)) * 3600 + get("minute", k) * 60
        kind, q, sst, ids = get("platform_type", k), get("quality_level", k), get("sst", k), f["platform_id"][:][k]
    ids = netCDF4.chartostring(ids) if ids.ndim == 2 else ids
    ok = (q == 5) & np.isin(kind, DRIFTER) & np.isfinite(sst) & (sec >= t0.timestamp()) & (sec < t1.timestamp())
    return [(str(ids[n]).strip(), "drifter", lat[n], lon[n], sec[n], sst[n] if sst[n] > 100 else sst[n] + 273.15)
            for n in np.flatnonzero(ok)]


def cells(rows, ds):
    i, j = HRRR_375M.ij(np.array([r[3] for r in rows]), np.array([r[2] for r in rows]))
    return np.rint(i).astype(int) - int(ds.x[0]), np.rint(j).astype(int) - int(ds.y[0])


def around(sst, q, i, j, most=0.5):
    """Median good SST in the box of cells around a buoy; NaN if few cells are good or they disagree by over `most` K."""
    w = (slice(max(j - HALF, 0), j + HALF + 1), slice(max(i - HALF, 0), i + HALF + 1))
    v = sst[w][q[w] == 3]
    return float(np.median(v)) if v.size >= 12 and v.std() < most else np.nan


def part2(ds, by_id, day, opt):
    print(f"\n2. {ds.attrs['passes']} composite minus each buoy's mean on {day:%Y-%m-%d}, as skin temperature [K]")
    today = {k: [b for b in v if b[4] >= day.timestamp()] for k, v in by_id.items()}
    today = {k: v for k, v in today.items() if len(v) >= 6}
    sst, q, age = ds.sst.values, ds.quality_level.values, ds.age.values
    rows = []
    for k, v in today.items():
        x, y = (int(c[0]) for c in cells([v[len(v) // 2]], ds))
        if 0 <= x < sst.shape[1] and 0 <= y < sst.shape[0]:
            rows.append((around(sst, q, x, y, np.inf) - np.mean([b[5] for b in v]) - SKIN, age[y, x]))
    d = np.array(rows).reshape(-1, 2)
    print(f"   {'all':18s}{stats(d[:, 0])}; {np.isfinite(d[:, 0]).sum()} of {len(d)} buoys have a good value")
    for lo, hi in ((0, 24), (24, 72), (72, 24 * opt.days)):
        print(f"   age {lo:3d}-{hi:3d} h     {stats(d[(d[:, 1] >= lo) & (d[:, 1] < hi), 0])}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--date", required=True)
    p.add_argument("--use", choices=("night", "day", "all"), help="composite to check (default: the config, normally night)")
    a = p.parse_args()
    r, day = region.Region.load(a.config), utc(a.date)
    opt = composite.Options(**(r.cfg.get("composite") or {}))
    use = a.use or opt.use
    opt = replace(opt, use="all")                 # the scene checks always cover day and night
    t0, t1 = composite.period(day, opt.days)
    scenes = composite.scan(r.root / "grids", day, opt)
    ds = xr.open_dataset(r.root / "composite" / f"{r.cfg['name']}_{day:%Y%m%d}_{opt.days}d_{use}.nc")
    reports = buoy_reports(r.root / "buoys", r.cfg["box"], t0, t1)
    by_id = defaultdict(list)
    for b in reports:
        by_id[b[0]].append(b)
    print(f"{len(scenes)} scenes; {len(by_id)} buoys with {len(reports):,} reports")

    # 1. Every scene against the report nearest its time. The stack is also sampled every 4th cell for parts 3 and 4.
    match, stack = [], []
    for s in scenes:
        with netCDF4.Dataset(s.path) as f:
            f.set_auto_mask(False)
            sst, q = f["sst"][:], f["quality_level"][:]
        stack.append(np.where(q == 3, sst, np.nan)[::4, ::4].copy())
        near = [min(v, key=lambda b: abs(b[4] - s.time.timestamp())) for v in by_id.values()]
        near = [b for b in near if abs(b[4] - s.time.timestamp()) <= 3600]
        if near:
            i, j = cells(near, ds)
            match += [(s.sensor, s.night, around(sst, q, x, y) - b[5] - SKIN) for b, x, y in zip(near, i, j)
                      if 0 <= x < sst.shape[1] and 0 <= y < sst.shape[0]]
    print("\n1. scenes minus buoys, as skin temperature [K]")
    d = np.array([m[2] for m in match])
    print(f"   {'all':18s}{stats(d)}")
    for n in sorted({m[0] for m in match}):
        for night in (True, False):
            print(f"   {n + (' night' if night else ' day'):18s}{stats(d[[m[0] == n and m[1] == night for m in match]])}")

    part2(ds, by_id, day, opt)

    print("\n3. a new observation minus the newest earlier one in the same cell, by the time between them [K]")
    hours = np.array([s.time.timestamp() / 3600 for s in scenes])
    night = np.array([s.night for s in scenes])
    edges, found = (0.5, 6, 18, 30, 54, 78, 126, 192), defaultdict(list)
    for a_, new in enumerate(stack):
        left = np.isfinite(new)
        for b in range(a_ + 1, len(stack)):
            gap = hours[a_] - hours[b]
            if gap < edges[0]:
                continue
            m = left & np.isfinite(stack[b])
            if m.any():
                n = np.searchsorted(edges, gap, "right") - 1
                found[n, night[a_] == night[b]].append((new[m] - stack[b][m]).astype("f4"))
                left &= ~m
    for n in range(len(edges) - 1):
        for same in (True, False):
            if found[n, same]:
                print(f"   {edges[n]:>5}-{edges[n + 1]:<4} h, {'both day or both night' if same else 'one day, one night  '}  {stats(np.concatenate(found[n, same]))}")

    print("\n4. satellites passing within 2 hours, same cells [K]")
    pair = defaultdict(list)
    for a_ in range(len(scenes)):
        for b in range(len(scenes)):
            if scenes[a_].sensor < scenes[b].sensor and abs(hours[a_] - hours[b]) <= 2:
                pair[scenes[a_].sensor, scenes[b].sensor, bool(night[a_])].append((stack[a_] - stack[b])[np.isfinite(stack[a_] - stack[b])])
    for (x, y, n), v in sorted(pair.items()):
        print(f"   {x} minus {y}, {'night' if n else 'day'}: {stats(np.concatenate(v))}")


if __name__ == "__main__":
    main()
