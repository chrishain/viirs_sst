"""Compare a case's SST, and ACSPO from the same overpass, with buoys.

Sources: NDBC moorings (last 45 days, or the monthly archive for older dates) and NOAA iQuam drifters and moorings (monthly file, about 400 MB).
Run compare_acspo.py first; compare_channels.py adds the M15 and humidity-adjusted columns if it has been run.
Buoys measure bulk water, so skin SSTs get +0.17 K before comparison; ACSPO is compared as it is.
"""
import csv
import gzip
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
import xarray as xr
from scipy.spatial import cKDTree
from viirs_sst import cli

sys.path.insert(0, str(Path(__file__).parent))
from compare_acspo import SKIN, read, xyz                                  # noqa: E402

NDBC = "https://www.ndbc.noaa.gov/"
IQUAM = "https://www.star.nesdis.noaa.gov/pub/socd/sst/iquam/v2.10/{0:%Y%m}-STAR-L2i_GHRSST-SST-iQuam-V2.10-v01.0-fv00.0.nc"
DRIFTER, MOORINGS = (2, 7), (3, 4, 6)     # iQuam platform types: (hi-res) drifters; tropical, coastal, IMOS moorings
RADIUS_KM, HOURS, SAME_PLACE_KM = 1.5, 1.0, 3.0


def ndbc(folder, box, when):
    """Water temperature nearest the overpass from every moored NDBC buoy in the box."""
    saved = folder / f"ndbc_{when:%Y%m%d%H%M}.csv"
    if not saved.exists():
        root = ET.fromstring(requests.get(NDBC + "activestations.xml", timeout=30).content)
        stations = [s.attrib for s in root if s.attrib.get("type") == "buoy" and s.attrib.get("met") == "y"
                    and box[0] < float(s.attrib["lon"]) < box[1] and box[2] < float(s.attrib["lat"]) < box[3]]

        def one(s):
            lines = _ndbc_text(s["id"], when)
            if not lines:
                return None
            col, best = lines[0].lstrip("#").split().index("WTMP"), None
            for w in map(str.split, lines[2:]):
                dt = (datetime(*map(int, w[:5])) - when).total_seconds() / 3600
                if w[col] not in ("MM", "999.0") and abs(dt) <= HOURS and (best is None or abs(dt) < abs(best[0])):
                    best = dt, float(w[col])
            return best and (s["id"], "mooring", float(s["lat"]), float(s["lon"]), best[0], best[1] + 273.15)

        with ThreadPoolExecutor(4) as pool:
            rows = [r for r in pool.map(one, stations) if r]
        with open(saved, "w", newline="") as f:
            csv.writer(f).writerows(rows)
    with open(saved) as f:
        return [(r[0], r[1], *map(float, r[2:])) for r in csv.reader(f)]


def _ndbc_text(station, when):
    """Lines of the recent report, or of the archived month (its name uses the month number, then A, B, C)."""
    if (datetime.now(timezone.utc).replace(tzinfo=None) - when).days < 44:
        r = requests.get(f"{NDBC}data/realtime2/{station.upper()}.txt", timeout=30)
        return r.text.splitlines() if r.status_code == 200 else None
    code = "123456789abc"[when.month - 1]
    r = requests.get(f"{NDBC}data/stdmet/{when:%b}/{station.lower()}{code}{when:%Y}.txt.gz", timeout=30)
    return gzip.decompress(r.content).decode().splitlines() if r.status_code == 200 else None


def iquam(folder, box, when):
    """Best-quality drifter and mooring reports, the one nearest the overpass per platform."""
    saved = folder / f"iquam_{when:%Y%m%d%H%M}.csv"
    path = folder.parents[1] / "iquam" / f"iquam_{when:%Y%m}.nc"        # data/iquam, shared by all cases
    if not saved.exists():
        if not path.exists():
            print(f"no iQuam file; to add drifters download {IQUAM.format(when)} to {path}")
            return []
        with open(saved, "w", newline="") as f:
            csv.writer(f).writerows(_iquam_reports(path, box, when))
    best = {}
    with open(saved) as f:
        for r in csv.reader(f):
            r = (r[0], r[1], *map(float, r[2:]))
            if abs(r[4]) <= HOURS and (r[0] not in best or abs(r[4]) < abs(best[r[0]][4])):
                best[r[0]] = r
    return list(best.values())


def _iquam_reports(path, box, when, hours=6):
    """All good reports in the box within some hours. Slow, as the file holds a month of the globe."""
    import netCDF4
    with netCDF4.Dataset(path) as f:
        get = lambda k, at=slice(None): np.ma.filled(f[k][:][at].astype("f8"), np.nan)
        dt = (get("day") - when.day) * 24 + get("hour") - when.hour
        k = np.flatnonzero(np.abs(dt) <= hours + 1)
        lat, lon = get("lat", k), get("lon", k)
        inside = (lon > box[0]) & (lon < box[1]) & (lat > box[2]) & (lat < box[3])
        k, lat, lon = k[inside], lat[inside], lon[inside]
        dt = dt[k] + (get("minute", k) - when.minute) / 60
        kind, q, sst, ids = get("platform_type", k), get("quality_level", k), get("sst", k), f["platform_id"][:][k]
    ids = netCDF4.chartostring(ids) if ids.ndim == 2 else ids
    ok = (q == 5) & np.isin(kind, DRIFTER + MOORINGS) & np.isfinite(sst) & (np.abs(dt) <= hours)
    return [(str(ids[n]).strip(), "drifter" if kind[n] in DRIFTER else "mooring", lat[n], lon[n], dt[n],
             sst[n] if sst[n] > 100 else sst[n] + 273.15) for n in np.flatnonzero(ok)]


def without_repeats(buoys):
    """One report per location: the same mooring can be in both lists, or have a neighbour alongside."""
    keep = []
    for b in sorted(buoys, key=lambda b: abs(b[4])):
        if all(np.linalg.norm(xyz(b[3], b[2]) - xyz(c[3], c[2])) > SAME_PLACE_KM for c in keep):
            keep.append(b)
    return sorted(keep, key=lambda b: b[2])


class Field:
    def __init__(self, lon, lat, values, ok):
        self.i = np.flatnonzero(ok)
        self.v, self.tree = values, cKDTree(xyz(lon[self.i], lat[self.i]))

    def near(self, p, radius=RADIUS_KM):
        k = self.i[self.tree.query_ball_point(p, radius)]
        return (np.median(self.v[k]), len(k), np.std(self.v[k])) if len(k) else (np.nan, 0, np.nan)


def main():
    p = cli.case_parser(__doc__)
    p.add_argument("--sst", default="sst_swath.nc", help="our swath file, in the case folder")
    p.add_argument("--hours", type=float, default=1.0, help="largest time difference (default 1)")
    a = p.parse_args()
    tag = a.sst.removeprefix("sst").removesuffix("_swath.nc")          # "" or "_corrected"
    global HOURS
    HOURS = a.hours
    case = cli.load(a)
    ds = xr.open_dataset(case.dir / a.sst).load()
    when = datetime.fromisoformat(ds.attrs["time"]).replace(tzinfo=None)
    folder = case.dir.parent / "buoys"
    folder.mkdir(exist_ok=True)
    moored = ndbc(folder, case.box, when)
    # iQuam rounds many mooring positions to 0.1 degree, so NDBC's are used where a buoy is in both
    # (WMO 4400025 is NDBC 44025).
    known = {b[0] for b in moored}
    more = [b for b in iquam(folder, case.box, when) if b[0] not in known and b[0][:2] + b[0][4:] not in known]
    buoys = without_repeats(moored + more)
    lon, lat, sst = (ds[k].values.ravel() for k in ("lon", "lat", "sst"))
    ours = Field(lon, lat, sst, (ds.quality_level.values.ravel() == 3) & np.isfinite(sst))
    box = np.add(case.box, (-0.1, 0.1, -0.1, 0.1))
    if not (case.dir / "acspo_match.nc").exists():
        sys.exit("run compare_acspo.py first")
    names = xr.open_dataset(case.dir / "acspo_match.nc").attrs["acspo_files"].split()
    parts = [read(case.dir.parent / "acspo" / n, box) for n in names]
    ac = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    acspo = Field(ac["lon"], ac["lat"], ac["sst"], (ac["q"] == 5) & np.isfinite(ac["sst"]))
    col = xr.open_dataset(case.dir / "rttov_in.nc")
    vapour = Field(col.lon.values, col.lat.values, col.pwat.values, col.is_water.values == 1)
    extra = {}
    if (case.dir / "channel_match.nc").exists():
        ch = xr.open_dataset(case.dir / "channel_match.nc").load()
        for name, k in (("M15", "sst_M15"), ("M15+M16", "split"), ("I5 adj", "i5_fixed")):
            extra[name] = Field(ch.lon.values, ch.lat.values, ch[k].values, np.isfinite(ch[k].values))

    rows, drifters = [], []
    for name, kind, la, lo, dt, t in buoys:
        p = xyz(lo, la)
        o, a = ours.near(p), acspo.near(p)
        if kind == "drifter":
            drifters.append((o[1] >= 8, a[1] >= 3))
        # The same test for both products: enough clear pixels and no front or stray cloud within the radius.
        if o[1] >= 8 and a[1] >= 3 and o[2] < 0.5 and a[2] < 0.5:
            rows.append(dict(id=name, kind=kind, lat=la, lon=lo, minutes=dt * 60, buoy=t, vapour=vapour.near(p, 6)[0],
                             **{"I5": o[0] - SKIN - t, "ACSPO": a[0] - t},
                             **{k: f.near(p)[0] - SKIN - t for k, f in extra.items()}))
    if not rows:
        sys.exit("no buoys under clear sky in both products")
    cols = ["I5", "ACSPO", *extra]
    print(f"{len(buoys)} separate buoys within {HOURS:g} h, {len(rows)} usable. Satellite minus buoy [K]")
    print(f"{'id':9s}{'kind':9s}{'lat':>6s}{'lon':>8s}{'min':>5s}{'buoy K':>8s}{'vapour':>8s}" + "".join(f"{c:>9s}" for c in cols))
    for r in sorted(rows, key=lambda r: r["vapour"]):
        print(f"{r['id'][:8]:9s}{r['kind']:9s}{r['lat']:6.2f}{r['lon']:8.2f}{r['minutes']:+5.0f}{r['buoy']:8.2f}{r['vapour']:8.1f}"
              + "".join(f"{r[c]:+9.2f}" for c in cols))
    if drifters:
        n = np.array(drifters)
        print(f"drifters in the box: {len(n)}; clear in ours {n[:, 0].sum()}, in ACSPO {n[:, 1].sum()}, in both {n.all(1).sum()}")
    v = np.array([r["vapour"] for r in rows])
    drift = np.array([r["kind"] == "drifter" for r in rows])
    print("\nmedian (standard deviation)")
    for title, m in (("all", v > -1), ("moorings", ~drift), ("drifters", drift), ("vapour < 12 mm", v < 12),
                     ("vapour 12-16 mm", (v >= 12) & (v < 16)), ("vapour >= 16 mm", v >= 16)):
        if m.sum():
            line = ""
            for c in cols:
                d = np.array([r[c] for r in rows])[m]
                d = d[np.isfinite(d)]
                line += f"{c:>9s} {np.median(d):+.2f} ({d.std():.2f}) n={d.size}" if d.size else ""
            print(f"{title:17s}{line}")
    with open(case.dir / f"buoy_match{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
