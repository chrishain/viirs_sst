"""Composite a region's scenes: the newest usable SST in each 375 m cell over the last days.

    python scripts/make_composite.py config/region_gulf.yml --date 2026-07-01 [--days 8] [--use all] [--sensors n20]
Run process_region.py for the same days first. Writes data/<region>/composite/<region>_<date>_<days>d_<use>.nc
"""
import argparse
import sys
from datetime import timedelta
import numpy as np
from viirs_sst import composite, region
from viirs_sst.case import utc
from viirs_sst.sensors import get_sensor

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("config")
p.add_argument("--date", required=True, nargs="+", help="last day of the composite (UTC); several dates give several files")
p.add_argument("--days", type=int, help="length of the period, target day included")
p.add_argument("--use", choices=("night", "day", "all"), help="passes to use (default: the config, normally night)")
p.add_argument("--sensors", nargs="+")
a = p.parse_args()
r = region.Region.load(a.config)
opt = composite.Options(**{**(r.cfg.get("composite") or {}), **({"days": a.days} if a.days else {}), **({"use": a.use} if a.use else {})})
for text in a.date:
    day = utc(text)
    scenes = composite.scan(r.root / "grids", day, opt)
    if a.sensors:
        names = {get_sensor(s).name for s in a.sensors}
        scenes = [s for s in scenes if s.sensor in names]
    if not scenes:
        sys.exit(f"no processed scenes for {text}; run process_region.py first")
    ds = composite.build(scenes, day, opt)
    tag = f"_{opt.use}" + ("_" + "-".join(a.sensors) if a.sensors else "")
    out = r.root / "composite" / f"{r.cfg['name']}_{day:%Y%m%d}_{opt.days}d{tag}.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    enc = {v: {"zlib": True, "complevel": 1, "shuffle": True} for v in ds.data_vars if ds[v].dims == ("y", "x")}
    ds.to_netcdf(out, encoding=enc)
    q, age, n = ds.quality_level.values, ds.age.values, ds.good_count.values
    seen, sea = q > 0, ds.surface.values == 1
    print(f"{out}\n{len(scenes)} scenes; {np.mean(seen[sea]):.1%} of the sea filled, {np.mean(q[sea] == 3):.1%} with good values; "
          f"median {np.median(n[sea]):.0f} good observations")
    left = "  ".join(f"day {d}: {np.mean((age[seen] >= 24 * d) & (age[seen] < 24 * (d + 1))):.1%}" for d in range(opt.days))
    print(f"filled from (0 = target day)  {left}")
    print(f"newer value passed over as probable cloud: {ds.newer_cold_value_skipped.values[seen].mean():.2%}")
