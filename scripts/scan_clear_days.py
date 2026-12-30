"""Rank days by HRRR cloud cover over a box, to choose a test case."""
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import numpy as np
from viirs_sst.grid import HRRR
from viirs_sst.io_hrrr import SURFACE_FIELDS, decode, fetch_messages, grib_url, session

start, end, hour = sys.argv[1], sys.argv[2], int(sys.argv[3])
lon0, lon1, lat0, lat1 = map(float, sys.argv[4:8])
ii, jj = np.meshgrid(np.arange(HRRR.nx), np.arange(HRRR.ny))
lon, lat = HRRR.lonlat(ii, jj)
box = (lon > lon0) & (lon < lon1) & (lat > lat0) & (lat < lat1)
sess = session()
fields = {k: SURFACE_FIELDS[k] for k in ("tcdc", "land", "pwat")}

def one(t):
    try:
        d = {k: decode(m)[0] for k, m in fetch_messages(grib_url(t, "wrfsfc"), fields, sess, 3).items()}
    except Exception as e:
        return t, None, str(e)[:80]
    w = box & (d["land"] < 0.5)
    return t, float((d["tcdc"][w] < 10).mean()), float(np.median(d["pwat"][w]))

a, b = (datetime.strptime(s, "%Y%m%d") for s in (start, end))
days = [a + timedelta(days=k, hours=hour) for k in range((b - a).days + 1)]
first = one(days[0])      # ecCodes loads its tables here; doing that in several threads at once can crash it
with ThreadPoolExecutor(6) as ex:
    res = [first, *ex.map(one, days[1:])]
bad = [r for r in res if r[1] is None]
print("failed:", len(bad), bad[:3])
for t, c, w in sorted((r for r in res if r[1] is not None), key=lambda r: -r[1])[:12]:
    print(f"{t:%Y-%m-%d %HZ} clear={c:.2f} pwat={w:.1f} mm")
