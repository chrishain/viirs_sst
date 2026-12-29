"""List VIIRS overpasses of a box for one, several or all sensors. No login needed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from viirs_sst.case import utc
from viirs_sst.sensors import SENSORS
from viirs_sst.sources import FIND, find

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("start", help="UTC, e.g. 2026-12-22T16:00")
p.add_argument("end")
p.add_argument("--box", nargs=4, type=float, required=True, metavar=("LON0", "LON1", "LAT0", "LAT1"))
p.add_argument("--sensor", nargs="+", choices=list(SENSORS), default=list(SENSORS))
p.add_argument("--source", choices=list(FIND), default="earthaccess")
a = p.parse_args()
keys = [s for s in a.sensor if a.source != "aws" or SENSORS[s].aws]
with ThreadPoolExecutor(3) as ex:
    rows = [o for r in ex.map(lambda s: find(s, a.source, utc(a.start), utc(a.end), a.box), keys) for o in r]
print("sensor  start (UTC)          covers box  centre distance")
for o in sorted(rows, key=lambda o: (-round(o.coverage, 1), o.centre_km)):
    print(f"{o.sensor:6}  {o.start:%Y-%m-%d %H:%M:%S}  {o.coverage:9.0%}  {o.centre_km:8.0f} km")
