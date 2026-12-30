"""Rank days by how much of a box ACSPO sees clear in the daytime overpass. Works for any archived date.

    python scripts/rank_acspo.py n20 -79 -66 31 41.5 16.5 19.5 20260605 20260606 ...
Downloads one or two ACSPO files (about 50 MB each) per day into data/acspo_scan.
"""
import sys
from datetime import datetime, timedelta
import numpy as np
from viirs_sst import io_nasa
from compare_acspo import PRODUCT, read
import earthaccess

sensor, box, h0, h1, days = sys.argv[1], tuple(map(float, sys.argv[2:6])), float(sys.argv[6]), float(sys.argv[7]), sys.argv[8:]
found = []
for day in days:
    t = datetime.strptime(day, "%Y%m%d")
    span = tuple((t + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%S") for h in (h0, h1))
    found += earthaccess.search_data(short_name=PRODUCT[sensor], temporal=span, count=20,
                                     bounding_box=(box[0], box[2], box[1], box[3]))
rows = []
for path in io_nasa.download(found, "data/acspo_scan"):
    a = read(path, box)
    area = np.cos(np.radians(a["lat"]))
    sea = np.isfinite(a["sst"])
    if sea.sum() > 1000:
        clear = a["q"] == 5
        cells = np.unique(np.floor(a["lon"][clear] * 20) * 1e5 + np.floor(a["lat"][clear] * 20)).size
        rows.append((cells, clear.sum() / sea.sum(), path.name[:12], np.percentile(a["sst"][clear], [5, 95]) if clear.any() else 0))
for cells, frac, name, sst in sorted(rows, key=lambda r: -r[0]):
    print(f"{name}  clear 0.05-degree cells {cells:6d}  clear share of sea {frac:.2f}  SST 5-95% {np.round(sst, 1)}")
