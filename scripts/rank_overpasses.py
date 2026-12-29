"""Rank overpasses by the VIIRS cloud mask over HRRR water cells in a box.

HRRR cloud cover alone is not reliable for choosing cases; use it only to shortlist days.
Usage: rank_overpasses.py lon0 lon1 lat0 lat1 hour0 hour1 land_file.nc day [day ...]
"""
import sys
from datetime import datetime, timedelta, timezone
import h5py
import numpy as np
import xarray as xr
from viirs_sst.grid import HRRR
from viirs_sst.io_hrrr import session
from viirs_sst.io_viirs import RemoteFile, find_granules, list_granules

box = tuple(map(float, sys.argv[1:5])); h0, h1 = map(int, sys.argv[5:7])
h = xr.open_dataset(sys.argv[7]); land = h.land.values > 0.5; oi, oj = int(h.i[0]), int(h.j[0])
sess = session()


class BigBlocks(RemoteFile):
    BLOCK = 1 << 20     # large reads for the arrays; footprints keep the small default


for day in sys.argv[8:]:
    d = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
    for sat in ("n20", "n21"):
        for g in find_granules(sat, d.replace(hour=h0), d.replace(hour=h1), box, sess):
            s = timedelta(seconds=2)
            m = list_granules(sat, "VIIRS-JRR-CloudMask", g.start - s, g.start + s, sess)
            if not m:
                print(0.0, 0.0, sat, g.start, "no cloud mask"); continue
            with BigBlocks(m[0].url, m[0].size, sess) as f, h5py.File(f, "r") as nc:
                # Columns 500-2700 stay below roughly 60 degrees view angle.
                cm, lat, lon = (nc[k][:, 500:2700] for k in ("CloudMask", "Latitude", "Longitude"))
            lon, lat = (np.where(np.abs(a) <= 360, a, 0.0) for a in (lon, lat))   # fill -> outside box
            i, j = HRRR.ij(lon, lat)
            i, j = (np.where(np.isfinite(a), a, -1e6) for a in (i, j))
            i, j = np.rint(i).astype(int) - oi, np.rint(j).astype(int) - oj
            ok = (lon > box[0]) & (lon < box[1]) & (lat > box[2]) & (lat < box[3])
            ok &= (i >= 0) & (i < land.shape[1]) & (j >= 0) & (j < land.shape[0])
            ok[ok] = ~land[j[ok], i[ok]]
            clear = (cm[ok] == 0).sum()
            total = (~land & (h.lon.values > box[0]) & (h.lon.values < box[1])
                     & (h.lat.values > box[2]) & (h.lat.values < box[3])).sum()
            cells = len(np.unique(j[ok][cm[ok] == 0] * 10000 + i[ok][cm[ok] == 0]))
            print(f"{cells / total:.2f} {clear / max(ok.sum(), 1):.2f} {sat} {g.start:%Y-%m-%d %H:%M:%S}", flush=True)
