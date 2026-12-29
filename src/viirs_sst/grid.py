"""HRRR Lambert grid and the nested 375 m output grid.

HRRR uses a spherical earth. VIIRS latitude/longitude is used directly on that
sphere, with no datum shift, which is how HRRR's own lat/lon are defined.
"""
from dataclasses import dataclass

import numpy as np
from pyproj import Proj

R_EARTH = 6371229.0


@dataclass(frozen=True)
class LambertGrid:
    nx: int
    ny: int
    dx: float
    lat1: float   # centre of the first (south-west) cell
    lon1: float
    lat0: float = 38.5
    lon0: float = -97.5

    @property
    def proj(self):
        return Proj(proj="lcc", lat_1=self.lat0, lat_2=self.lat0, lat_0=self.lat0,
                    lon_0=self.lon0, R=R_EARTH)

    def ij(self, lon, lat):
        """Fractional (i, j); integers are cell centres, j increases northward."""
        p = self.proj
        x0, y0 = p(self.lon1, self.lat1)
        x, y = p(np.asarray(lon, "f8"), np.asarray(lat, "f8"))
        return (x - x0) / self.dx, (y - y0) / self.dx

    def lonlat(self, i, j):
        p = self.proj
        x0, y0 = p(self.lon1, self.lat1)
        return p(x0 + np.asarray(i, "f8") * self.dx, y0 + np.asarray(j, "f8") * self.dx,
                 inverse=True)

    def nested(self, factor):
        """Grid with cells `factor` times smaller covering the same outer edges."""
        off = -0.5 + 0.5 / factor
        lon, lat = self.lonlat(off, off)
        return LambertGrid(self.nx * factor, self.ny * factor, self.dx / factor,
                           float(lat), float(lon), self.lat0, self.lon0)


HRRR = LambertGrid(1799, 1059, 3000.0, 21.138123, -122.719528)
HRRR_375M = HRRR.nested(8)


def nearest_pixels(grid, lon, lat, window, radius=700.0):
    """For each cell in window = (i0, i1, j0, j1), the flat index of the nearest pixel, or -1.

    Nearest neighbour keeps the native resolution and noise; nothing is averaged. The radius
    covers pixel spacing out to about 60 degrees view angle.
    """
    from scipy.spatial import cKDTree
    i0, i1, j0, j1 = window
    fi, fj = grid.ij(np.ravel(lon), np.ravel(lat))
    pad = radius / grid.dx + 1
    keep = np.flatnonzero((fi > i0 - pad) & (fi < i1 + pad) & (fj > j0 - pad) & (fj < j1 + pad))
    out = np.full((j1 - j0, i1 - i0), -1, "i8")
    if not len(keep):
        return out
    tree = cKDTree(np.column_stack([fi[keep], fj[keep]]), balanced_tree=False, compact_nodes=False)
    for a in range(j0, j1, 512):                # rows in blocks, to bound memory
        b = min(a + 512, j1)
        ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(a, b))
        _, k = tree.query(np.column_stack([ii.ravel(), jj.ravel()]), distance_upper_bound=radius / grid.dx,
                          workers=4)
        hit = k < len(keep)
        block = np.full(k.shape, -1, "i8")
        block[hit] = keep[k[hit]]
        out[a - j0:b - j0] = block.reshape(ii.shape)
    return out
