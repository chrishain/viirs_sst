"""Interpolate per-column radiative terms from the 3 km HRRR grid to I-band pixels."""
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from .grid import HRRR

FIELDS = ("od", "l_up", "l_dn", "emis", "dod_dlnq", "dl_up_dlnq", "dl_dn_dlnq", "dod_dt", "dl_up_dt", "dl_dn_dt")


def to_pixels(out, lon, lat, channel="I5", max_gap_cells=5):
    """Return ({field: pixel array}, distance to the nearest water column [cells]).

    Only HRRR water columns are used, so land air does not leak in at the coast. Gaps are
    filled from the nearest water column first, then all pixels are interpolated bilinearly.
    Pixels farther than max_gap_cells from a water column get NaN.
    """
    d = out.sel(channel=channel)
    i, j = out.hrrr_i.values, out.hrrr_j.values
    i0, j0, pad = i.min(), j.min(), max_gap_cells + 1
    shape = (j.max() - j0 + 1 + 2 * pad, i.max() - i0 + 1 + 2 * pad)
    water = out.is_water.values == 1
    rows, cols = j[water] - j0 + pad, i[water] - i0 + pad
    have = np.zeros(shape, bool)
    have[rows, cols] = True
    dist, near = distance_transform_edt(~have, return_indices=True)

    fi, fj = HRRR.ij(lon, lat)
    pos = np.array([(fj - j0 + pad).ravel(), (fi - i0 + pad).ravel()])
    ok = (np.isfinite(pos).all(0) & (pos >= 0).all(0) & (pos[0] <= shape[0] - 1) & (pos[1] <= shape[1] - 1))
    gap = np.full(pos.shape[1], np.inf)
    gap[ok] = map_coordinates(dist, pos[:, ok], order=0)
    ok &= gap <= max_gap_cells

    # Optical depth varies more linearly than transmittance.
    data = {k: (-np.log(d.tau.values) if k == "od" else d[k].values) for k in FIELDS}
    data["tskin"] = out.tskin.values
    data |= {k: out[k].values for k in ("lnq", "sigma_lnq", "suspect") if k in out}      # present after humidity.apply
    res = {}
    for k, v in data.items():
        g = np.zeros(shape)
        g[rows, cols] = v[water]
        px = np.full(pos.shape[1], np.nan)
        px[ok] = map_coordinates(g[tuple(near)], pos[:, ok], order=1)
        res[k] = px.reshape(np.shape(lon))
    res["tau"] = np.exp(-res.pop("od"))
    return res, gap.reshape(np.shape(lon))
