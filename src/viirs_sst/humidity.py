"""Stage B: correct the weather model's water vapour with M15 and M16, then use it for I5.

M15 and M16 absorb water vapour differently, so they agree on SST only if the humidity is right. One
factor exp(g) scales humidity at all levels. For each 3 km column the difference D(g) = SST(M15) - SST(M16)
is computed from clear pixels, D is averaged over about 15 km, and g minimises

    D(g)^2 / sigma_D^2 + g^2 / sigma_lnq^2

so g stays near 0 (the weather model) where the two channels say little. g is smooth, so it moves the
level of the I5 SST but adds no 375 m structure. RTTOV was run at several humidities, so nothing is linearised.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import gaussian_filter

from . import rt_interface as rt
from .grid import HRRR
from .retrieval import invert

FINE = np.linspace(rt.LNQ_NODES[0], rt.LNQ_NODES[-1], 61)

PROBABLY_CLEAR = 0.05              # weight of a "probably clear" pixel beside 1 for a clear one


@dataclass(frozen=True)
class Options:
    smooth_km: float = 15.0          # full width at half maximum of the averaging
    sigma_lnq: float = 0.20          # assumed error of the model's ln(humidity)
    sigma_bt: float = 0.07           # K, independent error of M15 and of M16, calibration and RTTOV together
    min_pixels: int = 4              # clear 750 m pixels needed in a column, of about 16 at nadir
    largest: float = 0.5             # |g| above this is doubtful: thin cloud, haze, or a model far from the truth
    steepest: float = 0.1            # change of g between 3 km columns above this means two answers were possible
    bt_bias_k: dict = field(default_factory=dict)     # {channel: K it reads too warm against RTTOV}, subtracted


def _weights(g):
    """Lagrange weights of the humidity nodes at g; shape g.shape + (node,)."""
    x = np.array(rt.LNQ_NODES)
    g = np.asarray(g, "f8")[..., None]
    return np.stack([np.prod((g - np.delete(x, i)) / (x[i] - np.delete(x, i)), axis=-1) for i in range(len(x))], -1)


def terms_at(out, channel, g):
    """Radiative terms of every profile with ln(humidity) shifted by g, a number or one value per profile.

    Interpolates ln(optical depth) and l / (1 - tau), which vary much more smoothly than the terms.
    """
    d = out.sel(channel=channel)
    w = np.broadcast_to(_weights(g), d.q_tau.shape)
    tau = d.q_tau.values.astype("f8")
    od = np.exp((w * np.log(-np.log(tau))).sum(-1))
    t = np.exp(-od)
    emit = [(w * d[k].values / (1 - tau)).sum(-1) * (1 - t) for k in ("q_l_up", "q_l_dn")]
    return {"tau": t, "l_up": emit[0], "l_dn": emit[1], "emis": d.emis.values}


def _sst(out, channel, bt, planck, g):
    return invert(bt, terms_at(out, channel, g), planck)


def column_means(out, lon, lat, bts, min_pixels):
    """Mean of each array in `bts` over the pixels in each HRRR water column; NaN if too few. Also the count."""
    i, j = out.hrrr_i.values.astype(int), out.hrrr_j.values.astype(int)
    i0, j0 = i.min(), j.min()
    shape = (j.max() - j0 + 1, i.max() - i0 + 1)
    fi, fj = HRRR.ij(lon, lat)
    ci, cj = np.rint(fi).astype(int) - i0, np.rint(fj).astype(int) - j0
    ok = (ci >= 0) & (ci < shape[1]) & (cj >= 0) & (cj < shape[0])
    k = cj[ok] * shape[1] + ci[ok]
    n = np.bincount(k, minlength=shape[0] * shape[1])
    here = (j - j0) * shape[1] + (i - i0)
    use = (n[here] >= min_pixels) & (out.is_water.values == 1)
    means = [np.where(use, np.bincount(k, np.asarray(b, "f8")[ok], n.size)[here] / np.maximum(n[here], 1), np.nan) for b in bts]
    return means, n[here] * use


def _smoother(out, use, w, fwhm_km):
    """Return (function that averages a per-profile field over nearby `use` columns with weights w, share of such columns)."""
    i, j = out.hrrr_i.values.astype(int), out.hrrr_j.values.astype(int)
    i, j = i - i.min(), j - j.min()
    s = fwhm_km / 2.355 / (HRRR.dx / 1000)

    def blur(v):
        g = np.zeros((j.max() + 1, i.max() + 1))
        g[j[use], i[use]] = v
        return gaussian_filter(g, s, mode="constant", truncate=5)[j, i]

    total = blur(w)
    return (lambda v: blur(v[use] * w) / np.maximum(total, 1e-12)), blur(1.0)


def _fill_outwards(d):
    """Replace NaN along the g axis (0) by the nearest valid value towards g = 0."""
    mid = int(np.argmin(np.abs(FINE)))
    for k in range(mid + 1, len(d)):
        d[k] = np.where(np.isfinite(d[k]), d[k], d[k - 1])
    for k in range(mid - 1, -1, -1):
        d[k] = np.where(np.isfinite(d[k]), d[k], d[k + 1])
    return d


def solve(out, lon, lat, bt15, bt16, trusted, opt=Options()):
    """Solve for g on every column from clear-sea pixels; `trusted` is each pixel's weight. Returns per-profile arrays.

    lnq        correction g
    sigma_lnq  its 1-sigma uncertainty, at most opt.sigma_lnq
    weight     0 = model humidity kept, 1 = set by M15 and M16 alone
    dlnq_dt    change of g per K of error in the model's air temperature
    suspect    1 where g should not be trusted
    """
    if "q_tau" not in out:
        raise ValueError("rttov_out.nc has no humidity runs; run linux/run_rttov.py again")
    bias = lambda c: opt.bt_bias_k.get(c, 0.0)
    n = out.sizes["profile"]
    (b15, b16, share_clear), count = column_means(
        out, np.ravel(lon), np.ravel(lat),
        (np.ravel(bt15) - bias("M15"), np.ravel(bt16) - bias("M16"), np.ravel(trusted)), opt.min_pixels)
    use = np.flatnonzero(count > 0)
    none = {"lnq": np.zeros(n), "sigma_lnq": np.full(n, opt.sigma_lnq), "weight": np.zeros(n), "dlnq_dt": np.zeros(n), "suspect": np.zeros(n)}
    if not len(use):
        return none
    sub, b = out.isel(profile=use), {"M15": b15[use], "M16": b16[use]}
    pl = {c: rt.band_planck(out, c) for c in b}
    d = _fill_outwards(np.stack([_sst(sub, "M15", b["M15"], pl["M15"], g) - _sst(sub, "M16", b["M16"], pl["M16"], g) for g in FINE]))
    valid = np.isfinite(d).all(0)
    use, sub, d = use[valid], sub.isel(profile=np.flatnonzero(valid)), np.clip(d[:, valid], -20, 20)
    b = {c: v[valid] for c, v in b.items()}
    if not len(use):
        return none
    smooth, share = _smoother(out, use, share_clear[use], opt.smooth_km)

    def everywhere(v):
        full = np.zeros(n)
        full[use] = v
        return smooth(full)

    D = np.stack([everywhere(x) for x in d])
    # Few clear columns nearby means little evidence, whatever their mean says.
    trust = np.minimum(1.0, share / 0.1)

    def noise(g):
        """Error of D [K] from errors of sigma_bt in each channel, near humidity g."""
        amp = 0.0
        for c in b:
            hi, lo = (_sst(sub, c, b[c] + s, pl[c], g[use]) for s in (0.1, -0.1))
            amp = amp + np.nan_to_num((hi - lo) / 0.2, nan=5.0) ** 2
        return opt.sigma_bt * np.sqrt(everywhere(amp))

    g = np.zeros(n)
    for _ in range(3):                   # the error of D depends weakly on g
        sd = np.maximum(noise(g), 1e-3)
        cost = trust * (D / sd) ** 2 + (FINE[:, None] / opt.sigma_lnq) ** 2
        k = np.clip(cost.argmin(0), 1, len(FINE) - 2)
        a, m, c = (np.take_along_axis(cost, (k + s)[None], 0)[0] for s in (-1, 0, 1))
        curve = a - 2 * m + c
        g = FINE[k] + (FINE[1] - FINE[0]) * np.clip(np.where(curve > 0, 0.5 * (a - c) / np.where(curve > 0, curve, 1), 0), -1, 1)
    slope = (np.take_along_axis(D, (k + 1)[None], 0)[0] - np.take_along_axis(D, (k - 1)[None], 0)[0]) / (FINE[2] - FINE[0])
    info, prior = trust * (slope / sd) ** 2, 1 / opt.sigma_lnq ** 2
    weight = info / (info + prior)

    def warmer(c):
        t = terms_at(sub, c, g[use])
        s = sub.sel(channel=c)
        t2 = dict(t, tau=t["tau"] * np.exp(-0.5 * s.dod_dt.values), l_up=t["l_up"] + 0.5 * s.dl_up_dt.values,
                  l_dn=t["l_dn"] + 0.5 * s.dl_dn_dt.values)
        return np.nan_to_num((invert(b[c], t2, pl[c]) - invert(b[c], t, pl[c])) / 0.5)

    dd_dt = everywhere(warmer("M15") - warmer("M16"))
    steep = np.where(np.abs(slope) > 1e-3, slope, 1e-3)
    return {"lnq": g, "sigma_lnq": 1 / np.sqrt(info + prior), "weight": weight, "dlnq_dt": -weight * dd_dt / steep,
            "suspect": _suspect(out, g, opt)}


def _suspect(out, g, opt):
    """Columns with an extreme g, or beside a jump in it. Land columns are ignored."""
    i, j, sea = out.hrrr_i.values.astype(int), out.hrrr_j.values.astype(int), out.is_water.values == 1
    i, j = i - i.min(), j - j.min()
    v = np.full((j.max() + 1, i.max() + 1), np.nan)
    v[j[sea], i[sea]] = g[sea]
    bad = np.abs(v) > opt.largest
    for axis in (0, 1):
        jump = np.abs(np.diff(v, axis=axis)) > opt.steepest
        lo, hi = [slice(None)] * 2, [slice(None)] * 2
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        bad[tuple(lo)] |= jump
        bad[tuple(hi)] |= jump
    return bad[j, i].astype("f8")


def apply(out, sol, channels=("I5",)):
    """rttov_out for the corrected humidity, with derivatives there; used like the original by product.swath."""
    new = out.sel(channel=list(channels)).drop_vars(["q_tau", "q_l_up", "q_l_dn"]).copy(deep=True)
    g, h = sol["lnq"], 0.01
    for n, c in enumerate(channels):
        mid, lo, hi = (terms_at(out, c, g + s) for s in (0, -h, h))
        for k in ("tau", "l_up", "l_dn"):
            new[k].values[:, n] = mid[k]
        new.dod_dlnq.values[:, n] = -np.log(hi["tau"] / lo["tau"]) / (2 * h)
        for k in ("l_up", "l_dn"):
            new[f"d{k}_dlnq"].values[:, n] = (hi[k] - lo[k]) / (2 * h)
        # A temperature error in the model also shifts g, which offsets part of its effect.
        for k in ("od", "l_up", "l_dn"):
            new[f"d{k}_dt"].values[:, n] += new[f"d{k}_dlnq"].values[:, n] * sol["dlnq_dt"]
    for k, text in (("lnq", "correction to ln(humidity) from M15 and M16"), ("sigma_lnq", "1-sigma uncertainty of ln(humidity)"),
                    ("suspect", "1 where the humidity correction is extreme or jumps")):
        new[k] = ("profile", sol[k], {"units": "1", "long_name": text})
    return new


def clear_mband(scene, mband, max_satzen, near_cloud_pixels=2):
    """(lon, lat, M15, M16, weight) of 750 m pixels over clear sea, from the 2 x 2 I-band pixels inside each.

    "Probably clear" pixels get a small weight, so they count only where nothing clearer is near.
    """
    from scipy.ndimage import binary_dilation
    from .masking import WATER_TYPES
    if scene.water_type is None:
        raise ValueError("needs the 375 m land mask")
    cloudy = (scene.cloud == 2) | (scene.cloud == 3)
    ok = (scene.cloud <= 1) & np.isin(scene.water_type, WATER_TYPES) & (scene.satzen <= max_satzen)
    ok &= ~binary_dilation(cloudy, np.ones((3, 3), bool), iterations=near_cloud_pixels)
    four = lambda x: x.reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2)
    m = four(ok).all((1, 3)) & np.isfinite(mband["M15"]) & np.isfinite(mband["M16"])
    lon, lat = (four(np.asarray(v, "f8")).mean((1, 3)) for v in (scene.lon, scene.lat))
    m &= np.isfinite(lon) & np.isfinite(lat)
    weight = np.where(four(scene.cloud == 0).all((1, 3)), 1.0, PROBABLY_CLEAR)
    return lon[m], lat[m], mband["M15"][m], mband["M16"][m], weight[m]
