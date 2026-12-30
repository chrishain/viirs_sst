"""The NetCDF files exchanged with the Linux RTTOV run. Nothing here needs RTTOV."""
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import binary_dilation

from . import profiles
from .grid import HRRR
from .planck import BandPlanck
from .sensors import CHANNELS

SCHEMA = "viirs_sst rttov_in 1.0"

# name: (dimension, units, description)
VARS = {
    "p_half": ("half_level", "hPa", "pressure half-levels, top to surface; the last is the surface"),
    "p": ("layer", "hPa", "pressure full levels"),
    "t": ("layer", "K", "temperature on full levels"),
    "q": ("layer", "kg/kg", "water vapour, over moist air"),
    "o3": ("layer", "kg/kg", "ozone, over moist air (standard-atmosphere climatology)"),
    "co2": ("layer", "kg/kg", "carbon dioxide, over moist air (uniform)"),
    "tskin": (None, "K", "HRRR skin temperature, nominal value only"),
    "t2m": (None, "K", "2 m temperature"),
    "q2m": (None, "kg/kg", "2 m water vapour, over moist air"),
    "u10": (None, "m/s", "10 m eastward wind"),
    "v10": (None, "m/s", "10 m northward wind"),
    "satzen": (None, "degree", "satellite zenith angle, mean over the HRRR cell"),
    "lat": (None, "degrees_north", "latitude"),
    "lon": (None, "degrees_east", "longitude"),
    "icec": (None, "1", "HRRR sea-ice fraction"),
    "pwat": (None, "kg m-2", "HRRR precipitable water, for checking only"),
}


def interp_time(ds0, ds1, when):
    """Linear interpolation between two HRRR analyses. Land mask is static."""
    t0, t1 = (np.datetime64(d.attrs["cycle"]) for d in (ds0, ds1))
    w = float((np.datetime64(when.replace(tzinfo=None)) - t0) / (t1 - t0))
    if not 0 <= w <= 1:
        raise ValueError(f"{when} is outside {t0}..{t1}")
    out = ds0 * (1 - w) + ds1 * w
    out["land"] = ds0["land"]
    for c in ("lat", "lon"):
        out[c] = ds0[c]
    out.attrs = {"hrrr_cycles": f"{t0} {t1}", "hrrr_weight_second": w}
    return out


def satzen_on_hrrr(geo, i, j, step=2):
    """Mean satellite zenith angle of the I-band pixels in each HRRR cell; NaN if none."""
    s = (slice(None, None, step),) * 2
    lon, lat, sz = (geo[k][s].ravel() for k in ("lon", "lat", "satzen"))
    ok = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(sz)
    fi, fj = HRRR.ij(lon[ok], lat[ok])
    ci, cj = np.rint(fi).astype(int) - i[0], np.rint(fj).astype(int) - j[0]
    ny, nx = len(j), len(i)
    inside = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
    k = cj[inside] * nx + ci[inside]
    n = np.bincount(k, minlength=nx * ny)
    total = np.bincount(k, weights=sz[ok][inside], minlength=nx * ny)
    return np.where(n > 0, total / np.maximum(n, 1), np.nan).reshape(ny, nx)


def make_input(hrrr, geo, max_satzen, buffer_cells, co2_ppmv, wanted=None):
    """Select columns in the swath over or near water and build the RTTOV input dataset.

    `wanted` (j, i) can leave out more columns, such as cloudy ones."""
    satzen = satzen_on_hrrr(geo, hrrr.i.values, hrrr.j.values)
    water = hrrr.land.values < 0.5
    near = binary_dilation(water, np.ones((3, 3), bool), iterations=buffer_cells) if buffer_cells else water
    pick = near & (satzen <= max_satzen)      # NaN compares False
    if wanted is not None:
        pick &= wanted
    if not pick.any():
        raise ValueError("no HRRR columns selected")
    jj, ii = np.nonzero(pick)
    prof = profiles.build(*(hrrr[k].values[:, pick] for k in "ptq"),
                          hrrr.psfc.values[pick], co2_ppmv)
    data = {k: v.T for k, v in prof.items()}
    for k in ("tskin", "t2m", "q2m", "u10", "v10", "lat", "lon", "icec", "pwat"):
        data[k] = hrrr[k].values[pick]
    data["satzen"] = satzen[pick]

    ds = xr.Dataset()
    for name, (dim, units, text) in VARS.items():
        dtype = "f8" if name in ("p", "p_half") else "f4"
        ds[name] = (("profile", dim) if dim else ("profile",), data[name].astype(dtype),
                    {"units": units, "long_name": text})
    ds["hrrr_i"] = ("profile", hrrr.i.values[ii].astype("i4"), {"long_name": "HRRR column, 0-based from west"})
    ds["hrrr_j"] = ("profile", hrrr.j.values[jj].astype("i4"), {"long_name": "HRRR row, 0-based from south"})
    ds["is_water"] = ("profile", water[pick].astype("i1"),
                      {"long_name": "1 = HRRR water cell, 0 = land cell near water"})
    ds.attrs = {"schema": SCHEMA, "rttov_gas_units": 1, "rttov_surftype": 1,
                "rttov_channels": " ".join(f"{k}={v}" for k, v in CHANNELS.items()), **hrrr.attrs}
    return ds


def check_input(ds):
    """Return a list of problems that would make the file unsafe to run."""
    bad = []
    need = set(VARS) | {"hrrr_i", "hrrr_j", "is_water"}
    if need - set(ds.variables):
        return [f"missing variables: {sorted(need - set(ds.variables))}"]
    for k in VARS:
        if not np.isfinite(ds[k].values).all():
            bad.append(f"{k} has non-finite values")
    ph, p = ds.p_half.values, ds.p.values
    if not (np.diff(ph, axis=1) > 0).all():
        bad.append("p_half does not increase downward")
    if not ((p > ph[:, :-1]) & (p < ph[:, 1:])).all():
        bad.append("p outside its layer")
    limits = {"t": (150, 340), "q": (0, 0.05), "o3": (0, 3e-5), "tskin": (200, 340), "t2m": (200, 330),
              "q2m": (0, 0.05), "satzen": (0, 75), "u10": (-80, 80), "v10": (-80, 80)}
    for k, (a, b) in limits.items():
        if ds[k].min() < a or ds[k].max() > b:
            bad.append(f"{k} outside {a}..{b}")
    if ph[:, -1].min() < 500 or ph[:, -1].max() > 1090:
        bad.append("surface pressure is not in hPa")
    return bad


def write(ds, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    enc = {v: {"zlib": True, "complevel": 1, "shuffle": True} for v in ds.data_vars}
    ds.to_netcdf(path, encoding=enc)
    return path


# ---- rttov_out.nc -------------------------------------------------------------------------

OUT_SCHEMA = "viirs_sst rttov_out 1.0"
RAD = "mW m-2 sr-1 (cm-1)-1"
OUT_VARS = {
    "tau": ("1", "surface-to-space transmittance"),
    "l_up": (RAD, "upwelling atmospheric radiance at the top of the atmosphere"),
    "l_dn": (RAD, "downwelling atmospheric radiance at the surface"),
    "emis": ("1", "surface emissivity"),
    "rad_clear": (RAD, "clear-sky radiance at the top of the atmosphere"),
    "bt_clear": ("K", "clear-sky brightness temperature"),
    "dod_dlnq": ("1", "change in optical depth per unit change in ln(humidity) at all levels"),
    "dl_up_dlnq": (RAD, "change in l_up per unit change in ln(humidity) at all levels"),
    "dl_dn_dlnq": (RAD, "change in l_dn per unit change in ln(humidity) at all levels"),
    "dod_dt": ("K-1", "change in optical depth per K of warming at all levels"),
    "dl_up_dt": (RAD + " K-1", "change in l_up per K of warming at all levels"),
    "dl_dn_dt": (RAD + " K-1", "change in l_dn per K of warming at all levels"),
}
STEP_LNQ, STEP_T = 0.02, 0.2      # perturbations used to form the derivatives

# Full runs with ln(humidity) shifted by these amounts in the troposphere, for the M15/M16 correction. With these
# six nodes the interpolated SST is within 0.02 K (I5) and 0.05 K (M16) of RTTOV in 99.9 % of 39,000 columns.
LNQ_NODES = (-0.9, -0.6, -0.3, 0.0, 0.3, 0.6)
GRID_VARS = {"q_tau": "tau", "q_l_up": "l_up", "q_l_dn": "l_dn"}
Q_MAX = 0.04                      # kg/kg, above any real air; keeps the wettest runs inside check_input's limit


def perturbed(ds):
    """Yield (name, step, rttov_in with humidity or air temperature perturbed at all levels)."""
    f = np.exp(STEP_LNQ)
    yield "dlnq", STEP_LNQ, ds.assign(q=ds.q.astype("f8") * f, q2m=ds.q2m.astype("f8") * f)
    yield "dt", STEP_T, ds.assign(t=ds.t.astype("f8") + STEP_T, t2m=ds.t2m.astype("f8") + STEP_T)


def shift_humidity(ds, g):
    """rttov_in with ln(humidity) raised by g below 300 hPa, fading to no change at 100 hPa.

    The stratosphere has next to no effect here, and scaling it leaves the range RTTOV was trained on.
    """
    share = np.clip(np.log(ds.p / 100.0) / np.log(3.0), 0, 1)
    return ds.assign(q=np.minimum(ds.q.astype("f8") * np.exp(g * share), Q_MAX),
                     q2m=np.minimum(ds.q2m.astype("f8") * np.exp(g), Q_MAX))


def humidity_grid(ds, base, forward):
    """Terms at every LNQ_NODES humidity, as {name: (profile, channel, node)}. `base` is the unshifted run."""
    runs = [base if g == 0 else forward(shift_humidity(ds, g)) for g in LNQ_NODES]
    return {k: np.stack([r[v] for r in runs], -1) for k, v in GRID_VARS.items()}


def add_sensitivities(terms, moved):
    """Add derivatives of the terms. moved: {name: (step, terms after the perturbation)}.

    Derivatives of the terms, not of BT, are stored because BT sensitivity depends on the skin
    temperature, and HRRR's can be several kelvin out near fronts.
    """
    out = dict(terms)
    for name, (step, m) in moved.items():
        out[f"dod_{name}"] = -np.log(m["tau"] / terms["tau"]) / step
        for k in ("l_up", "l_dn"):
            out[f"d{k}_{name}"] = (m[k] - terms[k]) / step
    return out


def make_output(ds_in, terms, planck, channels, attrs):
    """Assemble rttov_out. terms: {name: (profile, channel)}; planck: one BandPlanck per channel."""
    ds = xr.Dataset(coords={"channel": ("channel", list(channels))})
    for k, (units, text) in OUT_VARS.items():
        ds[k] = (("profile", "channel"), np.asarray(terms[k], "f8"), {"units": units, "long_name": text})
    if "q_tau" in terms:
        ds["lnq_node"] = ("lnq_node", list(LNQ_NODES), {"long_name": "shift of ln(humidity) in the troposphere"})
        for k, v in GRID_VARS.items():
            ds[k] = (("profile", "channel", "lnq_node"), np.asarray(terms[k], "f4"),
                     {"units": OUT_VARS[v][0], "long_name": OUT_VARS[v][1] + ", at each shifted humidity"})
    for k in ("hrrr_i", "hrrr_j", "tskin", "is_water"):
        ds[k] = ds_in[k]
    ds["rttov_channel"] = ("channel", [CHANNELS[c] for c in channels])
    for k in ("wavenumber", "bco", "bcs", "c1", "c2"):
        ds["planck_" + k] = ("channel", [getattr(p, k) for p in planck])
    keep = ("case", "sensor", "source", "overpass", "hrrr_cycles")
    ds.attrs = {"schema": OUT_SCHEMA, **{k: ds_in.attrs[k] for k in keep if k in ds_in.attrs}, **attrs}
    return ds


def band_planck(ds, channel):
    c = ds.sel(channel=channel)
    return BandPlanck(*(float(c["planck_" + k]) for k in ("wavenumber", "bco", "bcs", "c1", "c2")))


def closure(ds):
    """Rebuilt minus reported clear-sky BT [K], shape (profile, channel). Should be near zero."""
    out = np.empty(ds.tau.shape)
    for k, c in enumerate(ds.channel.values):
        d, pl = ds.isel(channel=k), band_planck(ds, c)
        sfc = d.emis * pl.radiance(d.tskin.values.astype("f8")) + (1 - d.emis) * d.l_dn
        out[:, k] = pl.temperature((d.tau * sfc + d.l_up).values) - d.bt_clear.values
    return out


def check_humidity_grid(ds):
    """Problems with the runs at shifted humidity; none if the file has no such runs."""
    if "q_tau" not in ds:
        return []
    if tuple(ds.lnq_node.values) != LNQ_NODES:
        return ["humidity runs were made at other shifts; run RTTOV again"]
    bad, zero = [], LNQ_NODES.index(0.0)
    for k, v in GRID_VARS.items():
        if not np.isfinite(ds[k].values).all():
            bad.append(f"{k} has non-finite values")
        elif not np.allclose(ds[k].values[..., zero], ds[v].values, rtol=1e-5):
            bad.append(f"{k} at zero shift differs from {v}")
    if not (np.diff(ds.q_tau.values, axis=-1) < 0).all():
        bad.append("transmittance does not fall as humidity rises")
    return bad


def check_output(ds, ds_in=None, tol=0.01):
    """Return a list of problems with rttov_out; empty means it is safe to use."""
    missing = [k for k in (*OUT_VARS, "hrrr_i", "hrrr_j", "tskin", "planck_wavenumber") if k not in ds.variables]
    if missing:
        return [f"missing variables: {missing}"]
    bad = [f"{k} has non-finite values" for k in OUT_VARS if not np.isfinite(ds[k].values).all()]
    for k in ("tau", "emis"):
        if ds[k].min() <= 0 or ds[k].max() > 1.001:
            bad.append(f"{k} outside 0..1")
    if ds_in is not None:
        if ds.sizes["profile"] != ds_in.sizes["profile"]:
            return bad + ["profile count differs from rttov_in"]
        if not all((ds[k].values == ds_in[k].values).all() for k in ("hrrr_i", "hrrr_j")):
            bad.append("profile order differs from rttov_in")
        for k in ("case", "sensor", "overpass"):
            if ds.attrs.get(k) != ds_in.attrs.get(k):
                bad.append(f"{k} differs from rttov_in")
    if not bad:
        worst = np.abs(closure(ds)).max(axis=0)
        bad += [f"{c}: terms rebuild BT only to {w:.3f} K (limit {tol})"
                for c, w in zip(ds.channel.values, worst) if w > tol]
    return bad + check_humidity_grid(ds)
