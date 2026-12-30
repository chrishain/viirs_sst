"""Stand-in for RTTOV so the rest of the chain can run and be tested without it.

A layered, non-scattering clear-sky model with rough water vapour continuum, line and CO2
absorption for the 10-12 um window. It has the right structure and sensitivities of the right
size, but it is NOT accurate: SST made from it is for testing only and is labelled SURROGATE.
"""
import numpy as np

from .planck import BandPlanck
from .sensors import get_sensor

G = 9.80665
# channel: (wavenumber offset from I5 [cm-1], line absorption [m2/kg], self continuum scale, dry optical depth)
_CH = {"I5": (0.0, 0.0030, 1.00, 0.035), "M15": (58.0, 0.0022, 0.80, 0.015), "M16": (-34.0, 0.0045, 1.15, 0.060)}
_SELF = 1.2e-22 * 3.343e21       # continuum per unit vapour pressure [atm-1] times molecules per kg/m2


def emissivity(satzen):
    """Rough calm-sea emissivity: 0.990 at nadir, about 0.965 at 60 degrees."""
    return 0.990 - 0.025 * (np.asarray(satzen, "f8") / 60.0) ** 4


def solve(p_half, p, t, q, satzen, tskin, planck, line, cont, dry):
    """Radiative terms for one channel; arrays are (profile, level), top first, hPa and kg/kg."""
    dp = np.diff(p_half, axis=1)
    w = q * dp * 100 / G                                # vapour per layer [kg m-2]
    vap = q * p / (0.622 + 0.378 * q) / 1013.25         # vapour pressure [atm]
    od = (w * (line * p / 1013.25 + cont * _SELF * vap * np.exp(1800 * (1 / t - 1 / 296)))
          + dry * dp / p_half[:, -1:])
    od = od / np.cos(np.radians(satzen))[:, None]
    above = np.concatenate([np.zeros((len(od), 1)), np.cumsum(od, axis=1)], axis=1)
    below = above[:, -1:] - above
    b = planck.radiance(t)
    tau = np.exp(-above[:, -1])
    l_up = (b * (np.exp(-above[:, :-1]) - np.exp(-above[:, 1:]))).sum(1)
    l_dn = (b * (np.exp(-below[:, 1:]) - np.exp(-below[:, :-1]))).sum(1)
    e = emissivity(satzen)
    rad = tau * (e * planck.radiance(tskin) + (1 - e) * l_dn) + l_up
    return {"tau": tau, "l_up": l_up, "l_dn": l_dn, "emis": e, "rad_clear": rad,
            "bt_clear": planck.temperature(rad)}


def run(ds_in, channels=("I5", "M15", "M16")):
    """Build a complete rttov_out dataset from rttov_in."""
    from .rt_interface import add_sensitivities, humidity_grid, make_output, perturbed
    v0 = get_sensor(ds_in.attrs["sensor"]).i5_wavenumber
    planck = [BandPlanck(v0 + _CH[c][0]) for c in channels]

    def forward(ds):
        a = [ds[k].values.astype("f8") for k in ("p_half", "p", "t", "q", "satzen", "tskin")]
        r = [solve(*a, pl, *_CH[c][1:]) for c, pl in zip(channels, planck)]
        return {k: np.stack([x[k] for x in r], 1) for k in r[0]}

    base = forward(ds_in)
    terms = humidity_grid(ds_in, base, forward) | add_sensitivities(base, {n: (h, forward(d)) for n, h, d in perturbed(ds_in)})
    return make_output(ds_in, terms, planck, channels,
                       {"rt_model": "SURROGATE", "warning": "not RTTOV; for software testing only"})
