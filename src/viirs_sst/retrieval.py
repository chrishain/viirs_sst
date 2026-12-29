"""Single-channel skin temperature and its uncertainty."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ErrorModel:
    """Assumed 1-sigma input errors. Humidity and temperature errors apply to the whole column."""
    nedt_210k: float
    ln_humidity: float = 0.10
    air_temperature: float = 0.5     # K
    emissivity: float = 0.005
    calibration: float = 0.10        # K in brightness temperature


def invert(bt, a, planck):
    """Solve L = tau (e B(Ts) + (1 - e) L_dn) + L_up for Ts. `a` holds the terms per pixel."""
    surface = ((planck.radiance(bt) - a["l_up"]) / a["tau"] - (1 - a["emis"]) * a["l_dn"]) / a["emis"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(surface > 0, planck.temperature(np.where(surface > 0, surface, np.nan)), np.nan)


def uncertainty(sst, bt, a, planck, err):
    """Components and total [K]. Noise is independent per pixel; the rest vary slowly in space.

    Each is the change in B(Ts) that keeps the observed radiance fixed when one input is wrong,
    evaluated at the retrieved SST.
    """
    slope = planck.slope(sst)
    per_rad = 1 / (a["tau"] * a["emis"] * slope)             # K of SST per unit of measured radiance
    leaving = a["emis"] * planck.radiance(sst) + (1 - a["emis"]) * a["l_dn"]

    def atmosphere(x):
        return np.abs(-a["tau"] * a[f"dod_{x}"] * leaving + a[f"dl_up_{x}"]
                      + a["tau"] * (1 - a["emis"]) * a[f"dl_dn_{x}"]) * per_rad

    c = {
        "noise": err.nedt_210k * planck.slope(210.0) * per_rad,       # constant radiance noise
        "humidity": atmosphere("dlnq") * err.ln_humidity,
        "air_temperature": atmosphere("dt") * err.air_temperature,
        "emissivity": np.abs(planck.radiance(sst) - a["l_dn"]) / (a["emis"] * slope) * err.emissivity,
        "calibration": err.calibration * planck.slope(bt) * per_rad,
    }
    c["total"] = np.sqrt(sum(v ** 2 for v in c.values()))
    return c
