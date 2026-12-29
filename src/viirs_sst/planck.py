"""Band-averaged Planck function in RTTOV's form and units.

Brightness temperature T is corrected to Te = bco + bcs * T before applying Planck at the
channel's central wavenumber. The coefficients come from the RTTOV file, so observed and
simulated radiances are converted identically. Units: mW m-2 sr-1 (cm-1)-1.
"""
from dataclasses import dataclass

import numpy as np

C1, C2 = 1.191042972e-5, 1.438776877


@dataclass(frozen=True)
class BandPlanck:
    wavenumber: float
    bco: float = 0.0
    bcs: float = 1.0
    c1: float = C1
    c2: float = C2

    def radiance(self, t):
        return self.c1 * self.wavenumber ** 3 / np.expm1(self.c2 * self.wavenumber / (self.bco + self.bcs * t))

    def temperature(self, rad):
        te = self.c2 * self.wavenumber / np.log1p(self.c1 * self.wavenumber ** 3 / rad)
        return (te - self.bco) / self.bcs

    def slope(self, t):
        """dB/dT."""
        te = self.bco + self.bcs * t
        x = self.c2 * self.wavenumber / te
        return self.radiance(t) * x / te * self.bcs / -np.expm1(-x)
