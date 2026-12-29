"""A strict imitation of the parts of pyrttov v14 that linux/run_rttov.py uses.

It checks names, shapes and call order against the wrapper guide (NWPSAF-MO-UD-057 v1.1) and
answers with the surrogate model. Passing against it does not show the driver works with RTTOV.
"""
import numpy as np
from viirs_sst import surrogate
from viirs_sst.planck import BandPlanck

BAND = {20: ("M15", 936.131), 21: ("I5", 878.241), 22: ("M16", 844.555)}
COR = (0.25, 0.999)
_OPTIONS = {"O3Data", "CO2Data", "EnableInterp", "Solar", "Lambertian", "UseTskinEff", "IrSeaEmisModel",
            "StoreRad", "StoreEmisRefl", "StoreEmisTerms", "Nthreads", "NprofsPerCall"}


class _Options:
    def __setattr__(self, k, v):
        if k not in _OPTIONS:
            raise AttributeError(f"unknown option {k}")
        object.__setattr__(self, k, v)


class Profiles:
    def __init__(self, nprofiles, nlevels, nsurfaces):
        n, v, s = nprofiles, nlevels, nsurfaces
        self.__dict__["_shape"] = {
            "PHalf": (n, v), "P": (n, v - 1), "T": (n, v - 1), "Q": (n, v - 1), "O3": (n, v - 1), "CO2": (n, v - 1),
            "Angles": (n, 4), "SurfGeom": (n, 3), "DateTimes": (n, 6), "SurfType": (n, s, 2),
            "Skin": (n, s, 9), "NearSurface": (n, s, 5), "GasUnits": ()}

    def __setattr__(self, k, v):
        if np.shape(v) != self._shape[k]:
            raise ValueError(f"{k}: shape {np.shape(v)}, expected {self._shape[k]}")
        self.__dict__[k] = v


class Rttov:
    def __init__(self):
        self.Options, self._ch = _Options(), None

    def loadInst(self, channels):
        assert self.FileCoef and list(channels) == sorted(channels)
        self._ch = channels

    def _solve(self, **kw):
        p, out = self.Profiles, []
        assert all(k in p.__dict__ for k in p._shape) and p.GasUnits == 1
        a = dict(p_half=p.PHalf, p=p.P, t=p.T, q=p.Q, satzen=p.Angles[:, 0], tskin=p.Skin[:, 0, 0]) | kw
        for c in self._ch:
            name, v = BAND[c]
            _, *x = surrogate._CH[name]
            out.append(surrogate.solve(**a, planck=BandPlanck(v, *COR), line=x[0], cont=x[1], dry=x[2]))
        return {k: np.stack([o[k] for o in out], 1) for k in out[0]}

    def runDirect(self):
        assert self.Options.StoreEmisTerms and self.Options.StoreRad and self.Options.StoreEmisRefl
        r = self._solve()
        self.EmisTermsTauSfc, self.EmisTermsRadUp, self.EmisTermsRadDown = (r[k][..., None] for k in ("tau", "l_up", "l_dn"))
        self.SurfEmis, self.RadClear, self.BtClear = r["emis"][:, None], r["rad_clear"], r["bt_clear"]
