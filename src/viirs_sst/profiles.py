"""Convert HRRR native-level columns to RTTOV v14 layers.

RTTOV v14 wants pressure half-levels ordered top to surface, where the last one is
the surface, and temperature and gases on the full levels between them.
Arrays here are (level, column); HRRR input has level 0 nearest the surface.
"""
import numpy as np

G = 9.80665
M_AIR, M_O3, M_CO2 = 28.9644, 47.998, 44.0095
Q_STRAT = 3.0e-6   # kg/kg, about 5 ppmv, above the HRRR top

# Half-levels added above HRRR [Pa]. Only those above the model's top half-level are used.
UPPER_HALF = np.array([0.5, 2, 5, 10, 20, 50, 100, 200, 300, 500, 700, 1000, 1300], "f8")

# US Standard Atmosphere 1976: base geopotential height [m], temperature [K], lapse [K/m]
_USSA_H = np.array([0, 11e3, 20e3, 32e3, 47e3, 51e3, 71e3])
_USSA_T = np.array([288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65])
_USSA_L = np.array([-6.5e-3, 0, 1e-3, 2.8e-3, 0, -2.8e-3, -2.0e-3])

# Approximate AFGL US Standard ozone [km, ppmv]. Ozone has a very small effect on I5.
_O3_Z = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 25, 27.5, 30, 32.5, 35,
                  37.5, 40, 42.5, 45, 47.5, 50, 55, 60, 65, 70, 80.0])
_O3_X = np.array([.0266, .0324, .0339, .0411, .0597, .131, .31, .503, .87, 1.587, 2.58, 3.65,
                  4.63, 5.12, 5.80, 6.55, 7.37, 7.84, 7.80, 7.30, 6.20, 5.25, 4.10, 3.10,
                  1.80, 1.10, 0.70, 0.30, 0.30])


def _ussa_height_table():
    z = np.arange(0, 84.5e3, 100.0)
    k = np.searchsorted(_USSA_H, z, "right") - 1
    t = _USSA_T[k] + _USSA_L[k] * (z - _USSA_H[k])
    integrand = 0.0341632 / t                       # g M / R*
    lnp = np.log(101325.0) - np.concatenate(
        [[0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(z))])
    return z, t, lnp


_Z, _T, _LNP = _ussa_height_table()


def ussa_temperature(p):
    return np.interp(np.log(p), _LNP[::-1], _T[::-1])


def ozone_ppmv(p):
    z = np.interp(np.log(p), _LNP[::-1], _Z[::-1])
    return np.interp(z / 1e3, _O3_Z, _O3_X)


def half_levels(p, psfc):
    """Pressure half-levels (nlev + 1, column), surface first, midway in log pressure.

    HRRR does not provide layer boundaries. Rebuilding them recursively from
    p = mean(half-levels) gave a layer-to-layer zigzag aloft and no better PWAT.
    """
    p = np.asarray(p, "f8")
    out = np.empty((p.shape[0] + 1,) + p.shape[1:])
    out[0] = psfc
    out[1:-1] = np.sqrt(p[1:] * p[:-1])
    out[-1] = p[-1] ** 2 / out[-2]
    return out


def column_water(p_half, q):
    """Water vapour column [kg m-2] from surface-first or top-first layers."""
    return (np.abs(np.diff(p_half, axis=0)) * q).sum(axis=0) / G


def ozone_column_du(p_half, o3):
    return (np.abs(np.diff(p_half, axis=0)) * o3).sum(axis=0) / G / (M_O3 * 1e-3) / 4.4615e-4


def build(p, t, q, psfc, co2_ppmv):
    """Return RTTOV-ordered (top first) profiles as a dict; pressure in hPa, gases kg/kg moist."""
    ph = half_levels(p, psfc)
    top = ph[-1]
    p_up = UPPER_HALF[UPPER_HALF < top.min() * 0.95]
    ncol = p.shape[1]
    upper_half = np.repeat(p_up[:, None], ncol, 1)
    # Layers between added half-levels, the last one closing on the HRRR top.
    edges = np.concatenate([upper_half, top[None]])
    pf = 0.5 * (edges[1:] + edges[:-1])
    # Shift the standard atmosphere to meet HRRR's top temperature, fading out by 1 hPa.
    dt = t[-1] - ussa_temperature(p[-1])
    fade = np.clip(np.log(pf / 100.0) / np.log(p[-1] / 100.0), 0, 1)
    tf = ussa_temperature(pf) + dt * fade

    p_half = np.concatenate([edges, ph[::-1][1:]])
    p_full = np.concatenate([pf, np.asarray(p, "f8")[::-1]])
    temp = np.concatenate([tf, np.asarray(t, "f8")[::-1]])
    hum = np.concatenate([np.full_like(pf, Q_STRAT), np.maximum(np.asarray(q, "f8")[::-1], 1e-7)])
    dry = 1.0 - hum
    return {"p_half": p_half / 100, "p": p_full / 100, "t": temp, "q": hum,
            "o3": ozone_ppmv(p_full) * 1e-6 * M_O3 / M_AIR * dry,
            "co2": np.full_like(p_full, co2_ppmv * 1e-6 * M_CO2 / M_AIR) * dry}
