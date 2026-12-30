"""Pixel flags and quality level.

quality 3 good, 2 usable with care, 1 cloud or implausible, 0 no retrieval.
Ocean fronts look like cloud edges, so the spatial test only lowers quality to 2.
"""
import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter

FLAGS = {"no_data": 1, "land": 2, "cloud": 4, "probably_clear": 8, "near_cloud": 16, "near_land": 32,
         "high_view_angle": 64, "variable": 128, "cold_outlier": 256, "warm_outlier": 512,
         "atmosphere_extrapolated": 1024, "cloud_mask_missing": 2048, "coarse_land_mask": 4096,
         "humidity_suspect": 8192}
_ZERO = ("no_data", "land", "high_view_angle")
_ONE = ("cloud", "cold_outlier", "warm_outlier", "cloud_mask_missing")
_TWO = ("probably_clear", "near_cloud", "near_land", "variable", "atmosphere_extrapolated", "humidity_suspect")

WATER_TYPES = (0, 3, 5, 6, 7)       # NASA classes: shallow ocean/inland, deep inland/ocean, continental
DEFAULTS = {"near_cloud_pixels": 2, "near_land_pixels": 2, "variable_k": 0.6,
            "cold_limit_k": 8.0, "warm_limit_k": 10.0}


def local_std(x, size=3):
    ok = np.isfinite(x)
    ref = np.nanmean(x) if ok.any() else 0.0
    v = np.where(ok, x - ref, 0.0).astype("f8")
    n = np.maximum(uniform_filter(ok.astype("f8"), size), 1e-9)
    m = uniform_filter(v, size) / n
    return np.sqrt(np.maximum(uniform_filter(v ** 2, size) / n - m ** 2, 0))


def flag(scene, sst, tskin, gap, max_satzen, hrrr_land=None, suspect=None, **opts):
    """Return (flag bits, quality). `tskin` is HRRR's, used only to catch gross errors.
    `suspect` marks pixels whose humidity correction is doubtful (above 0 = near such a column)."""
    o = {**DEFAULTS, **opts}
    if scene.water_type is not None:
        land = ~np.isin(scene.water_type, WATER_TYPES)
    elif hrrr_land is not None:
        land = hrrr_land
    else:
        raise ValueError("no land mask available")
    cloudy = (scene.cloud == 2) | (scene.cloud == 3)
    disk = np.ones((3, 3), bool)
    grow = lambda m, n: binary_dilation(m, disk, iterations=n) if n else m
    with np.errstate(invalid="ignore"):
        tests = {
            "no_data": ~np.isfinite(sst),
            "land": land,
            "cloud": cloudy,
            "probably_clear": scene.cloud == 1,
            "near_cloud": grow(cloudy, o["near_cloud_pixels"]) & ~cloudy,
            "near_land": grow(land, o["near_land_pixels"]) & ~land,
            "high_view_angle": ~(scene.satzen <= max_satzen),
            "variable": local_std(np.where(land, np.nan, scene.bt)) > o["variable_k"],
            "cold_outlier": sst < tskin - o["cold_limit_k"],
            "warm_outlier": sst > tskin + o["warm_limit_k"],
            "atmosphere_extrapolated": (gap > 1) & np.isfinite(gap),
            "cloud_mask_missing": scene.cloud == 255,
            "coarse_land_mask": np.full(sst.shape, scene.water_type is None),
            "humidity_suspect": np.zeros(sst.shape, bool) if suspect is None else suspect > 0,
        }
    bits = np.zeros(sst.shape, "u2")
    for k, m in tests.items():
        bits[m] |= FLAGS[k]
    has = lambda names: (bits & sum(FLAGS[n] for n in names)) != 0
    quality = np.full(sst.shape, 3, "u1")
    quality[has(_TWO)] = 2
    quality[has(_ONE)] = 1
    quality[has(_ZERO)] = 0
    return bits, quality
