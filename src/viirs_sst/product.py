"""Scene plus radiative terms to SST datasets, on the swath and on the 375 m grid."""
import numpy as np
import xarray as xr

from . import collocate, masking, retrieval, rt_interface as rt
from .grid import HRRR_375M, nearest_pixels
from .sensors import get_sensor

COMPONENTS = ("noise", "humidity", "air_temperature", "emissivity", "calibration")


def swath(scene, out, max_satzen, mask_options=None, error_options=None, hrrr_land=None):
    if out.attrs["sensor"] != scene.sensor:
        raise ValueError(f"RTTOV output is for {out.attrs['sensor']}, scene is {scene.sensor}")
    planck = rt.band_planck(out, "I5")
    a, gap = collocate.to_pixels(out, scene.lon, scene.lat)
    sst = retrieval.invert(scene.bt.astype("f8"), a, planck)
    corrected = "lnq" in a
    options = dict(error_options or {}, **({"ln_humidity": a["sigma_lnq"]} if corrected else {}))
    err = retrieval.uncertainty(sst, scene.bt.astype("f8"), a, planck, retrieval.ErrorModel(
        get_sensor(scene.sensor).i5_nedt_210k, **options))
    bits, quality = masking.flag(scene, sst, a["tskin"], gap, max_satzen, hrrr_land, a.get("suspect"),
                                 **(mask_options or {}))
    sst = np.where(quality > 0, sst, np.nan)

    ds = xr.Dataset()
    add = lambda n, v, u, t: ds.__setitem__(n, (("line", "pixel"), np.asarray(v, "f4"), {"units": u, "long_name": t}))
    add("sst", sst, "K", "sea surface skin temperature")
    add("sst_uncertainty", np.where(quality > 0, err["total"], np.nan), "K", "total 1-sigma uncertainty")
    for k in COMPONENTS:
        add(f"uncertainty_{k}", np.where(quality > 0, err[k], np.nan), "K", f"1-sigma uncertainty from {k}")
    add("bt_i5", scene.bt, "K", "I5 brightness temperature")
    add("transmittance", a["tau"], "1", "surface-to-space transmittance")
    add("satellite_zenith_angle", scene.satzen, "degree", "satellite zenith angle")
    if corrected:
        add("humidity_correction", a["lnq"], "1", "change to the weather model's ln(humidity) from M15 and M16")
        add("humidity_correction_uncertainty", a["sigma_lnq"], "1", "1-sigma uncertainty of ln(humidity) after the correction")
    ds["quality_level"] = (("line", "pixel"), quality, {
        "flag_values": np.arange(4, dtype="u1"), "flag_meanings": "none cloud_or_implausible use_with_care good"})
    ds["flags"] = (("line", "pixel"), bits, {
        "flag_masks": np.array(list(masking.FLAGS.values()), "u2"), "flag_meanings": " ".join(masking.FLAGS)})
    ds["lat"] = (("line", "pixel"), scene.lat, {"units": "degrees_north"})
    ds["lon"] = (("line", "pixel"), scene.lon, {"units": "degrees_east"})
    ds.attrs = {"title": "VIIRS I5 375 m sea surface skin temperature", "sensor": get_sensor(scene.sensor).name,
                "viirs_source": scene.source, "time": scene.time.isoformat(), "solar_zenith": round(float(np.nanmedian(scene.solzen)), 1), "cloud_mask": scene.cloud_source,
                **{k: v for k, v in out.attrs.items() if k in
                   ("case", "rt_model", "rttov_coefficients", "hrrr_cycles", "warning", "humidity")}}
    return ds


def to_grid(ds, window):
    """Nearest-pixel resampling of a swath dataset to window = (i0, i1, j0, j1) of the 375 m grid."""
    use = np.isfinite(ds.bt_i5.values)            # skip bow-tie-deleted pixels
    k = nearest_pixels(HRRR_375M, np.where(use, ds.lon, np.nan), np.where(use, ds.lat, np.nan), window)
    out = xr.Dataset(coords={"y": ("y", np.arange(window[2], window[3]), {"long_name": "375 m grid row from south"}),
                             "x": ("x", np.arange(window[0], window[1]), {"long_name": "375 m grid column from west"})})
    for name in ("sst", "sst_uncertainty", "uncertainty_noise", "quality_level", "flags", "satellite_zenith_angle",
                 *(("humidity_correction",) if "humidity_correction" in ds else ())):
        v = ds[name].values.ravel()
        fill = {"quality_level": 0, "flags": masking.FLAGS["no_data"]}.get(name, np.nan)
        g = np.full(k.shape, fill, v.dtype)
        g[k >= 0] = v[k[k >= 0]]
        out[name] = (("y", "x"), g, ds[name].attrs)
    lon, lat = HRRR_375M.lonlat(*np.meshgrid(out.x, out.y))
    out["lat"] = (("y", "x"), lat.astype("f4"), {"units": "degrees_north"})
    out["lon"] = (("y", "x"), lon.astype("f4"), {"units": "degrees_east"})
    out.attrs = {**ds.attrs, "grid": "HRRR Lambert conformal subdivided by 8; 14392 x 8472 cells of 375 m"}
    return out


def write(ds, path):
    enc = {v: {"zlib": True, "complevel": 1, "shuffle": True} for v in ds.data_vars}
    ds.to_netcdf(path, encoding=enc)
    return path
