"""Phase 2 checks on scenes with a known answer. No downloads needed."""
import importlib.util
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from test_offline import hrrr_window
from viirs_sst import collocate, masking, product, retrieval, rt_interface as rt, surrogate
from viirs_sst.grid import HRRR, HRRR_375M, nearest_pixels
from viirs_sst.planck import BandPlanck
from viirs_sst.sources import Scene, _overlap, find
from viirs_sst.case import Case

ROOT = Path(__file__).resolve().parents[1]
ATTRS = {"case": "t", "sensor": "n20", "source": "earthaccess", "overpass": "2026-12-22T18:24:00+00:00",
         "hrrr_cycles": "x"}


def humid(ds):
    """Give the window real structure: humidity and temperature increase to the south-east."""
    x = (ds.i - ds.i[0]) / 30 + (ds.j[-1] - ds.j) / 20
    ds["q"] = ds.q * (0.5 + 0.5 * x)
    ds["t"] = ds.t + 2 * x
    return ds


@pytest.fixture(scope="module")
def world():
    """RTTOV input, surrogate output, and a pixel scene simulated at full pixel resolution."""
    h = humid(hrrr_window())
    ii, jj = np.meshgrid(np.arange(1511, 1528, 1 / 8), np.arange(502, 518, 1 / 8))
    lon, lat = HRRR.lonlat(ii, jj)
    satzen = 20 + (ii - 1511) * 1.0
    big_i, big_j = np.meshgrid(np.arange(1500, 1530, 1 / 8), np.arange(500, 520, 1 / 8))
    blon, blat = HRRR.lonlat(big_i, big_j)
    ds = rt.make_input(h, {"lon": blon, "lat": blat, "satzen": 20 + (big_i - 1511) * 1.0}, 60, 2, 428.0)
    ds.attrs |= ATTRS
    out = surrogate.run(ds)
    truth = 288 + 6 / (1 + np.exp(-(ii - 1519) * 8))          # a sharp front, 6 K over about 1 km
    # Exact forward model per pixel, with the profile interpolated to the pixel first.
    fi, fj = (ii - h.i.values[0]).ravel(), (jj - h.j.values[0]).ravel()
    from scipy.ndimage import map_coordinates as mc
    prof = {k: np.stack([mc(h[k].values[z].astype("f8"), [fj, fi], order=1) for z in range(50)]) for k in "ptq"}
    from viirs_sst import profiles
    b = profiles.build(prof["p"], prof["t"], prof["q"], np.full(fi.shape, 101300.0), 428.0)
    pl = rt.band_planck(out, "I5")
    _, *x = surrogate._CH["I5"]
    r = surrogate.solve(b["p_half"].T, b["p"].T, b["t"].T, b["q"].T, satzen.ravel(), truth.ravel(), pl, *x)
    n = np.zeros(ii.shape, "u1")
    scene = Scene("n20", "earthaccess", datetime(2026, 12, 22, 18, 26, tzinfo=timezone.utc), lat, lon, satzen,
                  satzen, r["bt_clear"].reshape(ii.shape), n.copy(), n.copy(), "test")
    return ds, out, scene, truth, pl


def test_planck_roundtrip_and_slope():
    p, t = BandPlanck(878.241, 0.3, 0.999), np.array([210.0, 270, 305])
    assert np.allclose(p.temperature(p.radiance(t)), t)
    assert np.allclose(p.slope(t), (p.radiance(t + .01) - p.radiance(t - .01)) / .02, rtol=1e-6)


def test_inversion_is_exact_given_exact_terms(world):
    _, out, _, _, pl = world
    d = out.sel(channel="I5")
    a = {k: d[k].values for k in ("tau", "l_up", "l_dn", "emis")}
    assert np.abs(retrieval.invert(d.bt_clear.values, a, pl) - d.tskin.values).max() < 1e-6
    assert rt.check_output(out, world[0]) == []


def test_known_scene_without_noise(world):
    _, out, scene, truth, _ = world
    ds = product.swath(scene, out, 60)
    err = ds.sst.values - truth
    assert np.isfinite(err).all() and np.abs(err).max() < 0.01          # Phase 2 criterion
    assert (ds.quality_level.values >= 2).all()                         # the front is never masked


def test_noise_matches_predicted_uncertainty(world):
    _, out, scene, truth, pl = world
    rng = np.random.default_rng(1)
    noisy = pl.temperature(pl.radiance(scene.bt) + rng.normal(0, 0.42 * pl.slope(210.0), scene.bt.shape))
    ds = product.swath(Scene(**{**vars(scene), "bt": noisy}), out, 60)
    z = (ds.sst.values - truth) / ds.uncertainty_noise.values
    assert abs(z.std() - 1) < 0.03 and abs(z.mean()) < 0.03


def test_humidity_and_temperature_uncertainty(world):
    """Perturbing the atmosphere by 1 sigma must move SST by the predicted amount."""
    ds_in, out, scene, truth, pl = world
    base = product.swath(scene, out, 60)
    for change, name in (({"q": ds_in.q * np.exp(0.10)}, "humidity"), ({"t": ds_in.t + 0.5}, "air_temperature")):
        moved = product.swath(scene, surrogate.run(ds_in.assign(change), ("I5",)), 60)
        ratio = np.abs(moved.sst - base.sst).values / base[f"uncertainty_{name}"].values
        assert 0.9 < ratio.min() and ratio.max() < 1.1, name          # everywhere, on both sides of the front


def test_coastal_pixels_use_only_water_columns(world):
    ds_in, out, *_ = world
    spoiled = out.copy(deep=True)
    spoiled["l_up"].values[spoiled.is_water.values == 0] = 1e6            # land columns must not matter
    lon, lat = HRRR.lonlat(np.array([1509.6, 1507.0, 1503.0]), np.full(3, 510.0))
    a, gap = collocate.to_pixels(spoiled, lon, lat)
    assert (a["l_up"][:2] < 200).all() and gap[1] == 3
    assert np.isnan(a["l_up"][2]) and gap[2] > 5


def test_flags(world):
    _, out, scene, truth, _ = world
    cloud, water, bt = scene.cloud.copy(), scene.water_type.copy(), scene.bt.copy()
    cloud[10:12, 10:12], cloud[60, 60], cloud[80, 20] = 3, 1, 255
    water[40, 40], bt[20, 100] = 1, np.nan
    bt[100, 30] -= 25                                                     # cloud missed by the mask
    ds = product.swath(Scene(**{**vars(scene), "cloud": cloud, "water_type": water, "bt": bt}), out, 60)
    q, f = ds.quality_level.values, ds.flags.values
    assert q[10, 10] == 1 and q[8, 8] == 2 and q[60, 60] == 2 and q[80, 20] == 1
    assert q[40, 40] == 0 and q[42, 42] == 2 and np.isnan(ds.sst.values[40, 40])
    assert q[20, 100] == 0 and f[20, 100] & masking.FLAGS["no_data"]
    assert q[100, 30] == 1 and f[100, 30] & masking.FLAGS["cold_outlier"]


def test_missing_land_mask_is_an_error(world):
    _, out, scene, *_ = world
    with pytest.raises(ValueError, match="land mask"):
        product.swath(Scene(**{**vars(scene), "water_type": None}), out, 60)


def test_wrong_sensor_is_rejected(world):
    _, out, scene, *_ = world
    with pytest.raises(ValueError, match="scene is n21"):
        product.swath(Scene(**{**vars(scene), "sensor": "n21"}), out, 60)


def test_grid_resampling():
    w = (12000, 12040, 4000, 4030)
    ii, jj = np.meshgrid(np.arange(w[0], w[1]), np.arange(w[2], w[3]))
    lon, lat = HRRR_375M.lonlat(ii + 0.2, jj - 0.2)
    k = nearest_pixels(HRRR_375M, lon, lat, w)
    assert (k == np.arange(ii.size).reshape(ii.shape)).all()
    lon[5, 5] = np.nan                                                    # a deleted pixel is filled by a neighbour
    k = nearest_pixels(HRRR_375M, lon, lat, w)
    assert k[5, 5] >= 0 and k[5, 5] != 5 * 40 + 5
    assert (nearest_pixels(HRRR_375M, lon, lat, (12100, 12110, 4000, 4010)) == -1).all()


def test_bad_rttov_output_is_caught(world):
    ds_in, out, *_ = world
    wrong = out.copy(deep=True); wrong["l_dn"].values[:] *= 1.5
    assert any("rebuild" in p for p in rt.check_output(wrong, ds_in))
    order = out.isel(profile=slice(None, None, -1))
    assert any("order" in p for p in rt.check_output(order, ds_in))
    assert any("sensor" in p for p in rt.check_output(out.assign_attrs(sensor="n21"), ds_in))


def test_sensor_and_source_choice():
    cfg = ROOT / "config/case_gulfstream_20261222.yml"
    assert Case.load(cfg).sensor.key == "n20"
    c = Case.load(cfg, sensor="n21", source="aws")
    assert c.sensor.name == "NOAA-21" and c.dir.name == "n21_aws"
    with pytest.raises(ValueError, match="unknown sensor"):
        Case.load(cfg, sensor="modis")
    with pytest.raises(ValueError, match="use source earthaccess"):
        find("snpp", "aws", None, None, c.box)


def test_box_coverage():
    lon, lat = np.array([-80, -70, -70, -80.]), np.array([30, 30, 40, 40.])
    assert _overlap(lon, lat, (-79, -71, 31, 39))[0] == 1
    assert abs(_overlap(lon, lat, (-75, -65, 31, 39))[0] - 0.5) < 0.03


COEF = """RTTOV_COEF_FILE
FUNDAMENTAL_CONSTANTS
 ! units of wavenumber
 29979245800.0   ! speed of light
 1.191042972E-05  1.438776877   ! planck constants
FILTER_FUNCTIONS
 ! channel, status, wavenumber, band correction offset and slope, gamma
  20 1 9.36131E+02 2.5E-01 9.99E-01 1.0
  21 1 {i5} 2.5E-01 9.99E-01 1.0
  22 1 8.44555E+02 2.5E-01 9.99E-01 1.0
GASES_UNITS
"""


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tests/fake"))
    monkeypatch.delitem(sys.modules, "pyrttov", raising=False)
    spec = importlib.util.spec_from_file_location("run_rttov", ROOT / "linux/run_rttov.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    yield m
    sys.modules.pop("pyrttov", None)


def test_linux_driver_against_fake_wrapper(world, driver, tmp_path, capsys):
    ds_in, *_ = world
    rt.write(ds_in, tmp_path / "in.nc")
    coef = tmp_path / "rtcoef_noaa_20_viirs_o3co2.dat"
    coef.write_text(COEF.format(i5="8.78241E+02"))
    args = [str(tmp_path / "in.nc"), str(tmp_path / "out.nc"), "--coef", str(coef), "--batch", "70"]
    assert driver.main(args) == 0
    assert "FAIL" not in capsys.readouterr().out
    with xr.open_dataset(tmp_path / "out.nc") as f:
        got = f.load()
    assert rt.check_output(got, ds_in) == [] and list(got.channel.values) == ["I5", "M15", "M16"]
    ref = surrogate.run(ds_in, ("I5",)).sel(channel="I5")
    i5 = got.sel(channel="I5")
    # BT and radiance differ by design: the fake wrapper applies a band correction.
    for k in ("tau", "emis"):
        assert np.allclose(i5[k], ref[k], rtol=1e-6)
    for k in ("dod_dlnq", "dod_dt"):
        assert np.allclose(i5[k], ref[k], rtol=1e-4, atol=1e-7), k


def test_linux_driver_refuses_wrong_files(world, driver, tmp_path):
    rt.write(world[0], tmp_path / "in.nc")
    io = [str(tmp_path / "in.nc"), str(tmp_path / "out.nc"), "--coef"]
    other = tmp_path / "rtcoef_noaa_21_viirs_o3co2.dat"
    other.write_text(COEF.format(i5="8.78241E+02"))
    with pytest.raises(SystemExit, match="NOAA-20"):
        driver.main([*io, str(other)])
    shifted = tmp_path / "rtcoef_noaa_20_viirs_ir.dat"                   # a file numbered differently
    shifted.write_text(COEF.format(i5="1.16E+03"))
    with pytest.raises(SystemExit, match="cm-1"):
        driver.main([*io, str(shifted)])


def test_scan_edge_cloud_artefact():
    from viirs_sst.io_nasa import fix_scan_edge
    c = np.zeros((64, 5), "u1")
    c[28] = c[60] = 3                      # false line on both scans
    c[27:30, 1] = 3                        # real cloud crossing the line
    c[40, 2], c[28, 3] = 3, 255            # single-row cloud elsewhere is kept; missing stays missing
    fix_scan_edge(c)
    assert (c[60] == 0).all() and c[28].tolist() == [0, 3, 0, 255, 0] and c[40, 2] == 3
    d = np.zeros((32, 2), "u1"); d[12] = 3
    fix_scan_edge(d, first_row=16)         # row 12 of a window starting at row 16 is detector 28
    assert (d == 0).all()
