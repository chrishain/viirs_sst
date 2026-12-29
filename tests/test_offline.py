"""Checks on synthetic data; no downloads needed."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import xarray as xr

from viirs_sst import io_hrrr, io_viirs, profiles as pr, rt_interface as rt
from viirs_sst.grid import HRRR, HRRR_375M


def column(psfc=101300.0, ncol=3):
    sig = np.linspace(0.999, 0.017, 50)[:, None]
    p = np.repeat(sig * psfc, ncol, 1)
    return p, 220 + 70 * p / psfc, 0.012 * (p / psfc) ** 3, np.full(ncol, psfc)


def test_grid_roundtrip_and_nesting():
    i, j = np.array([0, 900.5, 1798]), np.array([0, 500.25, 1058])
    ii, jj = HRRR.ij(*HRRR.lonlat(i, j))
    assert np.allclose(ii, i, atol=1e-6) and np.allclose(jj, j, atol=1e-6)
    assert (HRRR_375M.nx, HRRR_375M.ny, HRRR_375M.dx) == (14392, 8472, 375.0)
    # The centre of an 8x8 block of fine cells is the parent cell's centre.
    a, b = HRRR.ij(*HRRR_375M.lonlat(8 * 700 + 3.5, 8 * 400 + 3.5))
    assert abs(a - 700) < 1e-4 and abs(b - 400) < 1e-4


def test_idx_ranges_with_submessages():
    idx = io_hrrr.parse_idx("1:0:d=x:PRES:surface:anl:\n2:100:d=x:UGRD:10 m above ground:anl:\n"
                            "3:100:d=x:VGRD:10 m above ground:anl:\n4:250:d=x:LAND:surface:anl:")
    assert idx[("PRES", "surface")] == (0, 99)
    assert idx[("UGRD", "10 m above ground")] == idx[("VGRD", "10 m above ground")] == (100, 249)
    assert idx[("LAND", "surface")] == (250, None)


def test_names():
    t, c = io_viirs.parse_name("SVI05_j02_d20261129_t1800288_e1801535_b21004_c20261129182354504000_oeac_ops.h5")
    u, _ = io_viirs.parse_name("JRR-CloudMask_v3r2_n21_s202611291800288_e202611291801535_c202611291827431.nc")
    assert t == u == datetime(2026, 11, 29, 18, 0, 28, 800000, timezone.utc)
    with pytest.raises(ValueError):
        io_viirs.parse_name("nonsense.h5")


def test_remote_reads_across_blocks():
    blob = np.random.default_rng(0).bytes(300_000)

    class Sess:
        def get(self, url, headers, timeout):
            a, b = map(int, headers["Range"][6:].split("-"))
            return type("R", (), {"content": blob[a:b + 1], "raise_for_status": lambda s: None})()

    f = io_viirs.RemoteFile("x", len(blob), Sess())
    f.seek(60_000)
    buf = bytearray(150_000)
    assert f.readinto(buf) == 150_000 and bytes(buf) == blob[60_000:210_000]
    f.seek(-10, 2)
    assert f.readinto(bytearray(50)) == 10


def test_sdr_fill_and_scale(tmp_path):
    import h5py
    raw = np.array([[0, 100, 65527, 65528, 65533, 65535]], "u2")
    with h5py.File(tmp_path / "a.h5", "w") as h:
        g = h.create_group("All_Data/VIIRS-I5-SDR_All")
        for n in ("Radiance", "BrightnessTemperature"):
            g[n], g[n + "Factors"] = raw, np.array([0.01, 1.0], "f4")
        g["QF1_VIIRSIBANDSDR"] = np.zeros((1, 6), "u1")
    bt = io_viirs.read_sdr(tmp_path / "a.h5")["bt"][0]
    assert np.allclose(bt[:2], [1, 2]) and np.isfinite(bt[2]) and np.isnan(bt[3:]).all()


def test_standard_atmosphere():
    # Published US Standard Atmosphere 1976 values.
    assert np.allclose(pr.ussa_temperature(np.array([101325, 22632, 5474.9, 868.02, 110.91])),
                       [288.15, 216.65, 216.65, 228.65, 270.65], atol=0.1)


def test_profile_order_units_and_water():
    p, t, q, ps = column()
    c = pr.build(p, t, q, ps, 428.0)
    assert np.allclose(c["p_half"][-1], 1013.0) and c["p_half"][0, 0] < 0.01
    assert (np.diff(c["p_half"], axis=0) > 0).all()
    assert ((c["p"] > c["p_half"][:-1]) & (c["p"] < c["p_half"][1:])).all()
    assert np.allclose(c["t"][-1], t[0]) and np.allclose(c["q"][-1], q[0])   # surface last
    exact = 0.012 * ps[0] / 4 / pr.G                                       # integral of q dp
    assert np.allclose(pr.column_water(c["p_half"] * 100, c["q"]), exact, rtol=0.01)
    assert 280 < pr.ozone_column_du(c["p_half"] * 100, c["o3"])[0] < 400
    assert np.allclose(c["co2"][5], 428e-6 * 44.0095 / 28.9644, rtol=1e-4)


def hrrr_window():
    """A small HRRR-like window: water with a land strip on the west side."""
    j, i = np.arange(500, 520), np.arange(1500, 1530)
    p, t, q, ps = column(ncol=len(j) * len(i))
    shp = (len(j), len(i))
    ds = xr.Dataset(coords={"j": j, "i": i})
    for k, v in zip("ptq", (p, t, q)):
        ds[k] = (("level", "j", "i"), v.reshape(50, *shp))
    fill = {"psfc": ps[0], "tskin": 290., "t2m": 289., "q2m": .01, "u10": 5., "v10": 0., "icec": 0., "pwat": 30.}
    for k, v in fill.items():
        ds[k] = (("j", "i"), np.full(shp, v))
    ds["land"] = (("j", "i"), np.repeat((i < 1510)[None], 20, 0).astype("f4"))
    lon, lat = HRRR.lonlat(*np.meshgrid(i, j))
    ds["lon"], ds["lat"] = (("j", "i"), lon), (("j", "i"), lat)
    return ds


def test_column_selection_and_roundtrip(tmp_path):
    ds = hrrr_window()
    ii, jj = np.meshgrid(np.arange(1499.6, 1525, 0.25), np.arange(499.6, 520, 0.25))   # points avoid cell edges
    lon, lat = HRRR.lonlat(ii, jj)
    geo = {"lon": lon, "lat": lat, "satzen": (ii - 1500) * 3}     # 60 deg at i = 1520
    out = rt.make_input(ds, geo, 60.0, 2, 428.0)
    assert rt.check_input(out) == []
    assert out.hrrr_i.min() == 1508                               # two land cells kept
    assert out.hrrr_i.max() in (1519, 1520) and float(out.satzen.max()) <= 60
    assert (out.is_water.values == (out.hrrr_i.values >= 1510)).all()
    expect = (out.hrrr_i.values - 1500) * 3
    assert np.abs(out.satzen.values - expect).max() < 0.5
    lon2, lat2 = HRRR.lonlat(out.hrrr_i.values, out.hrrr_j.values)
    assert np.allclose(lon2, out.lon, atol=1e-4) and np.allclose(lat2, out.lat, atol=1e-4)
    back = xr.open_dataset(rt.write(out, tmp_path / "in.nc"))
    assert rt.check_input(back) == [] and back.attrs["rttov_gas_units"] == 1
    back.close()


def test_check_rejects_bad_files():
    ds = hrrr_window()
    ii, jj = np.meshgrid(ds.i, ds.j)
    lon, lat = HRRR.lonlat(ii, jj)
    good = rt.make_input(ds, {"lon": lon, "lat": lat, "satzen": np.full(ii.shape, 10.)}, 60, 0, 428.)
    flipped = good.copy(deep=True); flipped["p_half"].values[:] = good.p_half.values[:, ::-1]
    pascal = good.copy(deep=True); pascal["p_half"].values[:] *= 100; pascal["p"].values[:] *= 100
    nan = good.copy(deep=True); nan["t"].values[0, 0] = np.nan
    for b in (flipped, pascal, nan, good.drop_vars("q")):
        assert rt.check_input(b)


def test_time_interpolation():
    a = hrrr_window(); b = a.copy(deep=True); b["t"] = b["t"] + 4
    t0 = datetime(2026, 11, 29, 18, tzinfo=timezone.utc)
    a.attrs["cycle"], b.attrs["cycle"] = "2026-11-29T18:00:00", "2026-11-29T19:00:00"
    m = rt.interp_time(a, b, t0 + timedelta(minutes=15))
    assert np.allclose(m.t - a.t, 1.0)
    with pytest.raises(ValueError):
        rt.interp_time(a, b, t0 + timedelta(hours=2))
