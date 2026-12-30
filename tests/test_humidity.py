"""Stage B: humidity from M15 and M16, on simulated scenes with a known answer. No downloads needed."""
from datetime import datetime, timezone

import numpy as np
import pytest

from test_offline import hrrr_window
from test_retrieval import ATTRS, humid
from viirs_sst import humidity, product, rt_interface as rt, surrogate
from viirs_sst.grid import HRRR
from viirs_sst.sources import Scene

EXACT = dict(sigma_lnq=5.0, sigma_bt=0.001)          # trust the channels fully


def columns(moist=1.0):
    h = humid(hrrr_window())
    h["q"] = h.q * moist
    ii, jj = np.meshgrid(np.arange(1500, 1530, 1 / 8), np.arange(500, 520, 1 / 8))
    lon, lat = HRRR.lonlat(ii, jj)
    ds = rt.make_input(h, {"lon": lon, "lat": lat, "satzen": np.full(ii.shape, 30.0)}, 60, 2, 428.0)
    ds.attrs |= ATTRS
    return ds, lon, lat, ii


def scene(ds, lon, lat, ii, error, front=6.0):
    """Pixels seen through a true atmosphere whose humidity is the model's times exp(error)."""
    true = surrogate.run(rt.shift_humidity(ds, error))
    sst = 288 + front / (1 + np.exp(-(ii - 1519) * 8))
    from viirs_sst.collocate import to_pixels
    bt = {}
    for c in ("I5", "M15", "M16"):
        a, _ = to_pixels(true, lon, lat, c)
        pl = rt.band_planck(true, c)
        bt[c] = pl.temperature(a["tau"] * (a["emis"] * pl.radiance(sst) + (1 - a["emis"]) * a["l_dn"]) + a["l_up"])
    zero = np.zeros(lon.shape, "u1")
    s = Scene("n20", "earthaccess", datetime(2026, 12, 22, 18, 26, tzinfo=timezone.utc), lat, lon,
              np.full(lon.shape, 30.0), np.full(lon.shape, 30.0), bt["I5"], zero, zero.copy(), "test")
    four = lambda x: x.reshape(x.shape[0] // 2, 2, -1, 2).mean((1, 3))
    return s, {c: four(bt[c]) for c in ("M15", "M16")}, sst


@pytest.fixture(scope="module")
def base():
    ds, lon, lat, ii = columns()
    return ds, surrogate.run(ds), lon, lat, ii


def corrected(out, s, m, **opt):
    sol = humidity.solve(out, *humidity.clear_mband(s, m, 60), humidity.Options(**opt))
    return sol, product.swath(s, humidity.apply(out, sol), 60)


def test_humidity_nodes_reproduce_direct_runs(base):
    ds, out, *_ = base
    assert rt.check_output(out, ds) == []
    for g in (-0.75, -0.13, 0.1, 0.45):
        direct = surrogate.run(rt.shift_humidity(ds, g))
        for c in ("I5", "M15", "M16"):
            t, d = humidity.terms_at(out, c, g), direct.sel(channel=c)
            assert np.allclose(t["tau"], d.tau, rtol=2e-4) and np.allclose(t["l_up"], d.l_up, rtol=2e-3), (g, c)


@pytest.mark.parametrize("error", [-0.4, -0.15, 0.0, 0.2, 0.4])
def test_uniform_humidity_error_is_recovered(base, error):
    ds, out, lon, lat, ii = base
    s, m, truth = scene(ds, lon, lat, ii, error)
    sol, sst = corrected(out, s, m, **EXACT)
    sea = np.isfinite(sst.sst.values)
    assert np.abs(sol["lnq"][ds.is_water.values == 1] - error).max() < 0.02
    assert np.abs(sst.sst.values - truth)[sea].max() < 0.06          # including the 6 K front
    if abs(error) >= 0.15:
        before = product.swath(s, out, 60).sst.values
        assert np.nanmedian(np.abs(before - truth)) > 0.2


def test_varying_humidity_error_is_reduced(base):
    ds, out, lon, lat, ii = base
    error = 0.25 * np.sin((ds.hrrr_i - 1500) / 30 * np.pi)          # over 90 km
    s, m, truth = scene(ds, lon, lat, ii, error)
    _, sst = corrected(out, s, m)
    before = product.swath(s, out, 60).sst.values - truth
    after = sst.sst.values - truth
    assert np.nanstd(after) + abs(np.nanmean(after)) < 0.35 * (np.nanstd(before) + abs(np.nanmean(before)))


def test_no_evidence_keeps_the_model(base):
    ds, out, lon, lat, ii = base
    s, m, _ = scene(ds, lon, lat, ii, 0.3)
    s.cloud[:] = 3
    sol, _ = corrected(out, s, m)
    assert (sol["lnq"] == 0).all() and (sol["weight"] == 0).all() and np.allclose(sol["sigma_lnq"], 0.2)
    s.cloud[:, ii[0] < 1514] = 0                         # clear in the west of the water only
    sol, _ = corrected(out, s, m)
    i, sea = ds.hrrr_i.values, ds.is_water.values == 1
    assert sol["weight"][sea & (i <= 1512)].min() > 0.5 and sol["weight"][i >= 1528].max() < 0.05
    assert np.abs(sol["lnq"][i >= 1528]).max() < 0.02
    assert (sol["sigma_lnq"] <= 0.2 + 1e-12).all()


def test_correction_adds_no_fine_structure(base):
    ds, out, lon, lat, ii = base
    s, m, _ = scene(ds, lon, lat, ii, 0.2)
    rng = np.random.default_rng(2)
    m = {c: v + rng.normal(0, 0.03, v.shape) for c, v in m.items()}
    sol, sst = corrected(out, s, m)
    step = np.abs(np.diff(sst.humidity_correction.values, axis=1))
    assert np.nanmax(step) < 0.005                            # 375 m to the next pixel


def test_uncertainty_covers_channel_errors(base):
    """Random M15 and M16 calibration errors must move SST by about the predicted amount."""
    ds, _, lon, lat, ii = base
    ds = ds.assign(q=ds.q * 1.8)
    out = surrogate.run(ds)
    s, m, truth = scene(ds, lon, lat, ii, 0.0, front=0.0)
    rng, z = np.random.default_rng(3), []
    for _ in range(25):
        e = {c: rng.normal(0, 0.07) for c in m}
        _, sst = corrected(out, s, {c: m[c] + e[c] for c in m}, sigma_lnq=5.0)
        z.append(np.nanmedian((sst.sst.values - truth) / sst.uncertainty_humidity.values))
    assert 0.6 < np.std(z) < 1.5, np.std(z)


def test_known_bias_is_removed_and_old_files_are_refused(base):
    ds, out, lon, lat, ii = base
    s, m, truth = scene(ds, lon, lat, ii, 0.1)
    m["M16"] = m["M16"] - 0.2
    _, wrong = corrected(out, s, m, **EXACT)
    _, right = corrected(out, s, m, **EXACT, bt_bias_k={"M16": -0.2})
    err = lambda d: np.nanmedian(np.abs(d.sst.values - truth))
    assert err(right) < 0.05 < err(wrong)
    with pytest.raises(ValueError, match="run linux/run_rttov.py again"):
        humidity.solve(out.drop_vars("q_tau"), *humidity.clear_mband(s, m, 60))


def test_extreme_corrections_are_flagged(base):
    from viirs_sst.masking import FLAGS
    ds, out, lon, lat, ii = base
    for error, bad in ((0.55, True), (0.2, False)):
        s, m, _ = scene(ds, lon, lat, ii, error)
        _, sst = corrected(out, s, m, **EXACT)
        q, f = sst.quality_level.values, sst["flags"].values & FLAGS["humidity_suspect"]
        sea = q > 0
        assert ((f[sea] > 0) == bad).all() and (not bad or (q[sea] <= 2).all())


def test_probably_clear_pixels_are_a_fallback(base):
    ds, out, lon, lat, ii = base
    s, m, _ = scene(ds, lon, lat, ii, 0.2)
    west, sea = ii[0] < 1519, ds.is_water.values == 1
    s.cloud[:, west] = 1
    half = ii[0, ::2] < 1519
    m["M16"] = np.where(half, m["M16"] - 0.5, m["M16"])           # thin cloud makes the west misleading
    sol, _ = corrected(out, s, m, **EXACT)
    i = ds.hrrr_i.values
    assert (sol["weight"][sea & (i < 1513)] > 0.9).all()          # used where nothing better is near
    assert np.abs(sol["lnq"][sea & (i >= 1521)] - 0.2).max() < 0.03     # but no harm to the clear side
