"""Checks on downloaded cases, for each sensor and source; skipped where data is absent."""
import numpy as np
import xarray as xr

from viirs_sst import profiles as pr, rt_interface as rt


def test_pressure_monotonic_and_pwat(case, scene):
    h = xr.open_dataset(case.hrrr_path(case.hrrr_times(scene.time)[0])).load()
    p, q = h.p.values.reshape(50, -1), h.q.values.reshape(50, -1)
    assert (np.diff(p, axis=0) < 0).all() and (p[0] < h.psfc.values.ravel()).all()
    pw = h.pwat.values.ravel()
    d = pr.column_water(pr.half_levels(p, h.psfc.values.ravel()), q) - pw
    assert abs(np.median(d / pw)) < 0.005
    # 2 %, or 0.1 mm in very dry columns, where GRIB rounding of humidity matters.
    assert (np.abs(d) < np.maximum(0.02 * pw, 0.1)).all()


def test_rttov_input_file(case):
    ds = xr.open_dataset(case.dir / "rttov_in.nc").load()
    assert rt.check_input(ds) == [] and ds.attrs["sensor"] == case.sensor.key
    w = pr.column_water(ds.p_half.values.T * 100, ds.q.values.T)
    assert np.abs(w / ds.pwat.values - 1).max() < 0.02


def test_scene(case, scene):
    assert scene.sensor == case.sensor.key and scene.lat.shape[0] % 32 == 0
    assert np.nanmin(scene.bt) > 150 and np.nanmax(scene.bt) < 340
    assert set(np.unique(scene.cloud)) <= {0, 1, 2, 3, 255}
    # Clouds are colder than clear sky; this fails if a mask's numbering is read backwards.
    assert np.nanmedian(scene.bt[scene.cloud == 0]) > np.nanmedian(scene.bt[scene.cloud == 3]) + 5


def test_no_detector_row_has_excess_isolated_cloud(case, scene):
    """Isolated cloud flags should be equally common on every detector away from scan edges."""
    c, row = scene.cloud, np.arange(scene.cloud.shape[0]) % 32
    alone = np.zeros(c.shape, bool)
    alone[3:-3] = (c[3:-3] == 3) & (c[:-6] == 0) & (c[6:] == 0) & np.isfinite(scene.bt[3:-3])
    n = np.array([alone[row == k].sum() for k in range(32)])
    assert n[4:30].max() < 2 * max(np.median(n[4:28]), 50), n


def test_sources_agree(case, scene):
    """The same NOAA-20 scene from NASA and NOAA must match closely."""
    import pytest
    if case.dir.name != "n20_aws" or not (case.root / "n20_earthaccess/selection.json").exists():
        pytest.skip("needs both n20 sources")
    from viirs_sst.case import Case
    nasa = Case({**case.cfg, "source": "earthaccess"}, case.root).scene()
    from viirs_sst.grid import HRRR_375M, nearest_pixels
    box = (12700, 13100, 4300, 4700)
    a, b = (np.where(k >= 0, s.bt.ravel()[k], np.nan) for s, k in
            ((s, nearest_pixels(HRRR_375M, s.lon, s.lat, box)) for s in (nasa, scene)))
    d = (a - b)[np.isfinite(a - b)]
    assert d.size > 10_000 and abs(np.median(d)) < 0.05
