"""Composite rules on small stacks with a known answer."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import xarray as xr

from viirs_sst import composite
from viirs_sst.composite import Options, choose
from viirs_sst.masking import FLAGS

DAY = datetime(2026, 7, 1, tzinfo=timezone.utc)
NAN = np.nan


def pick(sst, q, hours, **opt):
    c = lambda v, t: np.array(v, t)[:, None]
    k, n, skipped = choose(c(sst, "f4"), c(q, "u1"), hours, Options(**opt))
    return int(k[0]), int(n[0]), bool(skipped[0])


def test_newest_good_wins_and_care_is_a_last_resort():
    assert pick([300, 301, 299.5], [3, 3, 3], [1, 30, 60]) == (0, 3, False)
    assert pick([NAN, 301, 299.5], [0, 3, 3], [1, 30, 60]) == (1, 2, False)
    assert pick([300, 301, 299.5], [2, 1, 3], [1, 30, 60]) == (2, 1, False)      # good and old before doubtful and new
    assert pick([300, 301, 299.5], [1, 2, 2], [1, 30, 60]) == (1, 0, False)
    assert pick([300, 301, NAN], [1, 1, 0], [1, 30, 60])[0] == -1


def test_isolated_cold_value_is_passed_over_but_real_cooling_is_kept():
    assert pick([296, 301, 301, 301], [3] * 4, [1, 30, 60, 90]) == (1, 4, True)
    assert pick([296, 296.5, 301, 301, 301], [3] * 5, [1, 13, 60, 90, 100]) == (0, 5, False)     # seen twice
    # two granules of the same pass do not confirm each other
    assert pick([296, 296.2, 301, 301, 301, 301], [3] * 6, [1.0, 1.1, 30, 60, 90, 100]) == (2, 6, True)
    # confirmation has to be recent
    assert pick([296, 301, 301, 301, 296], [3] * 5, [1, 30, 60, 90, 120]) == (1, 5, True)
    assert pick([305, 301, 301, 301], [3] * 4, [1, 30, 60, 90]) == (0, 4, False)          # warm values are not tested
    assert pick([296, 301], [3, 3], [1, 30]) == (0, 2, False)                            # too few to judge


def grid(folder, name, time, sst, q, night=1, x0=0, flags=None):
    shape = np.shape(sst)
    v = lambda a, t="f4": (("y", "x"), np.asarray(a, t))
    xr.Dataset({"sst": v(sst), "quality_level": v(q, "u1"), "sst_uncertainty": v(np.full(shape, 0.1 * time.day)),
                "satellite_zenith_angle": v(np.full(shape, 10.0)),
                "flags": v(np.where(np.asarray(q) == 0, FLAGS["no_data"], 0) if flags is None else flags, "u2")},
               {"y": np.arange(shape[0]), "x": x0 + np.arange(shape[1])},
               {"sensor": "NOAA-20", "time": time.isoformat(), "night": night}).to_netcdf(folder / f"{name}.nc")


def test_period_and_file(tmp_path):
    at = lambda days, hour=7: DAY - timedelta(days=days) + timedelta(hours=hour)
    grid(tmp_path, "today", at(0), [[300, NAN, NAN, NAN]], [[3, 0, 0, 0]])
    grid(tmp_path, "today_pm", at(0, 19), [[302, NAN, NAN, NAN]], [[3, 0, 0, 0]], night=0)
    grid(tmp_path, "first_day", at(7, 0), [[299, 299, NAN, NAN]], [[3, 3, 0, 0]])
    grid(tmp_path, "too_old", at(8, 23), [[290, 290, 290, NAN]], [[3, 3, 3, 0]])
    grid(tmp_path, "tomorrow", at(-1, 0), [[310, 310, 310, 310]], [[3, 3, 3, 3]])
    s = composite.scan(tmp_path, DAY, Options(use="all"))
    assert [x.path.stem for x in s] == ["today_pm", "today", "first_day"]
    d = composite.build(s, DAY)
    assert np.array_equal(d.sst.values, [[302, 299, NAN, NAN]], equal_nan=True)
    assert np.allclose(d.age.values[0, :2], [5, 192]) and d.scene.values.tolist() == [[0, 2, 65535, 65535]]
    assert np.allclose(d.sst_uncertainty.values[0, :2], [0.1, 0.1 * at(7).day]) and d.good_count.values.tolist() == [[3, 1, 0, 0]]
    night = composite.scan(tmp_path, DAY, Options())                     # night is the default
    assert [x.path.stem for x in night] == ["today", "first_day"]
    assert [x.path.stem for x in composite.scan(tmp_path, DAY, Options(use="day"))] == ["today_pm"]
    assert composite.build(night, DAY).sst.values[0, 0] == 300
    assert [x.path.stem for x in composite.scan(tmp_path, DAY, Options(days=1, use="all"))] == ["today_pm", "today"]


def test_result_does_not_depend_on_block_size(tmp_path):
    rng = np.random.default_rng(0)
    for k in range(6):
        grid(tmp_path, f"s{k}", DAY + timedelta(hours=7 - 20 * k), rng.normal(300, 1.5, (37, 11)), rng.integers(0, 4, (37, 11)))
    s = composite.scan(tmp_path, DAY, Options(use="all"))
    a, b = (composite.build(s, DAY, Options(rows=n)) for n in (5, 500))
    for v in ("sst", "age", "scene", "sst_uncertainty", "sst_spread", "good_count"):
        assert np.array_equal(a[v].values, b[v].values, equal_nan=a[v].dtype.kind == "f"), v


def test_surface(tmp_path):
    none, land = FLAGS["no_data"], FLAGS["land"]
    grid(tmp_path, "a", DAY, [[NAN] * 4], [[0] * 4], flags=[[land, land, none, FLAGS["cloud"]]])
    grid(tmp_path, "b", DAY + timedelta(hours=1), [[NAN] * 4], [[0] * 4], flags=[[land, 0, none, none]])
    d = composite.build(composite.scan(tmp_path, DAY, Options(use="all")), DAY)
    assert d.surface.values.tolist() == [[2, 1, 0, 1]] and not d.quality_level.values.any()


def test_other_grid_is_refused(tmp_path):
    grid(tmp_path, "a", DAY, [[300, 300]], [[3, 3]])
    grid(tmp_path, "b", DAY + timedelta(hours=1), [[300, 300]], [[3, 3]], x0=5)
    with pytest.raises(ValueError, match="different grid"):
        composite.build(composite.scan(tmp_path, DAY, Options(use="all")), DAY)
