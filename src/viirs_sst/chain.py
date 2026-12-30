"""The steps from downloaded files to SST for one case, used by the scripts and by region processing."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import binary_dilation

from . import humidity, product, rt_interface as rt
from .grid import HRRR
from .masking import WATER_TYPES

ROOT = Path(__file__).resolve().parents[2]
WSL = "Ubuntu-24.04"


def near_clear_water(scene, hrrr, cells=3):
    """HRRR cells within a few cells of a clear or probably clear water pixel."""
    ok = (scene.cloud <= 1) & np.isfinite(scene.bt) & np.isin(scene.water_type, WATER_TYPES)
    fi, fj = HRRR.ij(scene.lon[ok], scene.lat[ok])
    i, j = np.rint(fi).astype(int) - int(hrrr.i[0]), np.rint(fj).astype(int) - int(hrrr.j[0])
    here = np.zeros(hrrr.land.shape, bool)
    k = (i >= 0) & (i < here.shape[1]) & (j >= 0) & (j < here.shape[0])
    here[j[k], i[k]] = True
    return binary_dilation(here, np.ones((3, 3), bool), iterations=cells) if here.any() else here


def make_input(case, scene, skip_cloudy=False):
    """Write rttov_in.nc and return its path. skip_cloudy leaves out columns with no clear pixel nearby."""
    c, sel, air = case.cfg, case.selection(), case.atmosphere(scene.time)
    ds = rt.make_input(air, vars(scene), c["max_satzen"], c["water_buffer_cells"], c["co2_ppmv"],
                       near_clear_water(scene, air) if skip_cloudy else None)
    ds.attrs |= {"case": c["name"], "sensor": sel["sensor"], "source": sel["source"], "overpass": sel["start"],
                 "box_time": scene.time.isoformat(), "granule": sel["files"]["img"]}
    problems = rt.check_input(ds)
    if problems:
        raise ValueError("refusing to write: " + "; ".join(problems))
    return rt.write(ds, case.dir / "rttov_in.nc")


def run_rttov(case):
    """Run scripts/run_rttov_wsl.sh on the case, through WSL on Windows. The log goes to rttov.log."""
    cmd = ["bash", "scripts/run_rttov_wsl.sh", case.dir.as_posix()]
    if sys.platform == "win32":
        cmd = ["wsl.exe", "-d", os.environ.get("VIIRS_SST_WSL", WSL), "--", *cmd]
    with open(case.dir / "rttov.log", "wb") as log:
        code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    if code or not (case.dir / "rttov_out.nc").exists():
        raise RuntimeError(f"RTTOV failed; see {case.dir / 'rttov.log'}")


def hrrr_land(case, scene):
    """HRRR's land mask at the pixels, for sources that have no 375 m mask."""
    h = xr.open_dataset(case.hrrr_path(case.hrrr_times(scene.time)[0])).land.load()
    i, j = HRRR.ij(scene.lon, scene.lat)
    i = np.clip(np.rint(np.nan_to_num(i, nan=0)) - int(h.i[0]), 0, h.sizes["i"] - 1).astype(int)
    j = np.clip(np.rint(np.nan_to_num(j, nan=0)) - int(h.j[0]), 0, h.sizes["j"] - 1).astype(int)
    return h.values[j, i] > 0.5


def retrieve(case, scene, correct=False, surrogate=False):
    """Swath SST dataset from rttov_out.nc, and a line of text about the humidity correction."""
    path = case.dir / f"rttov_out{'_SURROGATE' if surrogate else ''}.nc"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run RTTOV on rttov_in.nc first (linux/run_rttov.py)")
    out = xr.open_dataset(path).load()
    problems = rt.check_output(out, xr.open_dataset(case.dir / "rttov_in.nc").load())
    if problems:
        raise ValueError("rttov_out rejected: " + "; ".join(problems))
    if (out.attrs.get("rt_model") == "SURROGATE") != surrogate:
        raise ValueError("file name and rt_model disagree; surrogate terms must not be used for real SST")
    c, text = case.cfg, ""
    land = hrrr_land(case, scene) if scene.water_type is None else None
    if correct:
        opt = humidity.Options(**(c.get("correction") or {}))
        sol = humidity.solve(out, *humidity.clear_mband(scene, case.mband(scene), c["max_satzen"]), opt)
        w = out.is_water.values == 1
        text = ("humidity correction over water, 5/50/95%: "
                + " ".join(f"{100 * np.expm1(x):+.0f}%" for x in np.percentile(sol["lnq"][w], [5, 50, 95]))
                + f"  weight of M15/M16: median {np.median(sol['weight'][w]):.2f}")
        out = humidity.apply(out, sol)
        out.attrs["humidity"] = f"{c.get('atmosphere', 'hrrr')} corrected with M15 and M16, {opt}"
        scene.bt = scene.bt - np.float32(opt.bt_bias_k.get("I5", 0.0))
    return product.swath(scene, out, c["max_satzen"], c.get("mask"), c.get("errors"), land), text


def grid_window(case):
    """(i0, i1, j0, j1) of the case box on the 375 m grid."""
    return tuple(8 * k for k in case.hrrr_box(pad=0))
