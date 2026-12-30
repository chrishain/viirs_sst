"""Retrieve SST for a case from rttov_out.nc, and write the swath and 375 m grid files."""
import sys
import numpy as np
import xarray as xr
from viirs_sst import cli, humidity, product, rt_interface as rt
from viirs_sst.grid import HRRR

p = cli.case_parser(__doc__)
p.add_argument("--correct", action="store_true", help="correct the humidity with M15 and M16; writes sst_corrected_*.nc")
p.add_argument("--surrogate", action="store_true", help="TESTING ONLY: use rttov_out_SURROGATE.nc")
args = p.parse_args()
case = cli.load(args)
tag = "_SURROGATE" if args.surrogate else ""
path = case.dir / f"rttov_out{tag}.nc"
if not path.exists():
    sys.exit(f"{path} not found; run RTTOV on rttov_in.nc first (linux/run_rttov.py)")
out = xr.open_dataset(path).load()
problems = rt.check_output(out, xr.open_dataset(case.dir / "rttov_in.nc").load())
if problems:
    sys.exit("rttov_out rejected: " + "; ".join(problems))
if (out.attrs.get("rt_model") == "SURROGATE") != args.surrogate:
    sys.exit("file name and rt_model disagree; surrogate terms must not be used for real SST")

scene, land = case.scene(), None
if scene.water_type is None:                     # aws has no 375 m land mask: fall back to HRRR's
    h = xr.open_dataset(case.hrrr_path(case.hrrr_times(scene.time)[0])).land.load()
    i, j = HRRR.ij(scene.lon, scene.lat)
    i = np.clip(np.rint(np.nan_to_num(i, nan=0)) - int(h.i[0]), 0, h.sizes["i"] - 1).astype(int)
    j = np.clip(np.rint(np.nan_to_num(j, nan=0)) - int(h.j[0]), 0, h.sizes["j"] - 1).astype(int)
    land = h.values[j, i] > 0.5
c = case.cfg
if args.correct:
    opt = humidity.Options(**(c.get("correction") or {}))
    sol = humidity.solve(out, *humidity.clear_mband(scene, case.mband(scene), c["max_satzen"]), opt)
    w = out.is_water.values == 1
    print("humidity correction over water, 5/50/95%:", *(f"{100 * np.expm1(x):+.0f}%" for x in np.percentile(sol["lnq"][w], [5, 50, 95])),
          f" weight of M15/M16: median {np.median(sol['weight'][w]):.2f}")
    out = humidity.apply(out, sol)
    out.attrs["humidity"] = f"{c['atmosphere']} corrected with M15 and M16, {opt}"
    scene.bt = scene.bt - np.float32(opt.bt_bias_k.get("I5", 0.0))
    tag = "_corrected" + tag
sw = product.swath(scene, out, c["max_satzen"], c.get("mask"), c.get("errors"), land)
i0, i1, j0, j1 = case.hrrr_box(pad=0)
gr = product.to_grid(sw, (i0 * 8, i1 * 8, j0 * 8, j1 * 8))
print(product.write(sw, case.dir / f"sst{tag}_swath.nc"))
print(product.write(gr, case.dir / f"sst{tag}_grid375m.nc"))
good = sw.quality_level.values == 3
print(f"{case.sensor.name} {scene.time:%Y-%m-%d %H:%M} UTC, {scene.cloud_source}: {good.sum():,} good pixels")
if good.any():
    print("SST 5/50/95%:", np.percentile(sw.sst.values[good], [5, 50, 95]).round(2),
          " median uncertainty:", round(float(np.median(sw.sst_uncertainty.values[good])), 2), "K")
