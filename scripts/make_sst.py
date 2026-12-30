"""Retrieve SST for a case from rttov_out.nc, and write the swath and 375 m grid files."""
import sys
import numpy as np
from viirs_sst import chain, cli, product

p = cli.case_parser(__doc__)
p.add_argument("--correct", action="store_true", help="correct the humidity with M15 and M16; writes sst_corrected_*.nc")
p.add_argument("--surrogate", action="store_true", help="TESTING ONLY: use rttov_out_SURROGATE.nc")
args = p.parse_args()
case = cli.load(args)
tag = ("_corrected" if args.correct else "") + ("_SURROGATE" if args.surrogate else "")
scene = case.scene()
try:
    sw, text = chain.retrieve(case, scene, args.correct, args.surrogate)
except (FileNotFoundError, ValueError) as e:
    sys.exit(str(e))
if text:
    print(text)
gr = product.to_grid(sw, chain.grid_window(case))
print(product.write(sw, case.dir / f"sst{tag}_swath.nc"))
print(product.write(gr, case.dir / f"sst{tag}_grid375m.nc"))
good = sw.quality_level.values == 3
print(f"{case.sensor.name} {scene.time:%Y-%m-%d %H:%M} UTC, {scene.cloud_source}: {good.sum():,} good pixels")
if good.any():
    print("SST 5/50/95%:", np.percentile(sw.sst.values[good], [5, 50, 95]).round(2),
          " median uncertainty:", round(float(np.median(sw.sst_uncertainty.values[good])), 2), "K")
