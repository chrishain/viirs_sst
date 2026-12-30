"""Build rttov_in.nc for a case."""
import sys
from viirs_sst import cli, rt_interface as rt

case = cli.load(cli.case_parser(__doc__).parse_args())
scene, c, sel = case.scene(), case.cfg, case.selection()
ds = rt.make_input(case.atmosphere(scene.time), vars(scene), c["max_satzen"], c["water_buffer_cells"], c["co2_ppmv"])
ds.attrs |= {"case": c["name"], "sensor": sel["sensor"], "source": sel["source"], "overpass": sel["start"],
             "box_time": scene.time.isoformat(), "granule": sel["files"]["img"]}
problems = rt.check_input(ds)
if problems:
    sys.exit("refusing to write: " + "; ".join(problems))
p = rt.write(ds, case.dir / "rttov_in.nc")
print(p, dict(ds.sizes), f"{p.stat().st_size / 1e6:.0f} MB, water columns {int(ds.is_water.sum())}")
