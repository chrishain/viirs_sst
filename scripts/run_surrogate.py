"""TESTING ONLY: write rttov_out_SURROGATE.nc from the built-in stand-in instead of RTTOV."""
import xarray as xr
from viirs_sst import cli, rt_interface as rt, surrogate

case = cli.load(cli.case_parser(__doc__).parse_args())
ds_in = xr.open_dataset(case.dir / "rttov_in.nc").load()
out = surrogate.run(ds_in, ("I5",))
problems = rt.check_output(out, ds_in)
print(rt.write(out, case.dir / "rttov_out_SURROGATE.nc"), problems or "checks passed")
