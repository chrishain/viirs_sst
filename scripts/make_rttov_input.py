"""Build rttov_in.nc for a case."""
import sys
import xarray as xr
from viirs_sst import chain, cli

case = cli.load(cli.case_parser(__doc__).parse_args())
try:
    p = chain.make_input(case, case.scene())
except ValueError as e:
    sys.exit(str(e))
ds = xr.open_dataset(p)
print(p, dict(ds.sizes), f"{p.stat().st_size / 1e6:.0f} MB, water columns {int(ds.is_water.sum())}")
