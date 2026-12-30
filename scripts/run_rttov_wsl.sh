#!/bin/bash
# Run RTTOV inside WSL (or any Linux with RTTOV in $RTTOV) for one case folder, from the project folder:
#   wsl.exe -d Ubuntu-24.04 -- bash scripts/run_rttov_wsl.sh data/gulfstream_20261222/n20_earthaccess [driver options]
# RTTOV with OpenMP crashes on large batches unless the stack limits are raised.
set -e
cd "$(dirname "$0")/.."
RTTOV="${RTTOV:-/opt/rttov14}"; dir="$1"; shift
case "$(basename "$dir")" in
  n20_*) tag=noaa_20 ;; n21_*) tag=noaa_21 ;; snpp_*) tag=jpss_0 ;;
  *) echo "cannot tell the sensor from the folder name: $dir"; exit 1 ;;
esac
export PYTHONPATH=src OMP_STACKSIZE=200M
ulimit -s "$(ulimit -H -s)"
python3 linux/run_rttov.py "$dir/rttov_in.nc" "$dir/rttov_out.nc" --wrapper "$RTTOV/wrapper" --threads "$(nproc)" \
  --coef "$RTTOV/rtcoef_rttov14/rttov13pred54L/rtcoef_${tag}_viirs_o3co2.dat" "$@"
