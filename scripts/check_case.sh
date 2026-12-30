#!/bin/bash
# Whole chain for one case in Git Bash on Windows, with RTTOV in WSL: download, SST, ACSPO, channels, buoys, corrected SST.
#   bash scripts/check_case.sh config/case_gulf_20260627.yml [--atmosphere gfs]
# Finished steps are skipped, so it can be rerun after an interruption. The log goes to the case folder.
cd "$(dirname "$0")/.." && . scripts/env.sh || exit 1
dir=$(python -c "import sys; from viirs_sst import cli; print(cli.load(cli.case_parser('').parse_args()).dir.as_posix())" "$@" | tr -d '\r')
[ -n "$dir" ] && mkdir -p "$dir" || exit 1
rttov() {
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash scripts/run_rttov_wsl.sh "$dir" > "$dir/rttov.log" 2>&1
  tr '\r' '\n' < "$dir/rttov.log" | grep -aE "PASS|FAIL|transmittance|wrote|rror"
  echo "RTTOV coefficient-limit warnings: $(grep -ac 'exceeds' "$dir/rttov.log")"
  [ -f "$dir/rttov_out.nc" ]
}
steps() {
  { [ -f "$dir/rttov_in.nc" ] || { python scripts/get_case.py "$@" && python scripts/make_rttov_input.py "$@"; }; } &&
  { [ -f "$dir/rttov_out.nc" ] || rttov; } &&
  { [ -f "$dir/sst_swath.nc" ] || python scripts/make_sst.py "$@"; } &&
  python scripts/compare_acspo.py "$@" &&
  python scripts/compare_channels.py "$@" &&
  python scripts/compare_buoys.py "$@" &&
  { [ -f "$dir/sst_corrected_swath.nc" ] || python scripts/make_sst.py "$@" --correct; } &&
  python scripts/compare_acspo.py "$@" --sst sst_corrected_swath.nc &&
  python scripts/compare_buoys.py "$@" --sst sst_corrected_swath.nc
}
if steps "$@" > "$dir/check.log" 2>&1; then echo "$dir done"; else echo "$dir FAILED"; tail -5 "$dir/check.log"; exit 1; fi
