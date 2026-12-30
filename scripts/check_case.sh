#!/bin/bash
# Whole chain for one case in Git Bash on Windows, with RTTOV in WSL: download, SST, ACSPO, channels, buoys.
#   bash scripts/check_case.sh config/case_gulf_20260627.yml
# Finished steps are skipped, so it can be rerun after an interruption. The log goes to the case folder.
cd "$(dirname "$0")/.." && . scripts/env.sh || exit 1
dir=$(python -c "import sys; from viirs_sst.case import Case; print(Case.load(sys.argv[1]).dir.as_posix())" "$1" | tr -d '\r')
[ -n "$dir" ] && mkdir -p "$dir" || exit 1
rttov() {
  MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash scripts/run_rttov_wsl.sh "$dir" > "$dir/rttov.log" 2>&1
  tr '\r' '\n' < "$dir/rttov.log" | grep -aE "PASS|FAIL|transmittance|wrote|rror"
  echo "RTTOV coefficient-limit warnings: $(grep -ac 'exceeds' "$dir/rttov.log")"
  [ -f "$dir/rttov_out.nc" ]
}
steps() {
  { [ -f "$dir/rttov_in.nc" ] || { python scripts/get_case.py "$1" && python scripts/make_rttov_input.py "$1"; }; } &&
  { [ -f "$dir/rttov_out.nc" ] || rttov; } &&
  { [ -f "$dir/sst_swath.nc" ] || python scripts/make_sst.py "$1"; } &&
  python scripts/compare_acspo.py "$1" &&
  python scripts/compare_channels.py "$1" &&
  python scripts/compare_buoys.py "$1"
}
if steps "$1" > "$dir/check.log" 2>&1; then echo "$dir done"; else echo "$dir FAILED"; tail -5 "$dir/check.log"; exit 1; fi
