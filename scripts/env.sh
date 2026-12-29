# Source from Git Bash on Windows: puts the conda environment (and its DLLs) on PATH.
# Set VIIRS_SST_ENV first if the environment is not in the default Miniforge location.
E="${VIIRS_SST_ENV:-$HOME/miniforge3/envs/viirs_sst}"
export PATH="$E:$E/Library/bin:$E/Scripts:$PATH" PYTHONPATH=src
