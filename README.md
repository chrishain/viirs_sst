# VIIRS I5 375 m SST

Design and phases: [PLAN.md](PLAN.md). Everything except the RTTOV run itself has been tested. The RTTOV driver has
only been tested against an imitation of pyrttov.

## Setup

    mamba env create -f environment.yml      # Windows or Linux
    source scripts/env.sh                    # Windows Git Bash; set VIIRS_SST_ENV if installed elsewhere
    # on Linux: conda activate viirs_sst; export PYTHONPATH=src

NASA downloads need a free Earthdata account. Run `earthaccess.login(persist=True)` once in Python, or set
`EARTHDATA_TOKEN`. Searching needs no account.

## Choosing the sensor

    python scripts/find_overpasses.py 2026-12-22T16:30 2026-12-22T19:30 --box -79 -66 31 41.5
    python scripts/find_overpasses.py 2026-03-14T16:30 2026-03-14T19:30 --box -79 -66 31 41.5 --sensor snpp n21

Set `sensor` (`snpp`, `n20`, `n21`) and `source` (`earthaccess`, `aws`) in the case file, or override them with
`--sensor` and `--source` on any command below. The best overpass in the case's `window` is chosen for that sensor;
`granule` in the case file pins a particular one. Results go to `data/<case>/<sensor>_<source>/`.

`earthaccess` has all three sensors for their whole missions. `aws` has NOAA-20 and NOAA-21 only, needs no login, and has
cloud masks only from September 2026.

## Running a case

    C=config/case_gulfstream_20261222.yml
    python scripts/get_case.py $C --sensor n20      # VIIRS (about 700 MB) and HRRR
    python scripts/make_rttov_input.py $C --sensor n20

On Linux, with RTTOV v14 and its Python wrapper built (try `--limit 1000` first):

    python linux/run_rttov.py rttov_in.nc rttov_out.nc \
        --coef <RTTOV>/rtcoef_rttov14/rttov13pred54L/<rtcoef file for the sensor> \
        --wrapper <RTTOV>/wrapper --threads 8

It prints PASS or FAIL for each check and writes nothing if one fails. Copy `rttov_out.nc` next to `rttov_in.nc`, then:

    python scripts/make_sst.py $C --sensor n20      # sst_swath.nc and sst_grid375m.nc

Use pixels with `quality_level` 3; 2 is usable with care (near cloud or land, or strongly variable, which includes
fronts).

## Looking at a case

    python scripts/plot_case.py $C                                  # brightness temperature only, until SST exists
    python scripts/plot_case.py $C --zoom -75.5 -73.5 35.5 37.2     # full 375 m detail
    python scripts/plot_case.py $C --surrogate                      # the testing-only SST

Draws raw I5 brightness temperature and SST on one color scale, SST minus BT, and quality level. `--range MIN MAX` fixes
the color limits so cases can be compared. PNGs are written to the case folder.

## Testing without RTTOV

    python scripts/run_surrogate.py $C
    python scripts/make_sst.py $C --surrogate
    python -m pytest -q tests

The surrogate is a rough absorption model. Its files are named `*_SURROGATE*` and **must not be used as SST**.

## Choosing cases

`scripts/scan_clear_days.py` shortlists days from HRRR cloud cover; `scripts/rank_overpasses.py` then ranks them with the
VIIRS cloud mask (NOAA files, so September 2026 onward). Do not rely on the first alone: HRRR called one scene 89% clear
that VIIRS showed to be 66% cloudy.
