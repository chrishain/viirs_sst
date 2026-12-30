# VIIRS I5 375 m SST

Design and phases: [PLAN.md](PLAN.md). The whole chain, including RTTOV 14.1, has been run for all three
sensors. Thirteen NOAA-20 scenes have been compared with NOAA's ACSPO SST and
buoys (see PLAN.md). I5 alone works in dry to moderate air; in moist air (above about 30 mm of water vapour) errors of
several K are normal unless the M15/M16 humidity correction is used (`make_sst.py --correct`). Corrected SST still runs warm in moist
air, by about 0.8 K against ACSPO. Check `sst_uncertainty`.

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

On this PC RTTOV is in WSL, and one command runs it in place:

    wsl.exe -d Ubuntu-24.04 -- bash scripts/run_rttov_wsl.sh data/gulfstream_20261222/n20_earthaccess

In Git Bash, put `MSYS_NO_PATHCONV=1` before it. On another Linux machine with RTTOV v14 and its Python wrapper built
(try `--limit 1000` first):

    python linux/run_rttov.py rttov_in.nc rttov_out.nc \
        --coef <RTTOV>/rtcoef_rttov14/rttov13pred54L/<rtcoef file for the sensor> \
        --wrapper <RTTOV>/wrapper --threads 8

It prints PASS or FAIL for each check and writes nothing if one fails. Copy `rttov_out.nc` next to `rttov_in.nc`, then:

    python scripts/make_sst.py $C --sensor n20      # sst_swath.nc and sst_grid375m.nc

    python scripts/make_sst.py $C --sensor n20 --correct      # sst_corrected_swath.nc and sst_corrected_grid375m.nc

`--correct` adjusts the weather model's humidity until M15 and M16 give the same SST, then uses it for I5 (NASA source only; downloads
about 235 MB once). Use it for moist air, where the uncorrected SST can be several K out. `humidity_correction` in the file is the
change in ln(humidity). `rttov_out.nc` files made before the correction existed must be remade with RTTOV.

Use pixels with `quality_level` 3; 2 is usable with care (near cloud or land, or strongly variable, which includes
fronts).

## Looking at a case

    python scripts/plot_case.py $C                                  # brightness temperature only, until SST exists
    python scripts/plot_case.py $C --zoom -75.5 -73.5 35.5 37.2     # full 375 m detail
    python scripts/plot_case.py $C --corrected                      # SST with the humidity correction
    python scripts/plot_case.py $C --surrogate                      # the testing-only SST

Draws raw I5 brightness temperature and SST on one color scale, SST minus BT, and quality level. `--range MIN MAX` fixes
the color limits so cases can be compared. PNGs are written to the case folder.

## Comparing with ACSPO

    python scripts/compare_acspo.py $C --sensor n20

Downloads NOAA's 750 m SST for the same overpass (about 50 MB, Earthdata login), prints statistics by water vapour, view
angle, temperature and wind, and writes `acspo_match.nc` and `plot_acspo.png` to the case folder.

`python scripts/compare_channels.py $C --sensor n20` then repeats the retrieval with M15 and M16 (about 260 MB more), to
show whether a difference belongs to I5 or to the atmosphere.

`python scripts/compare_buoys.py $C --sensor n20` checks both products against NDBC moorings (recent reports or the monthly archive)
and iQuam drifters. The iQuam file is about 450 MB a month; the script says where to put it.

`bash scripts/check_case.sh $C` runs everything for one case (Git Bash, RTTOV in WSL), and
`python scripts/pool_checks.py 'data/*_20260[67]*/n20_earthaccess'` combines cases. Add `--atmosphere gfs` to use GFS
temperature and humidity instead of HRRR's (results go to a `..._gfs` folder); `scripts/compare_atmospheres.py` then
compares the two on the same pixels. `scripts/compare_correction.py 'data/*/n20_earthaccess'` compares SST with and without the
humidity correction. `scripts/rank_acspo.py` finds clear days
for any archived date.

## Testing without RTTOV

    python scripts/run_surrogate.py $C
    python scripts/make_sst.py $C --surrogate
    python -m pytest -q tests

The surrogate is a rough absorption model. Its files are named `*_SURROGATE*` and **must not be used as SST**.

## Choosing cases

`scripts/scan_clear_days.py` shortlists days from HRRR cloud cover; `scripts/rank_overpasses.py` then ranks them with the
VIIRS cloud mask (NOAA files, so September 2026 onward). Do not rely on the first alone: HRRR called one scene 89% clear
that VIIRS showed to be 66% cloudy.

## Composites of a region

```
python scripts/process_region.py config/region_gulf.yml --start 2026-06-24 --end 2026-07-01   # every scene; can be stopped and rerun
python scripts/make_composite.py config/region_gulf.yml --date 2026-07-01                     # newest good night value of the last 8 days
python scripts/plot_composite.py data/gulf/composite/gulf_20260701_8d_night.nc
python scripts/check_composite.py config/region_gulf.yml --date 2026-07-01                    # against buoys and between satellites
```

Only night passes are used by default, as daytime values carry surface warming and larger errors; `--use all` (or `day`)
on `make_composite.py` changes that. `--days` and `--sensors` change the period and satellites.
A scene takes about 35 s and 0.7 GB of disk; one job needs up to 5 GB of memory. On Windows RTTOV runs through WSL
(`VIIRS_SST_WSL` names the distribution). Rules and results are in `PLAN.md`.
