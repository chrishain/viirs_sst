# Plan: 375 m SST from VIIRS I5 over the HRRR domain

Status, 2026-12-29: Phases 0 to 2 done on Windows. The Phase 3 driver is written but has not been run with RTTOV. Items marked **[verify]** are not confirmed and have a check assigned to a phase.

## 1. Summary

- **Retrieval:** invert the I5 radiance for skin temperature, using atmospheric terms RTTOV computes from HRRR profiles.
- **Scale split:** run RTTOV on the 3 km HRRR columns, then interpolate its terms to the 375 m pixels. The atmosphere comes from HRRR at 3 km; the 375 m detail comes only from I5.
- **Main risk:** water vapour. I5 is a single window channel, so HRRR humidity errors go directly into SST. In humid air (Gulf, summer Atlantic) this can exceed 1 K.
- **Mitigation:** Stage A is the pure I5 + HRRR retrieval. Stage B adds M15/M16 to the same RTTOV call to correct HRRR water vapour at coarse scale.
- **Platform split:** everything except the RTTOV call runs and is tested on Windows. RTTOV sits behind a NetCDF file interface and runs on Linux.

## 2. Retrieval

Clear-sky I5 radiance over water:

    L_obs = tau * [ e * B(Ts) + (1 - e) * L_dn ] + L_up

Solved directly for skin temperature:

    B(Ts) = { (L_obs - L_up) / tau - (1 - e) * L_dn } / e

`tau`, `L_up`, `L_dn` and `e` come from RTTOV at the actual view angle. No SST first guess enters the equation. HRRR skin temperature is used only as RTTOV's nominal surface input and for gross-error checks.

**Uncertainty per pixel**, summed in quadrature: noise / (e*tau), HRRR humidity and temperature error (from RTTOV runs with perturbed profiles, evaluated at the retrieved SST), emissivity, and calibration.

**Consistency detail:** RTTOV and the VIIRS SDR may use slightly different band-averaged Planck conversions. Convert observed brightness temperature to radiance with the RTTOV coefficient file's own band correction, so both sides of the equation match.

### Expected error

Single-layer toy model, 877.64 cm-1, e = 0.985. These are for sizing only; RTTOV will replace them in Phase 3.

| Case (SST, transmittance) | Noise, 1 pixel | Optical depth +10% | Air temp +1 K | Emissivity -0.005 | Calibration 0.1 K |
|---|---|---|---|---|---|
| Cold, dry (283 K, 0.82) | 0.16 K | +0.13 K | -0.21 K | +0.27 K | 0.12 K |
| Moderate (293 K, 0.61) | 0.20 K | +0.48 K | -0.61 K | +0.23 K | 0.16 K |
| Warm, humid (301 K, 0.30) | 0.38 K | +1.50 K | -2.15 K | +0.15 K | 0.31 K |

- Noise assumes NOAA-21's 0.35 K at 210 K, converted at constant radiance noise. That is about 0.12 K at 295 K before atmospheric amplification, and probably a lower bound.
- A 10% vapour error can change optical depth by more than 10%, because continuum absorption grows faster than linearly.
- **Implication:** expect good fronts and gradients everywhere, but good absolute SST only in dry to moderate air until Stage B works. Single-pixel features weaker than a few tenths of a kelvin are not reliable.

### Stage B: water vapour correction

RTTOV also simulates M15 and M16 for each column. In windows of about 10-25 km, solve for a humidity scale factor `g` that makes I5, M15 and M16 give one consistent SST. Smooth `g`, constrain it towards 1, and apply it to the I5 inversion.

M15/M16 noise is only 0.02-0.03 K at 300 K, so they constrain the correction well, while I5 still supplies the 375 m detail. There is precedent: Cornillon et al. (AGU 2014) combined M-band atmospheric correction with I-band radiances and reported quality similar to the M-band SST.

## 3. Inputs

| Need | Source | Notes |
|---|---|---|
| VIIRS, default | NASA Level-1B through earthaccess: `V??02IMG`, `V??03IMG`, `CLDMSK_L2_VIIRS_*` | Suomi NPP, NOAA-20, NOAA-21, whole missions. Earthdata login to download. 6-minute granules |
| VIIRS, alternative | NOAA SDR on AWS: `VIIRS-I5-SDR`, `VIIRS-IMG-GEO-TC`, `VIIRS-JRR-CloudMask` | NOAA-20 and NOAA-21; no login. Cloud mask only from September 2026. ~85 s granules; one is used per case, so a large box may be only partly covered |
| Cloud mask | NASA: 375 m for Suomi NPP and NOAA-20 (v2), 750 m for NOAA-21 (v1). NOAA: 750 m | |
| M15, M16 | `V??02MOD`, `V??03MOD` | Stage B; reader not written yet |
| Atmosphere | HRRR `wrfnat` f00, `noaa-hrrr-bdp-pds` | 50 hybrid levels: PRES, TMP, SPFH. Also surface PRES, TMP, LAND, ICEC, 2 m T/q, 10 m wind |
| Water mask | `land_water_mask` in the NASA geolocation file | 375 m. The NOAA files have none, so HRRR's 3 km mask is used there and the pixels are flagged |
| Benchmark SST | ACSPO L2P v2.80, NOAA-20/21 (PO.DAAC) | 750 m; comparison only, never an input |
| Truth | Quality-controlled buoys (e.g. NOAA iQuam) | |

- **Satellites:** the user chooses `snpp`, `n20` or `n21`. Suomi NPP data ended on 2 November 2026, so it is for archive cases only.
- **HRRR files:** use native levels rather than `wrfprs`. They resolve the moist boundary layer and follow the surface. Download only the needed fields by byte range from the `.idx` files.
- **HRRR future:** RRFS became operational in late 2026. NWS material says HRRR continues for now, with retirement tied to a later upgrade and no date found. Keep the model reader separate so RRFS can be swapped in.

## 4. RTTOV setup (Linux)

Target **v14.1**. Its profile interface differs from v13 in ways that affect the design:

| Item | Setting |
|---|---|
| Coefficients | 54-level v13-predictor files. Listed as `rtcoef_noaa_xx_viirs_o3co2.dat` and `rtcoef_noaa_21_viirs_7gas.dat`. **[verify]** the exact NOAA-20 name |
| Channels | I5 = **21**, M15 = **20**, M16 = **22** in the 22-channel numbering. Confirm with `rttov_coef_info.exe` |
| Pressure | `p_half(1:nlevels)`, top to surface. The last half-level **is** the surface; there is no separate surface pressure |
| T, q | On the `nlevels-1` full levels. Pass HRRR PRES as `p` |
| Humidity units | `gas_units = 1` (kg/kg moist air), which matches HRRR SPFH |
| Interpolator | Enabled; mode 4 (default) or 5 |
| Emissivity | `calc_emis` true, IREMIS (default). Run ISEM as a sensitivity test |
| Surface | `surftype` sea; 10 m wind and skin T from HRRR |

**Building the profiles**
1. Reverse HRRR's order (its level 1 is nearest the surface).
2. Set the bottom half-level to HRRR surface pressure, and interior half-levels midway in log-pressure between full levels.
3. Add climatological layers above the HRRR top, and climatological ozone. Use a current CO2 value.

**Getting the inversion terms.** pyrttov returns them directly: set `StoreEmisTerms` and read `EmisTermsTauSfc`, `EmisTermsRadUp` and `EmisTermsRadDown`. Each batch is run three times: as is, with humidity raised 2%, and with air temperature raised 0.2 K. No Jacobian run is needed.

**Which columns to run:** only those in the swath, over or within about 2 cells of water, at each cell's own view angle. Exclude view angles above about 60 degrees at first.

### Windows / Linux interface

`rttov_in.nc`, dimension `profile`:
`p_half, p, t, q, o3, tskin, t2m, q2m, u10, v10, satzen, lat, lon, hrrr_i, hrrr_j`, with satellite, HRRR cycle and unit metadata.

`rttov_out.nc`, dimensions `profile, channel`:
`tau, l_up, l_dn, emis, rad_clear, bt_clear`, the derivatives of `tau` (as optical depth), `l_up` and `l_dn` with respect to ln(humidity) and air temperature, and the band-correction coefficients. Attributes record the coefficient file and options.

On Windows, a **surrogate** (simple absorption model) writes the same `rttov_out.nc`. All downstream code can then be tested without RTTOV. Surrogate output is labelled so it cannot be mistaken for a real retrieval.

## 5. Processing chain

1. **Find data:** granules crossing the HRRR domain, and the two HRRR analyses bracketing the overpass.
2. **Read I5:** apply scale factors, fill values and quality flags. Treat bow-tie-deleted pixels as missing.
3. **Collocate:** HRRR columns to the overpass time (linear) and swath.
4. **RTTOV:** write input, run, read output.
5. **Interpolate terms to pixels:** bilinear from water-valid columns only, so land profiles do not leak in at coasts.
6. **Mask:** cloud mask, then I5 local variability, gross difference from HRRR skin temperature, land and a coastal buffer. Not done yet: visible/NIR tests by day, I4-I5 by night, and sea ice.
7. **Invert** for SST and uncertainty; assign quality levels.
8. **Grid:** keep the swath product as primary, and also map to a 375 m grid.

**Output grid:** 3 km / 8 is exactly 375 m, so nest the grid inside HRRR's Lambert grid: 14392 x 8472, about 122 million cells. Write chunked, compressed NetCDF or Zarr and process in tiles. Real pixel size grows to about 800 m at swath edge, so store view angle and do not imply 375 m resolution there.

**Traps to test for**
- HRRR's projection uses a spherical earth (R = 6371229 m). Use VIIRS latitude/longitude directly on it, without a datum shift.
- Cloud masks can flag strong ocean fronts as cloud. Inspect Gulf Stream cases before tightening the 375 m tests.
- Striping between I5 detectors shows up in SST gradients. Measure it before deciding on destriping.
- The retrieval gives **skin** temperature. Buoys measure at depth: roughly 0.17 K warmer at night with moderate wind, and more variable in daytime warming.

## 6. Phases

| Phase | Where | Work | Done when |
|---|---|---|---|
| 0. Setup | Windows | Conda environment, repository, config, one test case downloaded | One granule set and HRRR subset read correctly |
| 1. Inputs | Windows | Readers, HRRR profile builder, `rttov_in.nc` writer | Pressures monotonic; column water vapour matches HRRR PWAT within about 2%; projection matches HRRR lat/lon |
| 2. Retrieval | Windows | Surrogate, interpolation, inversion, masks, gridding | Simulated scene with known SST recovered within 0.01 K without noise, and within predicted uncertainty with noise |
| 3. RTTOV | **Linux** | Install checks, driver, real terms | Checks below pass |
| 4. Stage A | Both | 4-6 real cases, bias analysis | Error against ACSPO and buoys reported by water vapour and view angle |
| 5. Stage B | Both | M15/M16 humidity correction | Humid-case error clearly reduced, with fronts unchanged |
| 6. Production | Linux | Batch runs, monitoring, multi-pass composites | Unattended runs over a multi-week period |

**Phase 3 checks (yours to run)**
1. RTTOV's own test suite passes; coefficient file shows I5 at channel 21.
2. **Closure:** rebuilding clear-sky radiance from `tau, l_up, l_dn, emis` matches RTTOV's radiance within 0.01 K. This catches sign, unit and definition errors, and is the most important test.
3. **Round trip:** inverting RTTOV's own simulated BT returns the input skin temperature within 0.01 K.
4. Physical sense: transmittance falls with humidity and view angle.
5. Observed minus simulated I5 BT over clear ocean is within a few kelvin, with no pattern following HRRR grid cells.
6. Time per million profiles, to size production.

**Test cases:** Gulf Stream front in winter (dry, strong gradients); Gulf of Mexico in summer (humid worst case); California upwelling (low cloud, cool water); Great Lakes (fresh water, coasts); one day/night pair.

**Phase 0-1 results** (NOAA-20, 2026-12-22 18:26 UTC, Gulf Stream, 80% of box water clear by VIIRS mask)
- Pressures monotonic in every column. Column water vapour within 2% of HRRR PWAT everywhere, median within 0.5%.
- HRRR grid matches ecCodes coordinates to far better than 1 m.
- 2x2 I-band pixels nest in M-band pixels to within 20 m, so the 750 m cloud mask maps on directly.
- I5 and the HRRR coastline line up best at zero shift, so registration is good to within one 3 km cell.
- `rttov_in.nc`: 50,689 columns, 63 layers. Not yet read by RTTOV.

**Phase 2 results**
- Simulated scene with a 6 K front: SST recovered within 0.01 K without noise; with noise, scatter matches the predicted uncertainty within 3%.
- Predicted humidity and temperature uncertainty matches perturbed retrievals within 10% at every pixel.
- Four real sensor/source combinations run end to end **with the surrogate, so their SST values mean nothing scientifically**: NOAA-20 (NASA and NOAA files), NOAA-21 and Suomi NPP.
- The same NOAA-20 scene from NASA and NOAA gives SST 0.05 K apart (median).
- NASA's 375 m cloud mask has false cloud on one detector row per scan for NOAA-20. It is corrected on reading; without that, 10% of good pixels were lost.

## 7. Validation

- **Matchups:** clear pixels within about 1 km and 30-60 minutes of a buoy; night first.
- **Metrics:** median bias, robust standard deviation, and whether predicted uncertainty matches actual error. Break down by water vapour, view angle, day/night and satellite.
- **Against ACSPO:** average to 750 m and compare. Also compare spectra and gradients at 375 m to show whether I5 adds real detail or only noise.
- **Initial targets, to revise after Phase 4:** robust SD of 0.5 K or better in dry/moderate air for Stage A, and 0.6 K or better in humid air for Stage B.
- **Bias correction:** only after the physics is checked, small, and fitted on data separate from the validation set.

## 8. Proposed code layout

    config/            domain, thresholds, paths
    src/viirs_sst/
      sensors.py       what differs between satellites
      sources.py       find, download and read from either archive
      io_nasa.py       NASA Level-1B through earthaccess
      io_viirs.py      NOAA SDR on AWS
      io_hrrr.py       byte-range download, GRIB decoding
      profiles.py      HRRR columns to RTTOV v14 layers
      rt_interface.py  NetCDF schema and checks
      surrogate.py     stand-in for RTTOV, testing only
      collocate.py     HRRR terms to pixels
      retrieval.py     inversion and uncertainty
      masking.py       flags and quality levels
      grid.py          HRRR and 375 m grids
      product.py       swath and gridded output
    linux/run_rttov.py RTTOV driver; no other module imports RTTOV
    tests/

## 9. Decisions needed

1. **RTTOV version:** assumed v14.1. If you have v13, the profile builder and driver change.
2. **Archive or near real time:** assumed archive cases first, designed to allow near real time later.
3. **Use of M15/M16:** assumed acceptable as a Stage B correction. If the product must be I5-only, expect weak absolute accuracy in humid regions.
4. **Great Lakes and other inland water:** assumed in scope.

## 10. Sources

- RTTOV v14 interface changes: https://nwp-saf.eumetsat.int/site/download/documentation/rtm/docs_rttov14/rttov14_user_interface_changes.pdf
- RTTOV v14.1 release note: https://nwp-saf.eumetsat.int/site/download/documentation/rtm/docs_rttov14/NWPSAF_ReleaseNote_RTTOV14.1.pdf
- RTTOV coefficients: https://nwp-saf.eumetsat.int/site/software/rttov/download/coefficients/coefficient-download/
- NOAA-21 VIIRS channels in RTTOV: https://nwp-saf.eumetsat.int/downloads/rtcoef_info/visir_srf/rtcoef_noaa_21_viirs_srf.html
- VIIRS noise table: https://www.star.nesdis.noaa.gov/JPSS/documents/AMM/N21/NOAA-21_VIIRS_Validated_Readme.pdf
- 375 m SST precedent: https://agu.confex.com/agu/fm14/webprogram/Paper4205.html
- Suomi NPP end of data: https://www.earthdata.nasa.gov/data/alerts-outages/suomi-npp-observations-cease-november-2-2026
- RRFS/HRRR Q&A: https://www.weather.gov/media/wrn/calendar/RRFS_REF-Webinar&RegistrationFormQANotes.pdf
- ACSPO NOAA-21 L2P: https://podaac.jpl.nasa.gov/dataset/N21-VIIRS-L2P-ACSPO-v2.80
