# Plan: 375 m SST from VIIRS I5 over the HRRR domain

Status, 2026-12-30: Phases 0 to 3 done. RTTOV 14.1 runs in WSL on the same PC. Stage B, the M15/M16 humidity correction, is built and tested on thirteen NOAA-20 scenes against ACSPO and buoys. A warm offset remains in moist air; it has been traced to a mismatch between M15 and the other two channels, cause not yet settled. Items marked **[verify]** are not confirmed and have a check assigned to a phase.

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

Built in `src/viirs_sst/humidity.py`; run with `make_sst.py --correct`. RTTOV also simulates M15 and M16 for each column, at six humidities. Humidity in the troposphere is scaled by exp(g), and g is the value that makes M15 and M16 give the same SST:

1. Average clear M15 and M16 pixels over each 3 km HRRR column. "Probably clear" pixels count 5%, so they matter only where nothing better is near.
2. Compute D(g) = SST(M15) - SST(M16) at 61 values of g, interpolating RTTOV's own runs (within 0.02 K for I5), so nothing is linearised.
3. Average D over 15 km and minimise D^2/sigma_D^2 + g^2/0.2^2. With little evidence, g stays at 0 (the weather model).
4. Apply g to the I5 inversion. The remaining humidity uncertainty and the compensation of air temperature errors go into `sst_uncertainty`.

I5 is not used in the solution. g beyond +-0.5, or changing by more than 0.1 between columns, is flagged `humidity_suspect` and capped at quality 2. An optional `correction: {bt_bias_k: {M16: ..., I5: ...}}` in the case file removes a known channel bias; it is off, because the cause of the M15 mismatch is not settled.

M15/M16 noise is only 0.02-0.03 K at 300 K, so they constrain the correction well, while I5 still supplies the 375 m detail. There is precedent: Cornillon et al. (AGU 2014) combined M-band atmospheric correction with I-band radiances and reported quality similar to the M-band SST.

## 3. Inputs

| Need | Source | Notes |
|---|---|---|
| VIIRS, default | NASA Level-1B through earthaccess: `V??02IMG`, `V??03IMG`, `CLDMSK_L2_VIIRS_*` | Suomi NPP, NOAA-20, NOAA-21, whole missions. Earthdata login to download. 6-minute granules |
| VIIRS, alternative | NOAA SDR on AWS: `VIIRS-I5-SDR`, `VIIRS-IMG-GEO-TC`, `VIIRS-JRR-CloudMask` | NOAA-20 and NOAA-21; no login. Cloud mask only from September 2026. ~85 s granules; one is used per case, so a large box may be only partly covered |
| Cloud mask | NASA: 375 m for Suomi NPP and NOAA-20 (v2), 750 m for NOAA-21 (v1). NOAA: 750 m | |
| M15, M16 | `V??02MOD`, `V??03MOD` | Read by the I-band reader; used so far only in `scripts/compare_channels.py` |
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

**Getting the inversion terms.** pyrttov returns them directly: set `StoreEmisTerms` and read `EmisTermsTauSfc`, `EmisTermsRadUp` and `EmisTermsRadDown`. Each batch is run as is, with humidity raised 2%, with air temperature raised 0.2 K, and with tropospheric humidity scaled by exp(-0.9, -0.6, -0.3, 0.3, 0.6) for Stage B. No Jacobian run is needed.

**Which columns to run:** only those in the swath, over or within about 2 cells of water, at each cell's own view angle. Exclude view angles above about 60 degrees at first.

### Windows / Linux interface

`rttov_in.nc`, dimension `profile`:
`p_half, p, t, q, o3, tskin, t2m, q2m, u10, v10, satzen, lat, lon, hrrr_i, hrrr_j`, with satellite, HRRR cycle and unit metadata.

`rttov_out.nc`, dimensions `profile, channel`:
`tau, l_up, l_dn, emis, rad_clear, bt_clear`, the derivatives of `tau` (as optical depth), `l_up` and `l_dn` with respect to ln(humidity) and air temperature, and the band-correction coefficients. For Stage B, also `q_tau, q_l_up, q_l_dn` at each shifted humidity (`lnq_node`). Attributes record the coefficient file and options.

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
- `rttov_in.nc`: 50,689 columns, 63 layers. RTTOV has since read all four current cases.

**Phase 2 results**
- Simulated scene with a 6 K front: SST recovered within 0.01 K without noise; with noise, scatter matches the predicted uncertainty within 3%.
- Predicted humidity and temperature uncertainty matches perturbed retrievals within 10% at every pixel.
- Four real sensor/source combinations run end to end **with the surrogate, so their SST values mean nothing scientifically**: NOAA-20 (NASA and NOAA files), NOAA-21 and Suomi NPP.
- The same NOAA-20 scene from NASA and NOAA gives SST 0.05 K apart (median).
- NASA's 375 m cloud mask has false cloud on one detector row per scan for NOAA-20. It is corrected on reading; without that, 10% of good pixels were lost.

**Phase 3 results** (RTTOV 14.1, 54-level v13 predictors, IREMIS, in WSL)
- All driver checks pass for NOAA-20 (NASA and NOAA files), NOAA-21 and Suomi NPP. 1 and 8 threads give identical results. Each case takes under 5 s.
- SST minus HRRR skin temperature, good pixels: median +0.02 K (NOAA-20), +0.02 K (NOAA-21), +0.08 K (Suomi NPP); robust spread about 1.0 K. HRRR does not resolve the fronts, and it is not independent proof of accuracy.
- NOAA-21 minus NOAA-20, about 1 h apart: median +0.06 K, robust spread 0.43 K.
- Median predicted uncertainty 0.48 to 0.58 K.
- ISEM instead of IREMIS raises simulated I5 BT by 0.13 K on average (0.02 to 0.35 K), so the choice of emissivity model matters at the 0.1 K level.
- A few very dry columns in the March case fall below the humidity range of the coefficients, and RTTOV prints warnings for them.

**First ACSPO comparison** (NOAA-20, 2026-12-22 18:26 UTC, 593,213 pixels of 750 m clear in both; `scripts/compare_acspo.py`)
- Our SST minus ACSPO: median -0.19 K, robust spread 0.54 K. Expected offset for skin minus sub-skin is about -0.17 K. HRRR skin temperature minus ACSPO on the same pixels: -0.29 K, spread 0.87 K.
- The median hides a regional pattern. After the skin adjustment, the difference runs from -0.5 to -0.8 K where HRRR water vapour is below 12 mm to +0.4 to +0.7 K above 18 mm.
- Moist side: a 7 to 9% reduction of HRRR humidity would remove it, which is a plausible model error.
- Dry side: humidity would have to rise 22 to 65%, which is not plausible. I5 calibration at low temperature, emissivity, or ACSPO itself are open candidates. See the channel test below.
- Cloud screening: 37.5% of water pixels clear in both, 4.9% only in ours, 9.4% only in ACSPO.

**Channel test on the same scene** (439,636 pixels of 750 m; `scripts/compare_channels.py`). Median SST minus ACSPO, after the skin adjustment [K]:

| HRRR water vapour | I5 | M15 | M16 | M15+M16 solving for humidity | I5 with that humidity |
|---|---|---|---|---|---|
| below 8 mm | -0.83 | -0.57 | -0.90 | +0.14 | +0.14 |
| 10-12 mm | -0.54 | -0.34 | -0.59 | +0.11 | +0.10 |
| 15-18 mm | +0.22 | +0.31 | +0.20 | +0.52 | +0.50 |
| above 22 mm | +0.71 | +0.70 | +0.80 | +0.57 | +0.52 |
| all: median / robust spread | -0.01 / 0.55 | +0.13 / 0.44 | -0.05 / 0.59 | +0.46 / 0.23 | +0.43 / 0.27 |

- **I5 is not the cause.** M15 and M16 show the same pattern, and I5 agrees with them within about 0.05 K once all share one humidity.
- One humidity factor from M15 and M16 cuts the spread by half, which supports Stage B. It leaves an offset of about +0.45 K.
- That offset is sensitive to calibration: M16 reading 0.1 K higher would lower the result by about 0.24 K, so a 0.2 K relative M15/M16 bias (instrument or RTTOV) would explain all of it. Stage B must estimate this bias first.
- In dry air the fit asks for 30% or more extra humidity, which is not believable as a humidity error. A relative channel bias would produce the same signal.
- ACSPO also uses M15 and M16, so better agreement with it is partly built in. Buoys are the independent test.

**Buoy test on the same scene** (16 moorings and 3 drifters clear in both products, within 1 h and 1.5 km; `scripts/compare_buoys.py`). Median satellite minus buoy, with 0.17 K added to our skin SSTs, and standard deviation [K]:

| HRRR water vapour | Buoys | I5 | ACSPO | I5 with M15/M16 humidity |
|---|---|---|---|---|
| below 12 mm | 7 | -0.74 (0.36) | +0.05 (0.28) | +0.00 (0.18) |
| 12-16 mm | 10 | -0.06 (0.44) | +0.15 (0.25) | +0.26 (0.07), 8 buoys |
| 16 mm and above | 2 | +0.35 (0.33) | -0.27 (0.07) | +0.22 (0.01) |
| all | 19 | -0.21 (0.53) | +0.05 (0.27) | +0.16 (0.18), 17 buoys |

- **The cold bias in dry air is ours, not ACSPO's, on this scene.** (The June and July scenes below do not repeat it.) All 7 buoys there are warmer than our SST, by 0.2 to 1.3 K.
- The cause is still open. It is in all three channels, so I5 calibration alone cannot explain it. Candidates: HRRR humidity or air temperature over cold water, emissivity, or an error in our RTTOV inputs.
- The M15/M16 humidity adjustment brings I5 to a smaller spread than ACSPO's, using data independent of ACSPO, but reads about 0.2 K warm. Nothing has been tuned.
- Moist air is undecided: only 2 drifters. Most moorings are coastal, and all of this is one daytime scene.

**June and July 2026** (nine NOAA-20 daytime scenes, three each in the Atlantic, Gulf and off the West Coast; 66 buoy matches; `scripts/check_case.sh`, `scripts/pool_checks.py`). Median satellite minus buoy, +0.17 K added to our skin SSTs, and standard deviation [K]:

| Region | Matches | I5 | ACSPO | I5 with M15/M16 humidity |
|---|---|---|---|---|
| West Coast | 31 | +0.04 (0.32) | +0.50 (0.35) | +0.36 (0.37) |
| West Coast, below 16 mm, wind above 7 m/s | 8 | -0.12 (0.17) | +0.67 (0.39) | +0.25 (0.41) |
| all, vapour 30-60 mm | 14 | -0.35 (1.85) | -0.42 (1.07) | +0.50 (1.19) |
| all | 66 | -0.07 (0.99) | +0.19 (0.71) | +0.41 (0.83), 64 matches |

- **The dry-air cold bias is not general.** West Coast SST is again 0.6 to 1.2 K below ACSPO at 8-12 mm, but there the buoys agree with us, including in wind strong enough to rule out surface warming. An error common to all our RTTOV runs would show in both places, so the December bias more likely belongs to that scene's atmosphere (HRRR in cold offshore flow). Not yet tested.
- **I5 alone is not usable in moist air.** In the Gulf the spread against ACSPO is 1.4 to 3.5 K. The predicted uncertainty says so: 2.3 to 2.9 K there, 0.4 to 0.5 K off the West Coast. 83 to 99% of differences are within twice the prediction in all ten scenes.
- **The M15/M16 humidity adjustment cuts the Gulf spread to 0.4 to 0.7 K, but leaves it 0.8 to 1.2 K warm.** The offset grows with water vapour (about 0 to +1.1 K), so one fixed M15/M16 calibration bias does not describe it. It does not help on the West Coast.
- NASA's cloud mask with our quality 3 test rejects 12 to 35% of water pixels that ACSPO keeps.
- ACSPO for NOAA-21 was not found at PO.DAAC for the dates tried, so these checks use NOAA-20.
- Limits: daytime only, few buoys in moist air (9 in the Gulf), and many buoys near the coast.

**Why the humidity adjustment runs warm** (30,000 pixels from the ten scenes, RTTOV rerun at 17 humidities and with changed profiles; ACSPO as the reference, 66 buoys as an independent check). Nothing was tuned.
- **Straight-line humidity step:** the adjustment in `compare_channels.py` extrapolates linearly. Solving exactly lowers the offset by 0.15 to 0.25 K above 22 mm (Gulf-like air: +1.14 to +0.98 K). A real flaw, but a small part. If HRRR were 30% too dry in very moist air the linear step would fail by several kelvin, so Stage B must solve it exactly.
- **HRRR profile errors:** 1 K of air temperature gives at most 0.13 K. Vapour 10% higher only below 850 hPa makes the result colder. Vapour 30% higher only above 700 hPa gives +0.4 K at 40-48 mm, not enough on its own, and it would have to occur in every moist scene.
- **What is left:** once humidity makes M15 match ACSPO, M16 and I5 both read 0.2 to 0.3 K colder than RTTOV predicts over warm, moist water, and about 0 over cool West Coast water. A 0.1 K error in M16 moves the result by 0.2 to 0.4 K, more as vapour rises, which is why the offset grows.
- **Two causes fit:** (a) RTTOV absorbing about 6 to 7% too little in M16 and I5 relative to M15 (rms misfit 0.24 to 0.12 K), or (b) a relative calibration error of about 0.2 K (to 0.15 K). (a) fits somewhat better but this does not prove it, because warm water and moist air occur together.
- **Buoys:** exact solution +0.29 K overall and +0.77 K above 30 mm (12 buoys). With (a) +0.08 and -0.05 K; with (b) -0.12 and +0.10 K. They support a channel mismatch but cannot choose between causes.
- **February 2026 test, warm Gulf water under 5-17 mm of vapour** (7, 22 and 23 February): not decisive. The M16 leftover against ACSPO stays at -0.18 to -0.31 K over warm water, as (b) predicts (-0.19), where (a) predicts about -0.11. But in dry air a reference 0.3 K too cold shifts the leftover by 0.16 K, and on 23 February ACSPO was about that far below the buoys. With buoys alone for both the fit (59) and the test (31), February shows -0.09 K; (b) predicts -0.12 and (a) -0.06, both within the 90% range.
- **What the buoys suggest:** a leftover near -0.1 K at every vapour below 30 mm and -0.23 K above it (11 buoys), so perhaps some of each. More moist buoys would help more than more dry scenes.
- In the dry February scenes I5 alone is already good against 36 buoys (standard deviation 0.12 to 0.26 K by scene, medians -0.10 to -0.31 K).

**GFS against HRRR** (`--atmosphere gfs`; four NOAA-20 scenes, identical pixels). HRRR's grid, pressures and land mask are kept; temperature, humidity and wind come from GFS 0.25 degree fields. GFS columns reproduce GFS's own precipitable water to 0.4% in the median. Values are minus ACSPO as skin, median (robust spread) [K].

| Scene | I5, HRRR | I5, GFS | I5 adjusted, HRRR | I5 adjusted, GFS |
|---|---|---|---|---|
| Gulf Stream 22 Dec | -0.01 (0.55) | +0.07 (0.46) | +0.43 (0.27) | +0.37 (0.27) |
| Gulf 27 Jun | -0.18 (1.37) | +0.67 (1.03) | +0.99 (0.49) | +0.72 (0.34) |
| Gulf 7 Jul | -0.26 (1.95) | +0.77 (1.34) | +0.77 (0.39) | +0.61 (0.34) |
| West Coast 10 Jun | -0.34 (0.33) | -0.36 (0.29) | -0.24 (0.44) | -0.25 (0.40) |

- GFS has the smaller I5 spread in all four scenes, by 12 to 31%, but a warmer median in the moist ones. Smoothing HRRR to 25-100 km recovers only part of that (at most 5% of the spread on 7 July, 4 to 16% on 27 June), so it is not just that GFS is smoother.
- Total vapour differs by 5 to 10% rms between the models, in line with the 10% humidity error assumed. They share observations, so this is a lower limit.
- December cold bias in dry air: GFS is moister there (+17% at 5-8 mm) and reduces I5's bias from -0.83 to -0.61 K at 5-8 mm and from -0.54 to -0.50 K at 10-12 mm. At the seven buoys below 12 mm it changes nothing (-0.74 K with HRRR, -0.77 K with GFS). HRRR is not the main cause.
- The warm offset after the humidity adjustment remains with GFS, which supports a channel mismatch rather than HRRR as its cause.
- Four scenes, and only 8 usable buoys in the moist ones: not enough to replace HRRR as the default.

**Stage B results** (13 NOAA-20 scenes, HRRR, no tuning; `scripts/compare_correction.py`). Minus ACSPO as skin on identical pixels, median (robust spread) [K]:

| Vapour [mm] | Pixels | HRRR humidity | Corrected | Predicted 1 sigma | Within 2 sigma |
|---|---|---|---|---|---|
| 0-12 | 1,731,000 | -0.34 (0.46) | -0.06 (0.50) | 0.42 | 90% |
| 12-20 | 2,100,000 | -0.14 (0.42) | +0.20 (0.50) | 0.44 | 95% |
| 20-30 | 1,146,000 | -0.18 (0.48) | +0.36 (0.44) | 0.51 | 96% |
| 30-40 | 263,000 | -0.69 (1.67) | +0.75 (0.58) | 0.71 | 89% |
| 40-70 | 609,000 | +0.05 (2.06) | +0.78 (0.56) | 0.73 | 90% |

- **Buoys, the same 112:** -0.14 (standard deviation 0.75) before, +0.05 (0.66) after; ACSPO +0.12 (0.59). Below 12 mm (39): -0.26 (0.31) to -0.13 (0.21).
- **Fronts:** detail finer than 3 km in good pixels correlates 0.96 to 1.00 with the uncorrected SST. On 15 July (Atlantic) its size grows 37%, of which 24% is expected from the lower transmittance; the rest is unexplained. 10% of usable pixels there are flagged `humidity_suspect`, at most 1.4% elsewhere.
- **Not better everywhere:** in 0-20 mm air the spread against ACSPO does not improve, and on 30 July (West Coast) it grows from 0.42 to 0.61 K.
- **Remaining warm offset:** about +0.8 K against ACSPO above 30 mm. The 13 buoys there give +0.5 and +0.3 K with large scatter.
- **GFS as the starting point** gives similar corrected results (Gulf: +0.66 (0.39) and +0.53 (0.43) K), so the choice of weather model matters much less after the correction.
- **Averaging distance:** 6 to 40 km gives the same result at 106 buoys (0.67 to 0.68 K), so 15 km was kept.
- The Phase 5 target of 0.6 K in humid air is met for spread against ACSPO, but not shown with buoys, which are too few there.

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

## Regional composites (Gulf of Mexico test)

`process_region.py` puts every scene of a region on one fixed 375 m grid, with the humidity correction.
`make_composite.py` then gives each cell its newest good night SST from the target day and the 7 days before it.
Quality 2 is used only where a cell has no good value in the period. A value over 2 K below the cell's median is passed
over as probable cloud unless another pass within 36 hours agrees with it. Age, source scene, uncertainty, number of good
values and their spread are kept for every cell.

Test: 1 July 2026, 24 June to 1 July, Suomi NPP, NOAA-20 and NOAA-21 (118 granules, 101 with usable area, 81 GB, 70 minutes
of processing on the PC). HRRR ends near 24 N, so the southern Gulf is not covered.

Night only is the default because of the results below; `--use all` gives day and night.

| | Day and night | Night only (default) |
|---|---|---|
| Sea cells filled / with good values | 99.9% / 97.1% | 99.9% / 97.1% |
| Filled from the target day / the day before | 81% / 16% | 65% / 27% |
| Minus daily mean of 21 buoys, as skin: median (sd) | +0.66 K (1.03) | -0.27 K (0.77) |
| Cells above 309 K | 0.8% | 0.07% |

- Single scenes against buoys (316 matches, evenly clear spots only): median +0.07 K, robust sd 0.54 K. By satellite, night is -0.08 to +0.09 K
  and day is +0.24 to +0.32 K.
- The satellites agree within 0.15 K in the median. Single cells differ by 0.7 to 1.0 K (robust sd), which is mostly noise:
  moist air amplifies the I5 noise.
- Day minus night grows from +0.6 K at 5-7 m/s to +1.8 K below 2 m/s, as real surface warming does. But the hottest cells
  (over 308 K, 1.8% of the map) are 5-6 K above the night value, mostly at 45-57 degrees view angle in winds of 2-3 m/s. Warming
  alone does not explain that, so retrieval error adds to it. Open.
- NASA's 375 m cloud mask has no values at night. The 750 m mask is used there, and for NOAA-21.
