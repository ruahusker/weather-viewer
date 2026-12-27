# FART wind and moisture consistency study · 27 December 2026 UTC

## Question and boundaries

Can reconciling measured wind and water vapor in a shared three-dimensional atmosphere at issue time help FART place and sustain later echoes? The owner approved this private test after the [echo lifetime comparison](fart-echo-lifetime-20261227.md#decision-on-reserved-weather--1831-utc) failed. Keep r29 science on r29a through the decision. Routine learning continues. No other forecasts, analyses, forecast-assisted products or model-derived retrievals enter this study. Do not fit to an HRRR comparison.

r29 already includes the three-hour NeuralQG evolution in part of its twelve-member core, layer consistency checks and terrain-aware corrections. It directly applies a local Doppler increment to winds at 925, 850 and 700 hPa through F06. The historical control must receive that same treatment on the available scans. Radar and microwave archives have independent clocks. Do not convert a missing report or a below-ground level to a dry observation, calm wind or clear radar cell. Keep the below-ground display fill out of all calculations.

## Design fixed before fitting

- The [input list](fart-analysis-inputs-20261227.json) has SHA-256 `4336cd5bf8ec914774945c91cbeae69f0096c456448d7d86b1ab02dd1088da1a`. It fixes the site selection and 672 launches. Train on 240 in 2023–24. Develop on 144 in 2025. Confirm once on 288 in 2026, in 48 separate weather periods. The 2026 issue dates are separate from the three earlier dedicated ATMS studies. Some valid times can overlap past verification studies of other methods. Do not present the archive as globally untouched. The original weather networks were trained on historical stations. Evidence for a change comes from the independent year.
- Issue at 02, 06, 10, 14, 18 and 22 UTC. The surface reports cover the preceding hour. A sounding enters two hours after its nominal time. Use the 88-site sounding catalog for forecast anchors. Score exact mandatory levels at the 77 sites in the public domain, using the common valid mask. Do not feed observation errors measured after launch back to earlier times.
- Use the five calibrated 183 GHz channels 18–22 on NOAA-20 and NOAA-21, their measured geolocation, angle and quality flags. Require both files to be available at least 20 minutes before issue and the acquisition within the previous eight hours. Preserve instrument identity, hashes, measured scan times and release times. No external retrievals.
- The 4,480 requested Level II volumes are a rotating subset across 54 sites close to soundings. Use only horizontal wind estimated by FART from radial velocity, accounting for folding and rejecting poor angle coverage. Require the complete volume inside the last 20 minutes and at least three minutes before issue. Old 2023–25 objects include AWS archive migration dates. Simulate historical latency there. For the 2026 decision also require server publication by issue. Archive misses receive zero weight. Store compact fitted profiles with source identity and quality. Do not retain the raw volumes.
- Compare the frozen historical r29 forecast, a version with independent observation weighting, and a joint version in which changing the wind affects the movement and vertical exchange of moisture. Include ablations for sensor support, particularly a geometry-only satellite control. Check that calculations observe temporal order, pressure, terrain, unit conversions and vapor bounds. Prescribe common forecast support and true east/north winds. The experiment is a correction to FART's atmosphere, with no separate forecast system.
- Use 925, 850, 700 and 500 hPa relative humidity MAE (percentage points) and horizontal vector RMSE (m/s) at later balloon times. Vector squared error is the sum of squared component errors. The first balloon occurs at F02, F06 or F10. Subsequent flights sample F14–58 at four-hour spacing pooled across issue hours. Report early and late separately. Show levels, regions, moist versus dry air and paired confidence intervals by weather period. Repeated forecasts of the same balloon must remain together.
- For an atmospheric benefit, require late improvement versus r29 in at least one of these two measures with a 95% paired interval wholly below zero and no point loss greater than 0.1 pp humidity or 0.05 m/s wind in the other. Require the same safeguards for the early pooled checks. Report both measures against the weighting-only control. Do not credit coupling for a gain already explained by independent weighting. Verify raw case counts, effect sizes, and behavior where sensors disagree before considering publication.
- For reflectivity use the unchanged r29 generator and common initial random state. Evaluate F13–60 on paired, preselected three-hour radar sequences. Keep the [existing late thresholds and timing rules](fart-echo-lifetime-20261227.md#release-criteria), including the owner's maximum of three additional false echoes per 1,000 radar-clear cells. An improvement in humidity alone cannot authorize a reflectivity change. No promotion on a failed safety check. No search over 2026 outcomes. Require a full private replay, availability and runtime checks before any release.

## Where the experiment runs

Code lives in `scripts/fart_analysis`. Use `WX_PLAINS_DOMAIN=conus` and `WX_PLAINS_EXTENDED=1` for every process. Vibe private files live in `data/performance/fart-moisture-20261227/analysis-20261227`. On the M5 use `~/plains-m5/research/fart-moisture-20261227/results/analysis-20261227`. The larger inference and weather calculations run on the M5. Its private `modules` directory holds h5py 3.16.0 and the Py-ART 2.2.1 decoder. The shared training environment was not changed. The earlier Doppler ring archive in `radar` is distinct from the selected profiles in `velocity`. Only the latter are study winds. Existing 2023–25 JPSS files are read in place under `results/orbits/data`. The 2026 acquisition writes only to `swaths`.

## Forecast reproduction

At 18:46 the M5 evaluated a four-issue batch of all 61 core leads in 0.240 seconds per launch after warmup. Two end-to-end spot checks against the CPU publication blend had mean absolute differences below .00023 across each output tensor in native units, maximum .040905 on a station dew point in °F and .020508 on upper-air height in meters. This is the raw network pass, which excludes rendering, ingestion and the analysis test itself. The first check caught a station ordering assumption before the history run. Halo stations are last in r29 forecast order. Only the earlier surface prediction used to compute station differences is permuted back to the observation catalog. The forecast projector continues to use its native order. The separate 84-hour continuation ran on the 224 affected launches including all 96 in 2026.

## Radar comparison fixed before fitting

All 672 r29 station forecasts and 3-hourly analysis backgrounds were reconstructed on M5. The unaltered mesh has 4,672 nodes on every twentieth native cell (60 km) and a separate set of exact 3 km pixels at the 77 in-domain balloon sites. A station check found zero wind, dew point or temperature difference between the F00 station forecast and measured inputs wherever those reports existed on the sample checked.

The [new radar cases](fart-analysis-radar-20261227.json) have SHA-256 `84ee02a963b0f4cc0e4e3f505c7addd75c15a38f5f9cebde6331a541087efa1c`. The M1 selected two three-hour windows per 2026 issue, one within F13–35 and one within F36–60. Every forecast hour occurs. Selection excludes 2,522 previous outcome hours and keeps at least 320 km from prior sites within six hours. Every window uses eight separated sites. The 576 windows at 106 sites request 12,280 distinct scans and 13,824 paired maps. Do not substitute missing opportunities. The M1 collects measurements separately from forecast computation.

The owner requested HRRR parity as the long-range goal. After sealing the FART decision, run a separate scoring-only comparison on the same UTC initialization, valid time, radar footprints and observed cells. Explicitly identify the overlap and sample size by horizon. Keep the outside forecasts and comparison scores out of the analysis, candidate choice, training and live code. A product is not validated by matching coverage or improving the appearance of the map.

## Atmospheric analysis · 19:11 UTC

1. The [wind and moisture fit](../scripts/fart_analysis/increments.py) uses an additional 80 historical launches at 00/12 UTC in 2023–24 for its sensor response. FART can see only the **previous** balloon at those times. Use the delayed coincident balloon as a label. The corresponding 48 cases in 2025 check the starting atmosphere before measuring forecast skill. The [launch errors](fart-analysis-launch-20261227.json) show the largest improvements above 700 hPa. At 500 hPa, r29 humidity MAE was 16.905 pp, the location and geometry control got 16.422, and measured microwave brightness got 13.383. At 850 hPa the same three were 12.793, 12.758 and 12.802. These estimates precede direct radar wind adjustments.
2. ASOS departures compare against a three-hour FART forecast verifying at issue. The starting package uses 655 ASOS locations in a broader 1,205-site forecast catalog. Each eligible balloon departure uses a two-hour FART forecast verifying at its actual nominal time. Estimate movement since then using the measured and expected wind. Downweight distance, elevation mismatch, age, disagreement among neighbors and isolated extremes. Use two components of horizontal wind in m/s. Apply the same FART Level II velocity estimator to both arms. Compare the published Doppler algorithm and gains at the verification pixels with the trial combination.
3. The [transport](../scripts/fart_analysis/transport.py) uses true east and north components, projection derivatives, pressure thickness down to actual terrain and a column-mean constraint on the vertically redistributed air. Integrate divergence upward, retain convergence in individual layers and close relative mass flux at the top. Carry specific humidity departures for one hour at a time. Take the difference between transported total and background humidity. Limit saturation, mask hidden levels, and let corrections age out. This is a hydrostatic pressure-coordinate perturbation about FART, with prescribed thermal evolution and no explicit cloud dynamics. Do not infer that clipping excess moisture predicts surface rainfall or that the semi-Lagrangian interpolation conserves every gram.
4. The unscaled joint calculation reacted too strongly to small wind changes in the historical training set. [Fit separate strengths](../scripts/fart_analysis/weights.py) by height and age using only the 240 original 2023–24 issues. The measurement and geometry controls use the same wind. Both have independent and wind-coupled moisture paths. The original increments matched all 240 replays byte for byte after adding the second geometry control. Removed only duplicate prototype arrays on the M5. Launch coefficient SHA-256 `ea8a46e3e7ffb83daa61144020f931bb8f0ca426a4824b163916f92ccec57c2a`. Reproduced transport weight SHA-256 `e16dc219d87c945e4af8449d7faf6eb709c3f14ea3ae04434b6eaf10c04b3d79`.

### Development results

[2025 verification](fart-analysis-development-20261227.json) uses paired measurements in 24 independent date groups, resampled 8,000 times. These data guide development only. Numbers are smaller for a better forecast.

| Error at visible sounding levels | Pairs | r29 | Independent weighting | Geometry only | Joint | Joint change versus r29, 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| F02/06/10 humidity MAE, pp | 34,131 | 14.121 | 13.457 | 13.818 | 13.446 | −.675 [−.777, −.574] |
| F14–58 humidity MAE, pp | 136,280 | 16.831 | 16.707 | 16.786 | 16.707 | −.124 [−.149, −.099] |
| F02/06/10 vector RMSE, m/s | 34,137 | 5.525 | 5.463 | 5.463 | 5.463 | −.062 [−.076, −.048] |
| F14–58 vector RMSE, m/s | 136,331 | 7.903 | 7.899 | 7.899 | 7.899 | −.0043 [−.0062, −.0022] |

Most of the gain came from observation weighting. The added coupling changed late humidity MAE by +.00056 pp versus independent transport. Late humidity improved .291 pp at 500 hPa and .154 pp at 700 hPa. Changes at 925 and 850 hPa were uncertain. The next test measures whether the improved columns provide actionable rainfall information using parcel cooling, vertical moisture supply and evaporation. Measure radar skill directly.

The [NOAA product schedule](https://www.nco.ncep.noaa.gov/pmb/products/hrrr/) gives a maximum of 4,584 like-for-like forecast maps for reporting after the FART decision. The study samples 06/18 UTC extended cycles and 02/10/14/22 UTC short cycles. Compare F49–60 only with radar and r29. Read the [handoff](FART-HANDOFF.md) for the separation of scoring from research inputs.

## First three radar tests

At 19:29 UTC the following were private development results on the M5. All comparisons here use FART forecasts and measured radar. Results from the small overlapping sample must not be spliced into the previous scores. No scientific change was released.

1. [Parcel supply](../scripts/fart_analysis/supply.py) estimates horizontal vapor transport, pressure-weighted convergence, slope lift, adiabatic cooling, condensation limited by latent heat, and the drying capacity of lower air. The 42 added inputs are diagnostic estimates. Five observed-atmosphere pressure levels above terrain contribute. No lower-level map extrapolation enters the forecast.
2. [Controlled fit](../scripts/fart_analysis/supply_net.py) used the M5 GPU, three matched seeds per method and 14 epochs on 9,253 forecasts from 2020–24. The control receives zeros for the 42 terms. Both see the same surface, pressure columns, local precipitation and one-hour paths. In 8,230 development forecasts from 2025 (339 valid hours, shared across leads), 20 dBZ Brier score on the radar-covered grid changed from .036232 to .036317 at F13–35 and .038567 to .038553 at F36–60. Lower is better. The pooled score went from .037633 to .037659. This gives no reason to ship the extra predictors on their own.
3. [Matched launch](../scripts/fart_analysis/column_replay.py) uses the operational r29 weather networks, a common six-hour noise initialization driven by the FART 700 hPa winds, and a second set of above-terrain pressure columns with the joint increments. At F13–60 r29's direct Doppler correction has expired. [Generator comparison](../scripts/fart_analysis/rain_fields.py) keeps the seed and the trained generator constant. The diagnostic wet run lets radar fractions forecast by the two new nets raise precipitation occurrence and rate. This tests the upper extent that could develop. It has no strong-core or area protections and is ineligible for deployment.

| Overlapping 2025 forecasts at 20 dBZ | 33 km FSS | CSI | Detection | False fraction | False per 1,000 clear |
|---|---:|---:|---:|---:|---:|
| F13–35 r29 | .141279 | .045331 | 6.87% | 88.24% | 18.061 |
| F13–35 joint columns | .141166 | .045279 | 6.86% | 88.26% | 18.074 |
| F13–35 wet diagnostic | .174183 | .061804 | 15.24% | 90.58% | 51.369 |
| F36–60 r29 | .053986 | .016935 | 1.88% | 85.53% | 4.280 |
| F36–60 joint columns | .053987 | .016937 | 1.88% | 85.53% | 4.282 |
| F36–60 wet diagnostic | .175992 | .055860 | 11.74% | 90.37% | 42.367 |

These 1,279 two-hour paths compare 2,558 maps on only 319 distinct site and verification pairs. Group by individual lead here. The extreme sensitivity of the tail to a handful of forecasts is why we are collecting the [larger development set](../scripts/fart_analysis/expanded.py). The wet run added 38.09 false cells per 1,000 clear at late hours, far above the allowed three. Do not adopt it. The direct correction to humidity and wind barely affected the existing generator. RH and vertical motion only enter its narrow transition.

### Reproduction and status

On the M5, use the private Python environment and the variables in the handoff. Set `J=results/analysis-20261227` and `PYTHONPATH="$J/modules:results/lifetime/national/modules:."`. The private ARM Py-ART decoder is loaded by `winds.initialize` in the additional 2025 radar workers. An initial test tried to import optional netCDF support. The corrected worker loads just the same pinned Level II decoder. No changes to the operational environment.

```bash
"$P" -m scripts.fart_analysis.supply "$J" --workers 5
"$P" -m scripts.fart_analysis.supply_net "$J"
"$P" -m scripts.fart_analysis.column_replay "$J" --year 2025 --workers 6
"$P" -m scripts.fart_analysis.rain_fields "$J" --year 2025
"$P" -m scripts.fart_analysis.expanded "$J" radar --workers 3
"$P" -m scripts.fart_analysis.expanded "$J" model --workers 5
```

Archive identities under `$J` on the M5

| File | SHA-256 |
|---|---|
| `supply/scores.json` | `ac64e2e480b3a59aeb9c2883e668ee136aef31ae6e8ca582d45f7a78ee735c11` |
| `columns/2025/receipt.json` | `668318f401095d64332143276759cb8efcf5e17c9cbbaaef0f44e022014877b4` |
| `rain/2025/receipt.json` | `5e96ddc5a19aba8edc9cf7729afe9783fbf7af85f4b12ff0c704416d5febd76d` |
| `extended-dev/plan.json` | `f54bc418d67d1dd6e69c7579ea76d47a32090d47086a93e57a4661f2c571a646` |

`$J/study_pcal.py` generated `table-dev.npz` on the M5 using `metrics.Match` on the fixed measured coverage. Use `metrics.scores` on the saved totals. The larger experiment selects 3,888 three-hour forecast sequences in 2025, sharing 3,888 requested observations among launches. Its files live under `extended-dev`. The M1 holds the separate 12,280-scan 2026 request. Do not mix these directories or treat a missing scan as a clear sky.

Next, try a separate forecast of the broad rain band from the raw station and sounding histories. Use it to ask whether areas supported by both the incoming environment and the evolving FART profile can grow echoes with much fewer false starts. Check both one- and two-hour clearing on moving systems. The owner requested a decision around 22 UTC with a verification window through 23 UTC. An independent score against HRRR is for reporting after the selection is locked.

## M1 resolution and physics timings

The owner proposed letting a coarser physical calculation locate rain bands and using FART ML for the 3 km detail. Time the complete national physics grid separately from forecast creation, ingestion and rendering. All probes are private and run at reduced process priority alongside M1 radar verification. No production settings changed.

The [initial cost check](../scripts/fart_analysis/scale_test.py) operated on historical FART issue 482254 with five prepared air states. The existing six-level wind and water departure transport took .51 s for 12 hours at 30 km, 2.07 s at 15 km. With geometry, weather projection, encoding and one parcel diagnostic, the two repetitions were 1.38 and 1.34 s at 30 km and 4.85 and 4.83 s at 15 km. Initial weight loading took another .46 s. Peak process RSS was 1.22 GiB.

The [full timing pass](../scripts/fart_analysis/national_cost.py) uses FART issue 482186 and hourly fields interpolated from the forecast at three-hour intervals. Starting from the preliminary FART prediction avoids importing any external initial or lateral forecasts. The [balance calculation](../scripts/fart_analysis/balance.py) has eight levels above local terrain where available, a column mass adjustment, vapor convergence, lift, latent heat and an advected condensate diagnostic. It is a constrained correction around FART. A full numerical weather model would need its own initial and boundary solution. A standard [WRF real-data boundary setup](https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/dynamics/lat_bdy_conditions.html) uses external fields. No such fields or packages were used.

**Reject the first pressure adjustment.** With a 135 km length scale and zero adjustment to outer fluxes, residual mass imbalance was near zero by construction. The 95th percentile of the absolute pressure tendency correction at launch exceeded 25 hPa/h. The algorithm could absorb far too much error into pressure. The first national run took 13.79 s for 15 km, 37.86 s for 9 km. Treat these strictly as cost tests. Archive the failed version before changing the boundary treatment or penalty. Private files on the M1 are under `results/analysis-20261227/cost/m1-482186-*-60.json`. Raw provisional gridding scratch is removed on completion.

### Second pressure adjustment and cost

The first solver is preserved in commit `ee50687`. The revised projection uses open outer faces and puts a much higher cost on changing FART’s pressure tendency. Its characteristic length is 4,500 km from a nominal 750 hPa column, a 2 m/s wind adjustment and a 1.2 hPa/h pressure tendency adjustment. The [implementation](../scripts/fart_analysis/balance.py) SHA-256 is `7e3307d941891ba03d7ad0b2e56ee5e9250961a05ca2c5f1dddf02bf64314147`. It solves a weighted continuity equation on the entire rectangular grid with nearest background at the outer domain mask, using the sine basis for a staggered mesh. It feeds the adjusted pressure tendency and vertical mass exchange into cloud source and moisture flux diagnostics. It leaves the site’s pressure values alone. All tests here are on the same preliminary FART forecast, excluding its production cost, radar download, transfers, high-resolution neural synthesis, verification and rendering.

| Mesh | Atmospheric columns | Preparation | Physics | Total incl. weight load | Peak process RSS | Temporary file |
|---|---:|---:|---:|---:|---:|---:|
| 15 km | 74,733 | 7.81 s | 5.46 s | 13.69 s | .99 GiB | .27 GiB |
| 9 km | 207,488 | 21.29 s | 16.06 s | 37.77 s | 1.60 GiB | .75 GiB |
| 6 km | 466,870 | 47.36 s | 37.83 s | 85.61 s | 2.88 GiB | 1.68 GiB |

Times are individual trials on the M1 Pro with one compute thread and the radar collector running concurrently. Its 16 GiB memory is shared. RSS includes resident mapped files. Peak values are for the process, which ran the resolutions successively. Across F00–60 the maximum hourly 95th percentile was .210 hPa/h for the pressure tendency change and 2.04 m/s for the wind change. These are plausible magnitudes in this case. Their accuracy still requires verification. The diagnosed parcel water reaching the lower column was zero at the 99th percentile in all 61 hours. Do not turn this diagnostic directly into radar. FART's smoothed atmosphere rarely reaches saturation. The network can use continuous evidence of lifting and proximity to saturation.

On the M1 use the same research working directory as the other comparisons, `P=.venv/bin/python`, `J=results/analysis-20261227`. The M5 driver at `$J/drivers/2025/482186.npz` was copied to the same private path on the M1 through Vibe. The M1 scripts ran under nice 9. These commands use temporary scratch only. Avoid overwriting an earlier timing receipt by using a new tag.

```bash
"$P" -m scripts.fart_analysis.scale_test results "$J/scale-m1.json"
"$P" -m scripts.fart_analysis.national_cost "$J" --km 15 9 6 --tag open
"$P" -m scripts.fart_analysis.national_cost "$J" --km 3 --tag open
```

The owner requested 3 km as well. This version periodically closes its file mapping between strips to limit memory. Compare all four grids while holding physical smoothing distances and paired weather constant. [National sampling](../scripts/fart_analysis/resolution.py) records the 2025 scores' inputs separately from the M1 benchmark. The 15 km calculation covers 11,664 forecasts, including repeated radar cases. Later scoring must keep verification times grouped.

## Independent broad rain bands

[Observation packing](../scripts/fart_analysis/band_data.py) on M5 uses 2014–24 for learning. The 31,792 historical launches come from an archive of 102,527,499 surface present-weather reports and 60,994,378 gauge reports meeting the monthly completeness screen. These are raw data counts, not unique weather systems or the number scored. Use the measurements in a station’s own 120 km cell for supervision. Estimate the broader risk in twenty three-hour periods through F60. [Network](../scripts/fart_analysis/band_net.py) inputs include observed surface data at launch and 3, 6 and 12 hours earlier, the last two balloon profiles with a two-hour lag, time and location. It uses no radar or other forecast system. In 2025 the first M5 seed improved the Brier score of present weather compared with a pooled constant frequency by 20.01% at F13–36 and 10.96% at F37–60. For measurable gauge precipitation the corresponding skill was 13.91% and 5.95%. These scores are preliminary, measured against a simple frequency and do not establish an improvement in reflectivity. First score SHA-256 `ebfd484c74932fa44458328b07a8b1d3a2464f0ae0a5c60c1c8c05264e274c7f`. The other matched seeds are for the ensemble. [Inference](../scripts/fart_analysis/band_issue.py) uses raw observations only.

### Atmospheric confirmation lock

The M5 acquired 96 direct microwave archives. The 2026 inputs met the 20-minute receipt margin in 899,204 of 1,345,536 cell and launch combinations. The complete 2023–26 Doppler request yielded 4,296 usable volumes, 46,421 fitted wind levels, 184 misses and zero transport failures. At 19:48:09 UTC all 288 confirmation humidity and wind runs were sealed. The 2026 [atmospheric report](../scripts/fart_analysis/air_report.py) uses `hourly/inventory-2026.json` SHA-256 `26faa9a68b576bf3b605497b468d1f3bdebbd5511ced2f2c290ff7b538293edb` with the previously fixed gain, same score criteria, unchanged weekly and issue groupings and code at commit `2a55c06`. Verify this lock before opening the corresponding balloon outcomes. The radar test is still separate and unopened.

### Calendar guard and correction before any atmospheric scores

The initial 2026 balloon join read the observations but stopped before computing a comparison. The guard correctly rejected overlapping weather. February 28 and March 1 are adjacent. Four other month boundaries have three days between their last and first launches. F58 after a late launch can reach into the third subsequent day. The revised resampling joins those five pairs, producing 43 blocks containing all 48 launch dates. It asserts that every repeated valid flight has exactly one block. The 2025 dates still yield the same 24 blocks. The forecast hashes, cases, scores, thresholds and resampling seed are unchanged. This change is isolated to the sounding comparison. It does not open or change the radar outcomes or their paired-week rule.

### Independent atmospheric scores and 3 km result

The 2026 [balloon report](../scripts/fart_analysis/air_report.py) SHA-256 `41b7b24f806369f3c74d301d5397b02d4b6de8e710a636f95cae52f11e138304` passed its atmospheric test. The 43 date groups keep repeated flights together. Counts below are forecast and level matches, many on the same balloon.

| Metric | Matched | r29 | Independent weighting | Coupled | Coupled minus r29, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Relative humidity MAE in points, F02–10 | 60,809 | 14.8299 | 14.0775 | 14.0719 | −.7580 [−.8372, −.6821] |
| Relative humidity MAE in points, F14–58 | 243,805 | 17.1183 | 16.9901 | 16.9905 | −.1278 [−.1507, −.1063] |
| Wind vector RMSE in m/s, F02–10 | 60,809 | 5.5683 | 5.4962 | 5.4962 | −.0721 [−.0891, −.0560] |
| Wind vector RMSE in m/s, F14–58 | 243,850 | 7.3999 | 7.3976 | 7.3976 | −.0023 [−.0039, −.0008] |

Independent weighting accounts for essentially all the benefit. The late wind gain is practically tiny. At 925 hPa the change was actually +.00168 m/s [.00051, .00286]. The largest late humidity gain came at 500 hPa (−.321 points). Consider the weighting separately for upper-air fields, subject to complete product, runtime and consistency tests. The coupled version adds no demonstrated late benefit. Leave public maps unchanged.

The 3 km M1 run completed at 19:56:24 UTC, using the same January 3 2025 02 UTC FART launch and pressure fix. It took 414.48 s including 193.18 s for converting forecast stations to the national grid and 220.90 s for the physics through F60. Peak RSS was 3.69 GiB. A 6.72 GiB temporary file was released. The [cost report](../scripts/fart_analysis/national_cost.py) on Vibe and M1 is `cost/open-482186-3-60.json` SHA-256 `0a48755c4ba3a42f7f02408b948ceeeea4e165724fb16331a54a4478d8daf23b`. At F36 the RMS mass imbalance dropped from 12.1612 to .000036 hPa/h. The 95th percentiles of the absolute tendency and wind adjustments were .1112 hPa/h and 1.343 m/s. The 99th percentile of delivered water was zero. Mass closure alone is insufficient.

The [3 km paired comparison](../scripts/fart_analysis/native.py) chooses one three-hour window in each lead band on each of 24 days by a deterministic hash of issue and lead, before radar performance was read. Include all nine sites per window. Solve nationally and sample the same patch coordinates as the 6, 9 and 15 km runs. These 1,296 frames use 45 launches, compared with the larger set of 11,664 frames from 135 launches. Repeat weather is not independent. The 9 km receipt is `91c872019f5514d91400b178e2418f49aea6f657af5c3009748a37fad23b5da3`.

The private Vibe illustration `f36-preview.png` (SHA-256 `9a4eda219b0f5f30a68f7bb946aba8000653521af6e784c8983a5c38208d2c8c`) uses the two wettest available F36 development patches at the time of the request. It shows r29, lower-level relative humidity, horizontal moisture convergence and radar. KAPX, valid 5 March 2025 02 UTC, had 26.67% modeled and 68.92% measured coverage at 20 dBZ. KLGX, valid 5 November 2025 10 UTC, had 2.36% and 78.43%. Mean lower RH was 82.2% and 64.1%, mean convergence .489 and .063 mm/h respectively. Both native 3 km solves produced zero direct delivered water in the measured area. The gray corners and central gaps show the verification mask. These deliberately wet examples are diagnostic illustrations. Use the whole calendar for scores.

## Later development on 3,818 measured radar volumes

**20:12 UTC.** The 19Z live cycle finished in 3,116.5 s. Confirmed r29a SHA-256 `9ef280c7bd81b3769af742d161588aace04a8dd779cb82436a0be9dd7b8f2af2`, 85 forecast hours, 154 map products, all 11,283 expected WebP files, 12 byte-for-byte public reads and six complete visible cycles. No research outputs have been substituted for public maps.

### Calibration and freezing forecast inputs

- [Air humidity uncertainty](../scripts/fart_analysis/saturation.py) uses 249,982 forecast and level matches in 2023–24 at F14–58. Integrate the observed humidity distribution conditioned on the forecast wetness over dry adiabatic lift and include a latent heat correction. Use the same historical forecast's wind and pressure and reduce the arriving water by dry-layer loss. The distribution includes errors of position and timing. Its spread is not a direct observation of variability inside one grid cell. The dry and low-level support filters remain. No water is generated by this calculation without ascent.
- Compared with a constant event frequency for measured RH ≥90%, Brier skill in 136,280 independent-year forecast and level matches was 11.81%, 8.24%, 4.52% and 1.83% at 925, 850, 700 and 500 hPa. When the 850 hPa forecast was within 2.5 points of 80%, 24.72% of 2,371 matches reached 90%, compared with estimated 23.10% at 80%. Corresponding 925 hPa observations were 29.64% against 23.38%, so low-level reliability still needs work. The 3 km pressure calculation sampled at the forecast profiles gave a mean of .019 mm of water reaching the lower atmosphere per hour near KAPX and .00068 near KLGX in the 135 km center disks. Do not interpret these as calibrated precipitation rates. Curve file `saturation/curves.json` SHA-256 `f74a050b5d80a918b8dcbe3d8b363441bcc735cdfcb3130c17f406a27380d5e7`, 2025 check `3cf89932990f44a22b774b54495cd82b9cd095ceb4415fb1d43d5fc72a78b7c6`.
- The three independent broad rain seeds improved 2025 present-weather Brier scores versus pooled frequency by 20.72% at F13–36 and 11.52% at F37–60. For ≥.01 inch gauges, 14.57% and 6.51%. Score file `538ec94e601e101b16f7a2f8390982643a1bc5db4d226f8c696d009932c585aa`. A first-seed simple equal blend on the earlier 8,230 development patches changed the pooled 20 dBZ Brier score from .03855 to .03853 at late leads but from .03626 to .03661 earlier, so do not mix the two probabilities blindly.
- [2025 radar measurements](../scripts/fart_analysis/development.py) received 3,818 of 3,888 distinct opportunities, 70 missing, no substitutions. Raw receipt `0955f61a4b316c46ac23835512a726a65513597b47a4156a8b436e717faf309a`, checked and aligned receipt `be380f0bf2470edf4fc2afa45a9c64d7c8f27012673d5599a177588548f73455`. The new unaltered r29 replay in 2025 detected 4.55% of late 20 dBZ cells with 17.20% precision. Sampling differs from earlier trials. Repeated forecasts of a single storm are paired by weather.
- [Forecast ingredients](../scripts/fart_analysis/ingredients.py) sealed independently on M5. The 2025 receipt is `9e4f1951bf0a54ca58659e87a97fe9b5dc02e12ef788a5843a15fdf3b2389fce`. The 2026 receipt is `eb058b250aad54381a1f4e15ce2228269a73a87483c315dea97514c4fc5da3ab` for all 13,824 maps. The 2026 radar archive is still separate on M1. The latter year will never be used to tune thresholds.

[Blocked probability tests](../scripts/fart_analysis/influence.py) fit small adjustments around the existing radar fraction predictor using six held-out groups of launch days. They hold each weather period together. The 15 km trial used 3,079,278 boxes with at least 20 observed pixels out of 25. The F36–60 Brier score was .048196 without adjustment, .048089 with only scale and intercept, .048109 adding pressure balance, .048097 with humidity uncertainty, .048116 with both, .048169 with just broad rain and .048181 including all predictors. FART's own surface rain rate and thunder in addition to scale and intercept performed best at .048054. At F13–35 broad rain helped (.042528, compared with .042579 for scale and intercept). The 9 km pressure version gave .048107 at late leads. None of this establishes a gain in the rendered radar. Keep the physical signals separate for tests of placement, timing and location rather than use them as a blanket correction.

### Selective growth screen

Run [screen.py](../scripts/fart_analysis/screen.py) with [growth.py](../scripts/fart_analysis/growth.py) on the M5. Its seven choices share the same 3 km r29 and wet realization and keep all strong cores. The source is suppressed where r29 already fills the neighborhood. When the independent forecast of rain is rising, allow a stronger signal. In the last two trials, withdraw a small amount from weakly supported moderate convective returns. The physical version also uses ascending air, evaporation and the probability of humid layers. Every field comes from the same launch. No future measurements enter these decisions.

| Approach | Earlier FSS gain | Late FSS gain | Extra false per 1,000 clear | Extra lingering after 1 / 2 hours, points | Outcome |
|---|---:|---:|---:|---:|---|
| Radar probability only | .0133 | .0211 | 2.74 | 3.91 / 2.53 | Reject |
| Add independent rain signal | .0270 | .0243 | 2.46 | 3.80 / 2.79 | Reject |
| Add physical support | .0260 | .0248 | 2.53 | 3.90 / 2.66 | Reject |
| Suppress additional rain around occupied cells | .0162 | .0226 | 2.52 | .97 / .94 | Narrow pass in development |
| Suppress around occupied cells with physical support | .0168 | .0215 | 2.23 | 1.04 / 1.02 | Reject |
| Add change in gauge probability and weaken unsupported convection | .0212 | .0263 | 2.73 | .27 / .09 | Pass in development |
| Same with estimated water supply and evaporation | .0218 | .0244 | 2.44 | .43 / .23 | Pass in development |

The last two methods, `storm` and `balance`, improved FSS from .11273 to .13904 and .13713 on 5,841 F36–60 frames. The paired 95% intervals on the changes were [.0091, .0417] and [.0087, .0382]. They also added 18.47 and 15.09 extra false cells per 1,000 measured below 5 dBZ, despite improved FSS at that threshold. The allowed three applies to 20 dBZ. The late 20 dBZ false fractions remained high at about 82.15% and F42–53 subgroups had some worse false fractions. Protect against excess wet coverage and check transfer before selection. Report `extended-dev/trials/growth/report.json`, SHA-256 `56b473ea3efc64670d72a584c21aa22cdb3a8d87f97d6c5d81dc6bf0cbfa0365`.

[Transfer replay](../scripts/fart_analysis/transfer.py) checks the same idea on the older 2025 two-hour cases. It restores all 1,356 station launches from Vibe's v1 design at F23–24, F35–36, F47–48 and F59–60, using the M5 copies. No later dates or alternate forecast systems are used. This particular archive only has a backward pressure tendency and lacks the new observation corrections. Treat it as a sensitivity check. The earlier calendar has already guided other work. Do not mix these pairs with the new three-hour data or use them as final verification.

## Grid spacing, feedback and transfer

**20:32 UTC.** [Matched resolution scores](../scripts/fart_analysis/compare_resolution.py) on 1,249 measured frames (8,932,215 measured cells) out of 1,296 issued, 45 different launches. Early / late 20 dBZ FSS at 33 km was .177209 / .161608 at 15 km, .177234 / .161590 at 9 km, .177223 / .161604 at 6 km, .177221 / .161596 at 3 km. Only 71 threshold classifications differed between 3 and 15 km. The solver ran at each stated resolution and the downstream predictor still sampled the atmospheric fields at 15 km. This test cannot determine the skill of a fully 3 km forecast. Native 3 km forecast receipt `c4d2d7506a36f9ba1631173c74dd55a8c23c48687b895a971735ef4af1e2a19c`, results `extended-dev/effects/maps.json` SHA-256 `3fd0e27a2186acfacf817f9f8ba97314c735a0c57ac0d98c46d808e168a3262d`.

[The next test](../scripts/fart_analysis/feedback.py) carries six levels of vapor, heat, wind and a bounded pressure correction each hour. It includes the pressure solve, Coriolis rotation of the wind anomaly, temperature change from condensation, and transport on back trajectories. The background comes from the same FART launch at three-hour spacing. The rolling version carries corrections from one hour into the next. The reset control starts each hour from the unmodified forecast. This is a reduced model guided by FART throughout. Neither an autonomous physics prediction from launch alone nor a second weather service is involved.

[Fit](../scripts/fart_analysis/feedback_score.py) weights in [the balloon replay](../scripts/fart_analysis/feedback_run.py) on 240 launches in 2023 and 2024, evaluate on 144 launches in 2025. One weight per level, lead group, moisture class and variable with a shared u/v coefficient, a penalty toward zero and bounds [0,1]. Moisture class uses the forecast. Fixed an array indexing error before fitting. On the 60 km grid, F36–60 RH MAE moved from 17.98402 points to 17.95735 unweighted and 17.97501 weighted (paired change −.00901 [−.01566, −.00300]). Temperature MAE 2.12216 → 2.11978 → 2.12133 °C, wind vector RMSE 8.96497 → 8.96757 → 8.96368 m/s. The weighted wind interval includes zero. Small effects. Report `rolling/tests/scores-60-60.json`, SHA-256 `03a944f922993afbcb8075e0069c748a60c88dd3029df8eb5b1d2036987a9aa8`.

[The M1 timing](../scripts/fart_analysis/rolling_cost.py) for this 3 km version through F60 on launch 482186 used 196.62 s for preparation, 276.07 s for advancement and diagnostics, 472.70 s overall. F36 arrived at 361.6 s and F48 at 416.5 s. Peak RSS 4.26 GiB. Scratch space 6.72 GiB released. Saved station inputs were already present. The clock excludes communications, FART station inference, rendering and publication. `cost/rolling-482186-3-60.json` on Vibe and M1 SHA-256 `cbe97480bb1a3ca7a7787b5da620ac74430e4e401ffcdf7a01088c1535c2f77d`.

### Less extensive growth and cross-calendar sensitivity

[Four alternatives](../scripts/fart_analysis/cautious.py) reduce coverage. All passed on the expanded 2025 development calendar. The [older calendar check](../scripts/fart_analysis/transfer_score.py) has 6,576 measured pairs, 13,152 forecasts and 8,220 F36–60 frames. Its one-hour transitions are grouped by final lead, including F35→36. The first attempt stopped on F59–60. The two frames now occupy the last two positions in the scorer's three-hour window so the valid times, flight times, leads and time difference remain unchanged. No score from that failed attempt was used.

| Proposal | Expanded late FSS change | Expanded false per 1,000 change | Older late FSS change | Older false per 1,000 change | Older false fraction change in points |
|---|---:|---:|---:|---:|---:|
| storm | +.0263 | +2.73 | +.01044 | +1.33 | +.508 |
| balance | +.0244 | +2.44 | +.00935 | +1.11 | +.328 |
| rain_margin | +.02023 | +1.77 | +.00646 | +.76 | +.262 |
| water_margin | +.01922 | +1.50 | +.00563 | +.63 | +.180 |
| rain_soft | +.0144 | +1.29 | +.00301 | +.47 | +.313 |
| water_soft | +.0134 | +1.06 | +.00240 | +.37 | +.250 |

The expanded water_margin gain interval was [.00625, .03029]. Equal-area FSS gained .00233 and detection gained .00874. False coverage at 5 dBZ still rose by 9.95 per 1,000. The corresponding gain interval on the older sequence was [−.00143, .01260]. All six worsened the fraction of predicted echoes that were false on the older dates. Leave the confirmation radar sealed. Explore whether the forecast itself can identify weakly supported moderate echoes. References on M5 include `extended-dev/trials/cautious/report.json` SHA-256 `9f94d4c5978eaeb991922ffb1ac232f9f0c259c090b344567b614d028ea302e6`, `repeat/receipt.json` `31343cc6ff2725c0de75c58890cd070ad4e51009626247bd9fd9d10837620992` and `repeat/results/report.json` `518e6abfee83af94232f72d19df16f8895bb9bb7ffcc552df7dd7f59e978e9bf`.

## One chosen forecast before radar access

**20:42 UTC.** The M5 completed all 13,824 reference / candidate pairs and their registration at 20:41:11 UTC. Forecast receipt `dc937a9bd6f6ab5100d1153c2bc1c941a5e311e061642ec6e7400d3bf4ef4ff5`. Radar remained physically separate on M1. The [registration](fart-analysis-lock-20261227.json) SHA-256 is `536fd4ba89c7703087de846860dae4ce6e5ee41da7c90b12da495100d368eb82`. [The issuing program](../scripts/fart_analysis/locked.py) refuses to run if the radar or its inventory is present. [The verifier](../scripts/fart_analysis/confirm.py) reads sealed predictions only. Keep the individual results for all choices in M5 `extended-dev/trials/withdraw` and `repeat/trial-withdraw`. As of 20:42 the separate M1 collection included 11,983 of 12,280 distinct scan requests. No substituted scans. Inventory hash `0e6052fc3c3f792390742a535eef6c6a7b57fb8670a6c1d9bfa1661f0c568b77`.

The [decay trial](../scripts/fart_analysis/withdraw.py) tests seven variants after noticing different sources of support for existing and added 20 dBZ echoes on the development scans. Smoothly weaken existing moderate echoes if the independent rain forecast and radar-area signal are both low. Test extra growth near existing rain, with additional humidity weighting, both or neither. Retain the prior occupancy penalty and taper the faint edge. Do not add a threshold discontinuity to physical opportunity. The standard [development screen](../scripts/fart_analysis/screen.py) and [earlier two-hour archive](../scripts/fart_analysis/sensitivity.py) use the same forecasts as the preceding test. The initial two-hour program expected a candidate named storm. Fixed its empty-batch check and restarted with a new folder before any results were produced.

| Choice | Expanded late FSS change | Older late FSS change | Reasons to hold on either screen |
|---|---:|---:|---|
| Taper faint echoes | +.02441 | +.00935 | Small gain, fraction false |
| Add dry decay | +.01881 | +.00703 | Small gain |
| Add extra humidity weighting | +.01775 | +.00850 | Small gain, lingering |
| Add nearby support, `near` | +.02161 | +.01132 | Passed both late screens |
| Combine humidity and nearby support | +.01934 | +.01209 | Lingering |
| Smaller adjustments | +.01845 | +.00842 | Small gain |
| Larger adjustments | +.01937 | +.01437 | Fraction false, lingering |

Only `near` qualified on both screens. Expanded late FSS .11273 → .13434, gain interval [.00496,.03742], extra false 1.93/1,000, false fraction −.855 points, equal-area gain .00227, one-hour lingering −.59 points. Older late .11409 → .12541, gain interval [.00094,.02228], extra false 1.016/1,000, false fraction −.093 points, equal-area gain .00484, lingering +.956 points. The last is close to the maximum. Earlier FSS rose .0271 and .0178, **but** earlier one-hour lingering rose 3.59 and 2.71 points, and the older F23–35 false coverage rose 3.27/1,000. Require the owner's three-cell limit in both lead groups on the new radar. Check earlier persistence before any release. No parameter changes after opening. Report hashes are embedded in the registration. Selection based on many variants can overstate a gain.

### Shorter M1 runtime

[Parallel preparation](../scripts/fart_analysis/fast_roll.py) runs independent projection strips then a single full-grid forecast, storing only the two required ground fields and six atmospheric levels. Four workers on the same 3 km launch used 56.80 s setup and 242.19 s stepping for 298.98 s including diagnostics. With three workers, 72.26 + 232.02 = 304.29 s. The scratch file shrank to 4.68 GiB and was deleted after each run. All 60 per-hour summaries (four RMS corrections, maximum pressure change, condensation coverage, closure) matched the serial program exactly. The test suite separately compares each reconstructed atmospheric variable on synthetic strips. Neither timing saved every 3 km map. The entire dry example had zero resolved condensation. The new timing demonstrates computational feasibility in this setting only. M1 and Vibe `cost/fast-482186-3-60-4.json` SHA-256 `39f14167b43f584408bbd062c5e441925f9d23331f1700c3f50e51d8f84c5221` and `cost/fast-482186-3-60-3.json` `683a7532c63a757e68cbbdb288d993456e7f2574a287a56269eb87a3d377ae91`. Applying the 60 km weights to the 15 km 2025 runs changed late RH MAE by −.00932 points [−.01559, −.00373], temperature by −.00084 °C, wind by −.00142 m/s (interval crosses zero). Report `rolling/tests/scores-60-15.json` `8ee6f2426c0498b9e90cd2e7526853dbbcd4cc51de90f903b74cd538daf8b85d`.

## Reserved radar decision at 20:48 UTC

**Keep r29a.** The single [locked rule](fart-analysis-lock-20261227.json) was on GitHub in commit `05f8e0a` before future radar was transferred to the M5. [Independent results](fart-analysis-result-20261227.json) SHA-256 `f7ea18cf81768370337cbfed973d776d1e759a7f20b30ad3b40b25cfb2fd81ed`. All 11,983 measured volumes at the 12,280 requested site times were used. The 297 missing volumes affected 324 issued maps. All 48 forecast hours were represented in 13,500 matches from 288 issues on 48 launch dates. No observations were substituted. All 35 and 45 dBZ cells and F13–15 were unchanged. Different forecasts of one storm do not supply independent weather samples.

| F36–60, 6,770 matched radar maps | Original r29 | Candidate | Paired change with 95% weather-week interval |
|---|---:|---:|---:|
| 20 dBZ FSS, 33 km | .10210 | .12096 | +.01887 [−.00113, .03988] |
| 20 dBZ FSS, 99 km | .13900 | .16329 | +.02429 [−.00135, .05058] |
| Matched-area FSS, 613 maps | .23176 | .23652 | +.00477 [.00008, .00941] |
| CSI | .03171 | .03783 | +.00612 [−.00033, .01357] |
| Detection | 3.60% | 4.41% | +.811 points [.015, 1.761] |
| False fraction | 79.001% | 79.033% | +.032 points [−2.763, 2.821] |
| False echoes per 1,000 measured below 20 | 6.729 | 8.261 | +1.532 [.400, 2.832] |

Out of 48,420,894 matched cells, 2,291,716 measured at least 20 dBZ. Hits rose from 82,506 to 101,100. False echoes rose from 310,402 to 381,084. The three-cell limit held. The fraction false worsened slightly, one-hour lingering rose **3.031** points and two-hour lingering rose **2.152** points. Retention gains were 2.513 and 2.639 points. The combined separation between staying active and clearing slipped slightly. The second calculation with 43 clusters of launch dates gave [−.00122,.04069] on the late FSS change. These predeclared failures rule out a national promotion trial. Never adjust this method against these outcomes.

Earlier F13–35 (6,730 matches) FSS rose from .26799 to .28380, +.01581 [.00439,.02755]. False coverage rose .848 per 1,000 clear. The fraction false went down .51 points. Lingering increased 2.29 and 2.04 points. There is no clean earlier release. All-hours FSS gain +.01683 [.00290,.03130] across the merged clusters cannot override the primary late and movement failures. No HRRR fields have entered the calculation. Preserve original paired totals on Vibe and M5 in `final/review/scores.npz` SHA-256 `7f98e0a4ab450a2e0f015ef1cc5a1b188d57b6b9d033ed58824afa474dedb781` with [registration and result](fart-analysis-result-20261227.json).

15 km weights fitted on the 2023–24 rollout and applied to 2025 yield F36–60 RH MAE 17.97535 points (−.00867), temperature MAE 2.12130 °C (−.00085), wind RMSE 8.96356 m/s (−.00141, interval includes zero). No material advantage over the 60 km weighting. M5 `rolling/tests/scores-15-15.json`, SHA-256 `e4246c314a51972b1e597aa1432c1695a13cfb0d2a543eab6d59d04537df4627`.
