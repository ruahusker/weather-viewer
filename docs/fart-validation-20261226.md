# FART national release validation, 25–26 December 2026

All issue times here use UTC. The public model key is `plains`. See [the operating handoff](FART-HANDOFF.md) for the current service, release hashes and recovery commands.

## What broke and what changed

The December 25 `r21` supervisor started successfully. Its forecast would fail when the upper-air branch called `companions.configured` after importing only `configured`. The repair went live at 23:15 UTC as a separate snapshot, `r21a`, before the scheduled 23Z launch. That deployment changed the lookup to call the imported function. The 19Z, 20Z and 21Z gaps preceded this issue. Do not attribute them to the upper-air change.

The next candidate, `r22`, combines three original surface members with six additional members through F60, and four original upper-air networks with four additional networks. The publisher counts the complete ensembles and retains the existing F61–F84 continuation. The new snow student predicts depth and the chance of at least one inch on the ground from the available COOP reports and FART's evolving weather. Snow water equivalent uses that depth. The 10:1 and Kuchera snowfall accumulations keep their separate calculations. The release retains the original radar model and continental satellite background.

The 23Z, 00Z and 01Z `r21a` services completed in 2,965.7, 2,857.4 and 3,085.6 seconds, all within the 3,420 second limit. Each delivered 11,150 maps across 153 products through F84, passed eight public checks, retained six paired runs and logged zero OOM kills. The Mac also completed a private full issue of `r22` in 6,680 seconds on one process with 13 numerical spot checks. This rehearsal used the available CONUS satellite fallback. The sealed common-input replays use the recovered pre-issue full disk.

At 02:07:45 UTC the idle Vibe service moved directly from `r21a` to `r22a`. This uses the `r22` forecast with a separate 850 and 925 mb display layer. The `r22a` snapshot manifest hash is `a7ed79dfa97663c447d5586535584045068ea3853f2c1210e9ff1d462dfe6a5b`. The previous override is preserved in `manifests/rollback-r21a.conf` in the private study. Only the FART service switched.

At 04:14:02 the service was switched to `r22b`. The first 04Z attempt began at 04:16:03 and stopped at 04:18:50 before any publication. It failed the safety check in `echo_verify.validate`. The snapshot inventory and payload hashes were valid, but `echo_blend.py`, `echo_domain.py` and `echo_full_disk.py` had changed since the continental network was validated. The build therefore disagreed with the network's selection record. Keep the rejection evidence in `west/failed-r22b.json` and `west/failed-r22b.log`. Do not deploy this snapshot.

The first correction restored all three original files and put the supplemental input step in [echo_pacific.py](../pipeline/plains/echo_pacific.py) and the [publisher](../pipeline/plains/publish.py). No existing source pins, model weights, training receipts or verification criteria changed. The ordinary runtime validation passed for all 11 companions. The extended [preflight check](../scripts/check_fart_release.py) rejects `r22b` and accepts `r22a` and `r22c`. The idle service moved to `r22c` at 04:22:42 with 3,058 seconds remaining in the normal publication window. The snapshot has 225 files and SHA-256 `145fda8e381c5dcea4dff7408f8447f3cbc685c5d94dd240370689b615d35b66`. The prior working override is `manifests/rollback-r22a.conf` with SHA-256 `8a1822ae9fbd6802a786bbb9e81aeb5538c5931532a89d3c7da35c7becf465a2`.

That retry stopped at 04:27:27. F00 rendered privately, but the radar coverage array had reused the name of the launch observation report captured by `manifest_for`. The first metadata write failed. Both public directories remained absent, the in-progress marker was withdrawn, and users could still select 03Z. The idle supervisor was stopped at 04:27:43 to avoid another doomed attempt. A complete run was taking about 53 minutes. There were fewer than 47 minutes left in the 04Z publication window. The 04Z cycle was skipped. The diagnostic files are `west/failed-r22c.json` and `west/failed-r22c.log`.

The corrected `r22d` has the same cloud computations and moves radar coverage into the local scope of `publish.attach_pacific`. The approved cloud sources remain byte-for-byte identical to `r22a`. The new snapshot is `de97a3d729e7d3ae3696742b389a92baf949be143d6a01531c39f541b3bef063`. The new override was installed at 04:45:25 UTC with the service idle. The supervisor resumed at 04:52:16 UTC after late retries for the missed 04Z issue had closed. The mounted check verified all 225 files and 11 companion packages, and Monitor showed the missed launch with six complete runs still paired. Before activating any future release, verify both the source pins and a real streamed publication with observation records, radar, satellite, maps and partial numerical reads. A correct array and a correct single-file manifest alone did not exercise this failure.

For an issue, check `core_ensemble.version`, `core_ensemble.total_members`, `air_v2.version`, `air_networks` and `snow_depth_model.active` in the `plains` object in `run_meta.json`. An absent COOP history disables the snow update. The older `r21a` reported only the four base air networks in `air_networks` and recorded the additional four separately in `air_v2.members`.

The original fitted nine-member core and the frozen snow student were selected before this experiment. On the historical core sample, mean absolute temperature error fell from 3.12142°F for the parent to 3.10615°F with six members and 3.09652°F with nine. Those numbers describe the core alone. The independently rerun snow inference test used 7,193,710 forecast and observation pairs across 51 weeks. Depth MAE fell from 0.16911 to 0.16538 inches, RMSE from 1.03975 to 0.99245 inches and the Brier score for one inch on the ground from 0.012999 to 0.012814. Multiple forecasts can verify against the same observation. These historical results do not estimate the final system's error at a particular place or time.

The 02Z and 03Z `r22a` cycles completed in 3,189.4 and 3,200.1 seconds. Across 23Z through 03Z, five consecutive runs completed, each with 85 hours, 153 products, 11,150 maps, eight successful image and point checks, six retained map and grid pairs, and no memory kills. The 03Z issue used 1,140 surface stations, 611 gauges, 69 balloons, 105 radar volumes and 92 Doppler profile sites. Its learning record showed 46 compatible issues and zero adopted adjustments. The four prior starts and 03Z each have independent service, API and grid receipts under `results/<issue>/`. The gap at 04Z ended that sequence.

## What nine members means

One start time produces one national forecast in the viewer. A member is one trained network in the surface forecast. The original group contains three networks. The second group contains six. Each group first combines its own predictions. The percentages below apply to those group results, before later corrections. The percentages come from `data/plains/conus/releases/fart-core9-v2/blend.json`.

| Hours | Original group | Additional group | Interpretation |
|---|---:|---:|---|
| F00 | 100% | 0% | Preserve the original starting analysis |
| F01–03 | 75% | 25% | Short leads favor the original group |
| F04–12 | 40% | 60% | Includes the F12 comparison in the Pacific case |
| F13–60 | 25% | 75% | Last hours with this surface blend |
| F61–84 | — | — | Separate extension joined at F60 |

The [blend function](../pipeline/plains/conditions.py) combines second moments for uncertainty and probability-weighted amounts for precipitation. The upper-air inputs have their own weight. Reflectivity follows its own radar and satellite path. The nine members share the same output stations, so adding members alone cannot fill a gap in the network of stations over the ocean.

## Where physics enters

The station and upper-air networks predict most of the evolving weather. The model constrains the resulting fields and calculates several products from physical relationships. The [column code](../pipeline/plains/columns.py) estimates local pressure using elevation, temperature and moisture, then checks terrain against the predicted heights. The [thermodynamic code](../pipeline/plains/thermo.py) lifts air parcels to estimate instability. [Kinematics](../pipeline/plains/kinematics.py) estimates vertical motion at 700 hPa from pressure tendency and horizontal mass transport. [Winter products](../pipeline/plains/winter.py) use wet-bulb temperature to partition precipitation. The [motion code](../pipeline/plains/motion.py) estimates displacement between instrument scans.

These calculations do not form a three-dimensional atmospheric solver. A low in an experimental pressure grid will not cause a change in rainfall unless wind, moisture and vertical motion are also connected to the precipitation calculation. Keep the pressure study and the reflectivity study distinct.

For a future experiment, test one physical constraint at a time, beginning with pressure and wind consistency over water. Estimate the weight by lead, coverage and weather regime against held-out instrument observations. Allow the correction to be zero. Keep a frozen control, and evaluate forecast displacement, strength and false alarms along with station errors. The separate wind experiment below shows why a single fixed weight could make a difficult case worse. No general physics engine or blended pressure solution was enabled.

For design context, [ECMWF's AI-DOP prototype](https://www.ecmwf.int/en/about/media-centre/aifs-blog/2026/observations-forecasts-bringing-ai-dop-real-time) forecasts from observations without training on reanalysis. [NeuralGCM](https://research.google/blog/fast-accurate-climate-modeling-with-neuralgcm/) combines a fluid solver with learned small-scale processes. [DeepMind and the UK Met Office](https://deepmind.google/blog/nowcasting-the-next-hour-of-rain/) studied the much shorter problem of predicting rain from radar sequences. These are architectural references only. No weights or meteorological fields from these systems enter FART.

## How to check the release

- The production snapshot on Vibe is read-only inside the publisher. Verify its trusted hash with [the release checker](../scripts/check_fart_release.py). The working tree alone cannot identify the running code.
- [Publisher](../pipeline/plains/publish.py), [configuration checks](../pipeline/plains/companions.py), [product integration](../pipeline/plains/conditions.py), [snow inference](../pipeline/plains/snow_fast.py) and [snow reproduction](../pipeline/plains/verify_snow_fast.py) contain the relevant paths.
- The private study on Vibe is `/home/main/weather-viewer/data/performance/fart-validation-20261226/`. The `results/<UTC issue>/` subdirectory stores the public response, verified run metadata, grid index and an audit of map bytes and point values. The job reads the viewer over HTTPS. It checks every advertised hour against the numeric grid index, checks every WebP file exists with nonzero size, then decodes eight public images, compares their hashes with disk and checks eight point values and valid times, including F60, F61 and F84.
- The Mac rehearsal used the separate `~/plains-ai/probes/fart-validation-20261226/` tree and one worker. It rendered the full snapshot with outbound reads blocked and never published. It tested the optional full-disk fallback using the CONUS GOES sector. Timings on this single-worker rehearsal are not comparable with the multiworker publisher.

The private single-worker rehearsal's disposable 13,870 image, vector and grid files were released on the Mac after the four receipt and index hashes matched the Vibe copies. This recovered 20,375,162,810 bytes of temporary outputs. `results/rehearsal/` retains the audit, run metadata, grid index, receipt, log and cleanup record. The sealed observations, research checkpoints, study forecasts and regular learning files remain. The live viewer's retention policy is unchanged.

## Paired comparison protocol

The original private plan specified nine starts from December 25 23Z through December 26 07Z, with F01–F18 surface and F01–F12 radar verification, subject to observation availability. Raw launches, public forecasts and observation times are recorded separately. Scores distinguish three different questions.

1. What did users actually see? The archive under `forecasts/<issue>/issued` stores values captured before the corresponding valid times. The service can continue publishing the rest of the run.
2. How do versions compare in the same weather? Private replays use a sealed copy of the same primary reports for `r11d` (the December 24 23Z version), `r21a` and `r22`. Each release uses only the inputs it supports. Replays are retrospective. They can differ from live processing because a second observation request can return a different subset of stations, and radar decoding and hardware can differ. They retain the same eligible FART error history to isolate the software change.
3. How does each forecast compare with HRRR? A separate reference process reads selected fields from NOAA's operational archive by GRIB byte range. It verifies grid, issue, lead, valid time, units and accumulation interval. No forecast from an external system enters the training, calibration, promotion criteria, live model or replay inputs. All comparison results remain outside the learning directories.

The station roster contains 655 locations in the lower 48, including 645 eligible rain gauges. One-hour precipitation uses the preceding hour ending at the valid time. Trace reports count as zero for amounts. Air verification extends the original station plan with 71 US balloon sites at 925, 850, 700, 500, 400, 300, 250 and 200 hPa. Missing and below-ground forecasts are excluded for all systems at that site and level. Directly reported time-stamped COOP depths are a separate extension.

Radar verification uses Level II scans with midpoints within seven minutes of the valid time. Composite and 1 km above-ground reflectivity use the same common measured cells for all competitors, drawn from 867,071 domestic 3 km grid cells. Clear air is floored at zero for dBZ error only. CSI measures hits divided by hits plus misses plus false alarms. Fractions skill score compares observed and predicted event coverage within 11 × 11 cells, about 33 km, with at least half of the neighborhood observed. Both scores improve toward 1. A score with no events and no predictions is undefined. Counts include overlapping valid times. Treat this short comparison as one weather episode.

### Scope at closeout

The owner requested that the research stop after the Pacific repair. The first five launches, 23Z through 03Z, have sealed snapshots on Vibe. The matching issued forecasts through F18 were captured before their respective positive lead times. The 03Z capture originally reached F17. The saved F18 was added at 04:33 UTC, well before that hour was valid. The three private replays of each start use release-specific code with the same launch data. `r22` here is the national candidate before the Pacific fix. `issued` is the mixture delivered to users, `r21a` for 23Z to 01Z and `r22a` for 02Z and 03Z. This comparison does not estimate the accuracy of the new offshore supplement.

The planned 04Z to 07Z starts and later observation collection were stopped. With no live 04Z product, a later study must record the missing start. Do not call a reconstruction an issued forecast. Keep all operational-model references confined to the comparison files.

### Paired results available at shutdown

The last Mac replay completed at 04:41:42 UTC. All 15 replay receipts matched their base snapshot, sealed input archive and each of the 285 individual files from F00 through F18. The five sets of station and radar launch files also passed their recorded hashes. No 04Z–07Z follow-up was started. The Vibe data live under `results/pairs/r11d_r21a_r22_issued/`. `station.json`, `radar.json` and `air/summary-2026122600.json` contain the primary results. The `results/robust/` and `results/transitions/` directories hold secondary comparisons.

Surface verification covers ten launch and lead combinations ending at 00Z–03Z. F01 has four starts, F02 has three, F03 has two and F04 has one. Smaller errors are better. The amount column averages wet and dry hours. The final column gives correct forecasts and total forecasts at or above 0.01 inch, against **43 observed wet pairs**.

| Forecast | 2 m temperature MAE, °F | Dew point MAE, °F | Wind speed MAE, mph | Precipitation MAE, inches | Wet hits / forecasts |
|---|---:|---:|---:|---:|---:|
| `r11d` | 1.646 | 1.414 | 2.283 | 0.000158 | 14 / 20 |
| `r21a` | 1.643 | 1.410 | 2.280 | 0.000128 | 14 / 23 |
| `r22` | 1.649 | 1.413 | 2.283 | 0.000127 | 14 / 24 |
| FART as issued | 1.642 | 1.410 | 2.280 | 0.000128 | 14 / 23 |
| HRRR | 2.318 | 2.995 | 2.866 | 0.000128 | 8 / 12 |

Temperature and dew point each had 6,317 matched reports, wind 6,268 and hourly precipitation 6,100. FART's surface errors were lower in these hours. Differences between FART versions were small. More than 99% of the gauge pairs were below the wet threshold. The issued FART missed 29 of the 43 wet cases. Temperature improvements on the historical core test provide no guarantee that the complete forecast improves on a particular night.

For the composite, 15 launch and lead combinations verified from 00Z–04Z, with five starts at F01 declining to one at F05. There were 10,017,362 matched cell pairs. Of those, 37,511 reached 20 dBZ and 1,779 reached 35 dBZ. Larger CSI and neighborhood fractions skill scores are better.

| Forecast | MAE, dBZ | CSI 20 | FSS 20, 33 km | CSI 35 | FSS 35, 33 km |
|---|---:|---:|---:|---:|---:|
| `r11d` | 0.890 | 0.0901 | 0.3883 | 0.0455 | 0.3913 |
| `r21a` | 0.785 | 0.0730 | 0.3586 | 0.0378 | 0.3591 |
| `r22` | 0.784 | 0.0732 | 0.3593 | 0.0379 | 0.3590 |
| FART as issued | 0.784 | 0.0731 | 0.3589 | 0.0391 | 0.3596 |
| HRRR | 0.685 | 0.0032 | 0.0157 | 0.0000 | 0.0000 |
| Repeat launch radar on common coverage | 0.797 | 0.1100 | 0.4275 | 0.1106 | 0.4982 |

The issued FART had 3,912 correct 20 dBZ calls out of 19,902 forecast. HRRR had 123 out of 919. HRRR forecast very little echo on the matched area in this sample. The separate `comparison-pacific/checkref.py` test matched 907,864 HRRR composite values in eight independent field extractions exactly. An extraction check cannot establish that later radar echoes were precipitation at the surface. A simple repeat of the launch radar beat both systems on threshold scores in this small sample. The lower composite MAE of `r22` relative to `r11d` came with worse threshold scores. Preserve both findings. The 1 km layer has 6,853,480 matched cell pairs and the full breakdown in `radar.json`.

The single 23Z F01 comparison to the 00Z soundings had 485 common site-level pairs. Issued FART versus HRRR mean absolute errors were 3.903 versus 1.233°F in temperature, 10.005 versus 4.136 kt in wind speed, 19.95 versus 9.14 m in height and 12.74 versus 9.31 percentage points in relative humidity. The balloon sample favors HRRR. The 12Z balloon and later snow checks were still unavailable. All these figures are for one short, mostly dry episode with overlapping valid times. No general ranking or change in national skill follows.

### Longer leads

**Stopped at handoff.** Inputs were prepared for two additional retrospective studies. Neither full experiment was launched. No long-lead skill estimate came from these plans. The following describes their design and the checks required for any future resumption.

Two supplementary plans use older observations. Both are retrospective. Later reports can add stations or revise a launch measurement. Each version receives the same archived inputs and applies its own input cutoffs. Keep these samples separate from the recent launches, since the weather overlaps.

- `extended/` starts on December 24 at 06Z, 12Z and 18Z and December 25 at 00Z. The input archives include the original local surface, balloon, CWOP, snow, lightning, satellite and radar history. The extra reports come from the normal RWIS, HADS and NDBC readers. GOES full-disk scans must end by the issue. Each available radar contributes at most one historical Level II volume for the column and velocity calculations. The normal reader also checks its end time. The intent is to compare `r11d`, `r22` and HRRR at F01–45 for all four starts. Three of the launches have HRRR comparisons through F48. Two FART versions can be checked through F63, F57, F51 and F45 respectively as observations arrive.
- `late/` isolates temperature, dew point and wind speed at F61–84 from the December 23 00Z, 03Z, 06Z and 09Z launches. The publisher computes the handover from the two calibrated F60 predictions before applying the short-range adjustments. This allows the exact late surface path to run on the archived station, sounding and buoy data. The transition affects F61–65. Both versions use the established three-member extension afterward. Require an exact match against the December 24 06Z full code path at F61–63 at all 655 locations for all three fields on both releases before reporting scores. This test excludes precipitation and other products computed from running totals.

### Study files

The primary Vibe directory holds `plan.json`, `manifests/`, `inputs/`, `forecasts/`, `truth/`, `reference/`, `results/` and the verification scripts. The two supplementary studies have separate plans, scripts and receipts in their respective subdirectories. The Mac probe holds only inputs to FART, the original issue code, private forecasts and research radar outputs. Keep the scoring references and later observations on Vibe. The comparison sample is fixed. Do not fit against its results.

## Radar research

[StormUNet v3 training](../pipeline/plains/train_storm_unet_v3.py) adds a neighborhood loss at 9 and 33 km for 20 and 35 dBZ composite echoes. Two Mac GPU fits used 6,119 tiles through 2024. [Calibration and audit](../pipeline/plains/storm_ensemble_v3.py) kept F01–F03 unchanged. Selection on 1,213 eligible 2025 cases chose an 80 percent neural blend with tracking at F04–F12. The selection receipt has SHA-256 `868e075801a81145e92a55dbe3f69cf13d893566348a90b46c8487a7325532f8`.

On 1,742 spatial cases in 2026, v3 passed 13 of 13 checks. On the 2,342 pooled cases from two other sets it passed 8 of 13. Composite CSI across F01–F12 improved from 0.2255 to 0.2327 at 20 dBZ and 0.1013 to 0.1053 at 35 dBZ. Neighborhood skill fell from 0.5310 to 0.5122 and 0.3198 to 0.3102 respectively. F04–F06 strong-echo area reached only 40 percent of observed area. The model stays in research. The previous v2.2 report has 9 of 13 pooled checks passing, correcting a transcription error in the earlier handoff. These estimates use the launch radar tracker as the comparator, before blending with the full continental background.

The v4 monotone calibration experiment evaluated 46,656 settings on the 2025 development cases. It retained 80 percent neural weight at F04–06 and 60 percent at F07–12. Selection SHA-256 is `4c36681cb88535dc29974a8f9a2acb31402373317e29642094dcd68dbbbf2139`. On the 2026 spatial set v4 passed 13/13. It passed only 7/13 on the pooled set and 11/13 on an additional 1,203 cases. Pooled failures include neighborhood skill, late strong echoes and event area. The verification receipt explicitly withholds production approval.

Research results are under `~/plains-ai/data/plains/conus/training/validation_20261226/` on the Mac, with a copy in `data/plains/conus/training/mac-approved/validation-20261226/` on Vibe. The archive directory name records a transfer path. The frozen selection and verification data, pass fields and service override establish actual release status.

The national comparison of the new radar candidates was deferred at the owner’s request. The [national radar test](../pipeline/plains/storm_shadow.py) receives only launch scans and the weather forecasts produced by the private `r22` run. It reconstructs the operational tracker, blends it with the same satellite background and converts the result to the public grid precision. It requires an exact match to both archived `r22` reflectivity fields at each lead before it evaluates a change. F01 through F03 stay fixed. A separate program on Vibe scores the candidates against subsequent radar observations.

## What a pressure map represents

FART has two separate representations at 850 and 925 mb. The physical fields stay missing at grid points where the forecast pressure surface intersects terrain. The [display layer](../pipeline/plains/pressure_display.py) can reuse the same forecast's pressure-profile estimates before that mask for temperature, relative humidity, height and wind at both levels and dew point at 850 mb. The renderer writes the physical grid first. It fills only missing pixels on the display copy and leaves missing data for other reasons alone.

The public map can request `terrain=1` when a per-hour marker confirms those charts were drawn. On the first live 02Z issue at Denver, the 850 mb temperature readout returned 3.87°C, flagged as an estimate 116 m below terrain. The same request without the flag returned the physical gap. The local sounding began at 835.25 mb. All nine Denver chart probes were flagged, while all nine Omaha probes remained ordinary forecast values.

- The [archive refresh command](../scripts/refresh_fart_pressure.py) reconstructs maps from retained FART data. It requires a completed issue. The default writes a private preview. Only `--publish` replaces the charts. It preserves each archived city reading and records estimates separately. No GRIB is involved.
- The rendering rehearsal at F12, F60, F61 and F84 compared 11 physical grids and 27 chart files per hour. The worker output agreed byte for byte with its test controls. The original 00Z F12 image check found 299,607 newly filled display pixels on temperature at 850 mb and 646,677 at 925 mb. Already visible pixels retained their values. Screen pixels are distinct from 3 km grid cells.
- For external models the [sounding helper](../web/sounding_surface.py) uses local surface pressure at the sampled column and terrain height when present. It can estimate terrain height from the nearest usable level and the local pressure. It never substitutes mean sea-level pressure for an unavailable surface observation. The profile starts at the local surface. Height labels on both hodographs refer to height above ground. The viewer can withhold diagnostics on sparse profiles. No such external data enter FART.
- City labels share the ordered [national list](../pipeline/city_sites.py). Regenerate the names and coordinates with `python3 -m scripts.export_city_locations` when that list changes. Only 2 m temperature and 2 m dew point request numeric city tables. Pressure contours, wind symbols, hover and sounding measurements work independently.
- Run `WX_URL=https://www.vibeprojects.us/wx/ node tests/pressure-maps.browser.cjs` with Playwright. Set `WX_PLAYWRIGHT_PATH` if it is installed outside Node's search path. Use `WX_RUN` to select a retained completed issue. The test reads terrain points, switches six layers, toggles an overlay and checks both phone and desktop profiles.

The browser log `terrain/charts14.json` covers 14 model feeds. The desktop and mobile switch test `terrain/switch.json` records the zoom and city label behavior. The updated presentation uses `20261226-symbols5`, `continental-terrain2` and service worker cache `wx-pwa-v148`. The final frontend test run passed 94 checks. The performance, regression and sounding run passed 92. The FART suite under `tests/test_plains*.py` ran 341 tests, with two skipped and no failures. The private logs retain the counts, and the handoff identifies the separate shared-file patch.

## Additional checks on interpretation

The primary results use a common finite mask within each field. A separate descriptive check in `robust.py` compares a repeated launch-time station report and an unchanged initial radar image against the same forecasts. This can reduce the sample, especially outside radar coverage. The original hourly precipitation amount is not a forecast for a later hour. The station persistence comparison covers temperature, dew point and wind speed only. The secondary check also reports the shortest and longest available lead per valid hour and equal-state averages. Neighboring forecast cycles see much of the same weather. The pair counts are not counts of independent storms or independent days.

## The 02Z Pacific case

Two different errors appeared in the same loop. Files below are relative to the private study directory. No operational reference forecast entered feature generation, training, calibration or inference.

### Trailing echoes

- `west/loop.cjs` captured all 13 public stills and recorded playback on the actual site. There was one active reflectivity image, matching the selected hour on every complete frame. The original 3 km numbers plotted in `west/published.png` reproduce the trailing echoes without a web browser. F00 is a radar observation and its offshore blanks include missing coverage. F01–12 have a satellite-based estimate there.
- `west/trace.py` checked the two launch-time ABI views. The offshore head reconstructed the published values within 0.011 dBZ at each of 44,721 cells for all twelve leads. In the subset from 41–47°N and 132–127°W, the back trajectories increasingly left the saved source window on the west. Of 22,940 eligible ocean cells, 0 had lost the upstream measurement at F02, 15,506 at F06, 20,926 at F08 and all 22,940 at F12. The median F12 path was about 925 km. The original predictor could still see the local cloud structure from launch.
- `west/ablate.py` kept the same forecast weights, lead, starting cloud view and back trajectories. It supplemented the upstream input with additional pixels from the same [GOES-19 full disk observations](https://registry.opendata.aws/noaa-goes/). Both brightness temperature channels had to finish and the files had to be created by issue time. In this particular F12 test the area at or above 20 dBZ fell from 12,111 to 582 cells. See `west/west-02z-paired.png`. This measures sensitivity to the lost input. It cannot by itself show whether a reduction in rain was correct. The experiment does not rewrite published maps.

#### Implemented offshore fix

The original input margin was 96 cells, or 288 km at 3 km spacing. The extra 624 columns bring the total to 720 cells, or 2,160 km. A 160-column overlap keeps the cloud filtering aligned. The supplementary reader requests only the same four GOES-19 granules, checks their order, issue eligibility, satellite and scan end times and has a 16-second budget. In the 02Z repeat, the original and supplemental projections exactly matched the independently retained data, including missing samples. Total collection time was 10.39 seconds and the supplemental strip had 94.24% coverage. The ordinary reader has its own 24-second budget. If either cloud input or launch radar coverage information is unavailable, the forecast can fall back to its existing behavior.

The new code adds only missing upstream information west of the old taper. It scales the change with distance from stations and tapers it over 90 km away from protected cells. The original local image and trajectories remain the same. The domestic grid, nonzero terrain and all cells with any measured launch radar channel are protected. The output grid, echo thresholds and training data are unchanged. The reduction is local to this weather pattern. A wider view can also add echoes when the additional observations support them.

| Forecast lead | Published cells ≥20 dBZ | Corrected replay ≥20 dBZ |
|---|---:|---:|
| F02 | 22,279 | 22,389 |
| F05 | 14,110 | 10,790 |
| F08 | 8,924 | 5,099 |
| F12 | 12,111 | 562 |

[View the original and corrected 02Z grids side by side](fart-validation-20261226/west-02z-verified.png). The counts use the same 22,940 offshore cells inside the dashed box throughout. The earlier diagnostic trial lacked the final coastal taper. The full-domain comparison used the same `echo_pacific.Offshore` code as the final build and saved `west/verified-c-patch.npz` and `west/verified-c-patch.json`. The compressed changes have SHA-256 `15679cb80d67db4a8d0a339e9fe747f1a8f4c14582dd4a2c9320b29a487bd52f`. Neither displayed row is a measurement of what actually fell. A separate six-case early check of infrared cloud motion was mixed. Only two comparisons improved on both reported errors. It is an indirect check of cloud movement, with no rainfall verification outside radar range.

#### Complete stream rehearsal of the fixed package

The private `stream-test.py` on Vibe used the sealed 02Z data, a replay clock, the archived extra strip, the actual `r22d` files and private working directories. It blocked network reads. A first rehearsal rejected a test configuration with fewer tail workers than normal render workers. It was rerun with the live worker settings of two normal, three tail and three radar workers. The publisher committed each of F00 through F12 to the private stream in sequence. F12 committed at 693.98 elapsed seconds. Metadata showed 106 radar sites and all twelve lead counts. The original cloud selection and the western projection read identical inputs to those used in the separate array test. Each successive record had a contiguous temperature and composite index. The saved grids for all three echo products passed storage checks. The composite field was within 0.011 dBZ of the array-level replay at every western test point and time, with identical counts in the table above. The PNG drawn from the private stream is byte-for-byte identical to the linked chart.

Reproduction evidence is in `west/staged-r22d.json`, `west/stream-test/check.json`, `west/stream-test/*.z16`, `west/check-stream.py`, `west/stream-plot.py` and `logs/stream-r22d`. The archived comparison covers input handling, gridding, rendering and commit. It cannot establish precipitation skill. Only the live service writes to the public map and grid directories.

#### Live forecast on 26 December at 05Z

The production run began at 05:16:16 UTC. The first frame reached the public index at 05:21:47. At 05:22:15 the API marked the run as updating, listed F00 and returned 35.93°F for the checked Omaha location. At 05:30:57, the listing and Monitor both showed F14 with 15 contiguous frames. The site later showed progress through F15 while displaying the full F00–12 reflectivity loop. The F12 image was rendered at 05:29:11 UTC. A separate desktop and phone check verified the Denver terrain flag and physical sounding, zoom stability, city readings and pressure and wind layer behavior. The release records live in `results/2026122605/`.

The two ABI scans provided four channel files with end times around 04:39:52 and 04:59:52 UTC. Both the scan and creation timestamps preceded the 05Z cutoff. The normal sector had complete measured coverage and the added 624 columns had 94.24% coverage. The upstream sampler added information at 0, 2,635, 14,618, 28,522, 40,224, 51,370, 61,232, 68,865, 74,353, 78,109, 81,161 and 83,796 grid points from F01 through F12 respectively. The saved observations and the archived test area are independent of operational reference models.

At the same 22,940 offshore locations used in the 02Z test, the 05Z launch radar had no measurements. The new forecast supplied finite values at every one of those locations for F01–12. F02, F05, F08 and F12 respectively had 7,542, 1,803, 1,304 and 26 forecast values at or above 20 dBZ. The weather and initialization changed between 02Z and 05Z. Use the two-row 02Z replay to measure the code change. Neither issue establishes actual rainfall that far from the coast.

The live browser recorded 13 stills and 25 transitions including a wrap through F00. Each visible frame had one correctly selected reflectivity image. There were no page errors. Check `west/05z/loop.json`, `west/05z/west12.png`, `west/05z/verified-f15.json` and `west/05z/region.json`. The 05Z release is the first operational use of `r22d`.

#### Final 05Z operational checks

The 05Z issue used 1,128 surface stations, 608 gauges, 69 soundings, 105 Level II volumes and 95 Doppler profile sites. All nine surface members, eight air networks and the ground snow model were active. Recent error correction used 15 issues and 27,632 report pairs. Of 47 compatible issues, the rolling learner adopted zero field and lead adjustments. These are separate mechanisms.

The public run listing and Monitor agreed again through F68. A separate read at the Omaha test location matched the saved grids on either side of the extension, 39.82°F at F60 and 42.35°F at F61. The respective valid times were 17 and 18 UTC on 28 December. These are forecast values. The last image rendered at 06:05:01 UTC and the publisher logged success at 06:05:15. The supervisor finished at 06:05:17.710 UTC, after 2,940.794 seconds out of the 3,420-second allowance. The release successfully served F84, valid at 17 UTC on 29 December, in a browser with 85 selectable hours. The test waited for an attached, fully decoded image before checking its URL and width.

All 153 advertised products matched their numerical index and all 11,150 nonempty maps were present. The eight HTTPS byte comparisons, image decodes and point value checks covered 2 m temperature at F00, F60, F61 and F84, composite reflectivity at F01 and F12, snow depth at F24 and precipitation at F06. The terrain markers existed for all 85 hours. The nine pressure maps kept their display estimates separate from physical city readings. The mounted release and all 11 companion packages passed the final integrity check.

The service peaked at 15,034,740,736 bytes, approximately 14.002 GiB. Its memory event counters recorded 28,812 soft threshold events, zero hard limit events and zero OOM kills. The high counter records kernel memory control events. It does not represent failed renders. The service stayed under its 15 GiB hard limit. No settings were raised. Retention retired 25 December 22Z, kept six matched issues and reported zero cleanup failures. The old private backup of that issue's terrain files was released only after both operational directories expired. The remaining pre-refresh maps for 23Z, 00Z and 01Z are private rollback copies. After these issues age off the site, `python3 -B data/performance/fart-validation-20261226/terrain/release-old-copies.py` safely releases only those expired private copies. No recurring cleanup task was added.

The primary evidence in `results/2026122605/` is `launch.json`, `first-availability.json`, `stream-f00.json`, `stream-f14.json`, `stream-f68.json`, `join.json`, `echo_abi.json`, `pressure-browser.log`, `complete-browser.json`, `run_meta.json`, `available.json`, `index.json`, `audit.json` and `service.json`. The Mac and Vibe copies of the handoff and comparison chart are checked against the same SHA-256 list. The publisher remains active and independent of this assistant session.

### Offshore pressure

The user's comparison was FART 02Z F12 and HRRR 01Z F13, both valid at 14 UTC on December 26. The paired grids and pressure/wind plot are in `comparison-pacific/`. HRRR is read only in this verification directory. Each model used its own native grid. HRRR wind components were rotated to true north. The lowest pressures in the sampled marine sector lay near the edge of coverage, so they should not be quoted as the cyclone's central pressure.

| NOAA mooring | Observed 02Z pressure | FART 02Z F00 | HRRR 01Z F01 | FART 02Z F12 | HRRR 01Z F13 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [46005](https://www.ndbc.noaa.gov/data/realtime2/46005.txt) | 992.9 | 1010.5 | 992.9 | 1006.1 | 975.8 |
| [46002](https://www.ndbc.noaa.gov/data/realtime2/46002.txt) | 991.3 | 1014.4 | 993.7 | 1009.8 | 999.8 |
| [46089](https://www.ndbc.noaa.gov/data/realtime2/46089.txt) | 1008.3 | 1013.8 | 1009.2 | 1007.9 | 996.0 |

All entries are in hPa. The two rightmost columns are forecasts for twelve hours later. The NOAA links roll forward. The study retained dated station files. The operational buoy input uses the previous hour's closed interval so the exact 02Z reports are external checks. The independent launch archive contained 996.3 hPa at 46005 and 995.6 hPa at 46002 at the input cutoff. The ensemble can use buoy reports in its station forecasts, but `blend_core_series` preserves the base F00. Surface interpolation uses target stations, the nearest of which are about 535 and 498 km away respectively. A 3 km output grid cannot supply those missing pressure constraints.

### Experimental buoy forecasts

The [mooring experiment](../pipeline/plains/marine_forecast.py) uses 27 historical hourly bins ending at issue minus one hour. It forecasts pressure and the two horizontal wind components at reporting sites through F18. The model keeps absent measurements missing. The private archive preparation in `marine/` takes [NDBC wind, temperature and barometer observations](https://www.ndbc.noaa.gov/faq/measdes.shtml) and [Canadian marine sensor records](https://www.meds-sdmm.dfo-mpo.gc.ca/isdm-gdsi/waves-vagues/formats-eng.html). For the Canadian files it uses pressure, wind and air temperature, checks station position and flags, and rejects disagreeing paired sensors. Wave parameters are excluded. Time, coordinates and reporting conventions differ by archive. The wind test measures sensor-height wind and has no uniform 10 m adjustment. Some Canadian records end early. Report the number of matched cases for each station.

The packed input has 26 moorings, 2,193,242 valid pressure hours and 1,957,909 wind-component hours. The fit uses 2014–23, checkpoint selection uses 2024, and 2025 through December 22, 2026 are reserved for checks. Dates December 23 onward are outside that archive. Departure from persistence, damped trend and measured reports can be evaluated without giving the model access to the operational references. The network is experimental and does not change the live surface grid.

#### Point forecast checks

The Mac completed two 5,200-step fits on its GPU in 98.75 seconds at 03:36:47 UTC. The selection used checkpoints 4,800 and 5,200. The Vibe CPU [recheck](../pipeline/plains/verify_marine.py) agreed with the GPU on all four F01–18 counts and the corresponding mean errors within 0.000001. The two controls repeat the latest report or continue the recent three-hour tendency with exponential damping. Each entry below is a mean absolute error. Wind error is the mean length of the two-component wind error vector.

| Verification window | Variable | Pairs, F01–18 | Repeat latest | Damped trend | Network | Network at F12 |
|---|---|---:|---:|---:|---:|---:|
| 2025 | Pressure, hPa | 2,261,482 | 2.512 | 2.259 | 1.473 | 1.819 |
| 2026 through Dec 22 | Pressure, hPa | 2,768,112 | 2.343 | 2.105 | 1.312 | 1.611 |
| 2025 | Wind vector, m/s | 2,228,515 | 4.139 | 4.707 | 3.041 | 3.457 |
| 2026 through Dec 22 | Wind vector, m/s | 2,557,067 | 3.881 | 4.414 | 2.791 | 3.153 |

For both fields, the combined F01–18 error was lower than both controls in all 53 and 51 seven-day groups by valid time, counting partial periods. Repeated forecasts of the same observation stay in one group. Where verifying pressure was below 990 hPa, the network's pressure error rose to 4.00 and 4.02 hPa respectively. Those are errors at reporting moorings. They say little about where the cyclone center is located.

To reproduce, start at the Vibe repository root with the FART environment. The output path must be new.

```bash
m=data/performance/fart-validation-20261226/marine
data/plains/env/bin/python -m pipeline.plains.verify_marine \
  "$m/prepared" "$m/model-v1" "$m/analysis/cpu-recheck.json"
```

The private `marine/` directory retains `prepare.py`, `fit.py`, `verify.py`, the archived fixed-station measurements, the exact model source used by the fit, and the following evidence.

| Artifact | SHA-256 |
|---|---|
| `prepared/stations.npy` | `f52f0079878b2e2cf5847615c4d3af6183d15545afd3e66589d87674434b0611` |
| `model-v1/selection.json` | `b5f379554e6f2a2bdd33e4aae741ca204800513d9baaa770facbcac27980323b` |
| `model-v1/verification.json` | `dcbe63c822aace0b8b15ad6eaddb0167dc1b10484745b1a92c36a453faaf5aee` |
| `analysis/cpu-check.json` | `5a5680f1c62a61a74942068694744185619a78333ea8cb2b504c74f0fd8dc0cd` |

#### Pressure between moorings

A second test used [NOAA OSMC drifting buoy reports](https://osmc.noaa.gov/erddap/info/OSMC_flattened/index.html) that never entered the fixed-site forecasts. The first 14 days of January, April, July, October and December 2024 were used to choose among 224 interpolation settings. The choice was locked before scoring the same dates in 2025 and 2026. A further sample covered February 1–27, March 1–28 and November 1–28 in each test year because the first check had only 12 distinct observations below 990 hPa. The pressure-only alternative uses a longer correlation length. The coupled experiment treats forecast wind directions and speeds as uncertain estimates of the local pressure gradient. It does not simulate the time evolution of a storm.

For the comparison below, each mobile report must be at a whole UTC hour, within 3 km of a FART grid center, at least 45 km offshore, at least 25 km from any fixed site and within 225 km of a reporting fixed buoy. Errors are in hPa at F01–18. The nearest-site column uses the forecast pressure of the nearest reporting buoy. All three interpolation columns use the same station forecasts. The correlation length controls how much the stations influence the estimate. The distance at which the adjustment vanishes remains 500 km.

| Sample | Unique reports | Lead pairs | Nearest | Original 270 km | Pressure 620 km | Pressure and wind |
|---|---:|---:|---:|---:|---:|---:|
| 2025 | 2,244 | 40,292 | 2.155 | 2.458 | 1.858 | 1.779 |
| 2026 | 2,680 | 48,088 | 1.722 | 1.660 | 1.521 | 1.531 |
| 2025 additional | 2,593 | 46,674 | 3.035 | 2.764 | 2.454 | 2.442 |
| 2026 additional | 2,984 | 53,118 | 2.619 | 2.355 | 2.107 | 2.059 |

The 620 km pressure setting improved on the original mapping in all four samples. Adding a wind-derived gradient had mixed results, including worse error than the pressure-only alternative during both additional samples below 990 hPa. For those two low-pressure checks there were just 12 and 59 distinct reports from one and two mobile sensors. One storm can supply many reports. Keep both methods experimental. The [offshore mapping function](../pipeline/plains/marine_interpolation.py) preserves the original pressure scale by default and accepts the new scale for controlled tests. It tapers changes near shore, preserves the land background and caps the interpolated value at the range of the predictions. This cap limits the ability to represent an unsampled center.

Study files are in `comparison-pacific/sensor-check/`. Check `plan.json`, `scores/selection.json` (SHA-256 `5322102bf1428211525d01a55dcf65fc12c3d899d44157f962a8ec09c27d5ac4`), `scores/checks-*.json` and `cold/scores/cold-*.json`. The wind test is in `balance.py`. `fixed.py` takes only the fixed-site archive. `match.py` adds the mobile verification locations and pressure measurements after forecast generation. `experiment.py` performs the selection and checks. `swath.py` writes an independent Pacific map with the longer pressure scale, with no observational outcomes in its inputs.


#### Where to resume the Pacific verification

The fixed-site forecasts for 02Z and 03Z were saved before verifying the 14Z event. At the two most affected moorings, the 02Z launch comparison gave roughly 994.4 and 993.6 hPa for the experimental mapped pressures. The mean absolute error at those two points fell from about 20.36 hPa to 1.91 hPa. Those are initial conditions at reporting sites. The center's position, the 12-hour pressure prediction and any resulting change in precipitation remain unverified. The 04Z marine research folder contains only a private station forecast. Never reconstruct an issued map from it and label it as public.

The 14Z verification is outside the agreed scope of this session. No process is waiting for those observations. If a future session resumes the check, preserve the original forecasts and use the isolated Vibe comparison directory. The fixed-station capture requires the hour to have closed and at least 70 minutes to have passed. Run the capture only once while the observations are available. If a receipt is already present, validate its digest and use that copy.

```bash
cd /home/main/weather-viewer
d=data/performance/fart-validation-20261226
c="$d/comparison-pacific"
export PYTHONPATH="$PWD"
py=data/plains/env/bin/python
"$py" -B "$c/observe.py" 2026122614
"$py" -B "$c/report.py" 2026122614
"$py" -B "$c/event.py" 2026122614
```

Only during **15 UTC on 26 December 2026**, `"$py" -B "$c/ships.py" save 15` can save that hour's rolling marine report. The program checks the provider's ending timestamp. With that saved report, use `"$py" -B "$c/ships.py" score 2026122614` and then `"$py" -B "$c/sensor-check/score_swath.py" ship-score-2026122614.json`. After that window, use a dated archive or mark the sample missing. Keep the comparison against HRRR separate from all FART training, input preparation and selection.
