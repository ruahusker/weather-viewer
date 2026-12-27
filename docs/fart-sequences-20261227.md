# Can FART put the echoes in the right place and move them correctly?

## Before scoring the radar sample

The [first study](fart-moisture-results-20261227.md) improved the size of the rain areas. The principal remaining questions are location, timing and whether the new areas are real. Adding a more expensive water transport calculation did little compared with predicting from FART's vertical profiles. A public forecast needs a benefit at a useful cost.

The [sample calendar](fart-reflectivity-sequences-20261227.json) was committed before collecting the scans. It reserves 120 separate dates in 2026, with ten per month and six separated radars per window. The times avoid the preceding two studies and an earlier radar audit by more than three hours. A storm can last longer than this gap. The 106 radar sites occur six or seven times each. Three consecutive hours at each site give 2,160 scheduled volumes. The M1 obtained 2,118, leaving 42 unavailable. Keep those gaps. For each sequence the M5 replays five archived launches. Lead times start at F13, F24, F36, F48 and F58. The next two hours use the same initialization, giving 1,800 forecasts and 10,590 available site and forecast pairs. All weather inputs are FART's own forecasts made from observations and geography. The radar files supply fixed site coordinates and verification, with no radar values in the input calculation.

## Design

1. Fit candidates only on the 2020–24 selection of the prior sample. Use the 2025 development data to choose models, calibration and physics. Code and weights will be frozen before scoring the new 2026 sequences. Keep the other 2026 radar studies separate. These are replays with FART's fixed weather models, without all transient live adjustments. Historical archives can include late reports.
2. Compare FART's release r27e and the previous `soundings` calibration with new forecasts that can see local temperature, pressure, wind and moisture patterns and their changes around the target. Separate the value of spatial information from the value of physical motion and lifting estimates. Use the same radar targets, 15 km neighborhoods for training and 3 km final maps. Exclude pressure levels below terrain from any new atmospheric features.
3. For the main comparison use 20 dBZ fractions skill at 33 km across F36–60 on observed cells. Compare the selected challenger to both r27e and `soundings`. Report 97.5% paired intervals by resampling seven-day blocks, keeping all sites, hours and methods together. Coarser and finer scales, other lead times and thresholds are secondary. Evaluate probability errors separately. A well calibrated probability field has value even if one particular synthetic map is poor.
4. Check equal-area placement, births, disappearances and retained echoes. For changes, only use locations with corresponding radar observations in both hours. Include static persistence of the forecast and the observed change for context. Review missed echoes, false alarms, strong echoes and geographic variation. A gain that relies on making large diffuse areas will not establish better placement.
5. Measure inference time and memory, including the overlap with the F84 publication deadline. Maintain the existing short-range radar method when testing the later hours. No production decision from development scores alone.

## Forecast decision before opening the independent verification sample

The [decision file](fart-sequence-lock-20261227.json) has SHA-256 `54619a265a829187b5b01801e56b3762428de13ffe8b2efe1b5a4ac81c174117`. It identifies the forecasts, the 2,118 radar volumes, 7,005 matched hour-to-hour steps, the 12 M5 network weights, the profile-only benchmark and the tested code. The M1 made the weather inputs and will generate all the maps. The earlier M5 work comprised network fitting. The analysis uses the 2020–24 training sites and 2025 development scores alone to select the method. The same radar stations can recur across years.

### Evidence on development dates

One row per site, launch and hour gives 8,230 cases in 2025. The table shows pooled 20 dBZ results on 4,938 F36–60 cases. The late FART generator sees the same local forecast weather, and each alternative sees the same random field. These are development estimates with a single texture draw. The archive of per-case results is `context/quant6.npz` (SHA-256 `2db81ff6f53b2fa755105f0c49c9a23185cef0be4a4123d50cc734dc02bb82ae`).

| Method | FSS 33 km | CSI, 3 km | Forecast area / observed | False alarms / forecast |
| --- | ---: | ---: | ---: | ---: |
| r27e | .1317 | .0411 | .255 | .8057 |
| Soundings | .1838 | .0603 | .417 | .8068 |
| Spatial profiles and parcel history with a broader SharpNet prior (P170) | .2226 | .0776 | .765 | .8339 |
| Selected synthesis, named bands during development | .2601 | .0811 | .808 | .8322 |
| Same without band orientation | .2609 | .0812 | .804 | .8316 |
| More conservative threshold | .2422 | .0759 | .665 | .8235 |
| Wider weak echo envelope | .2724 | .0844 | .938 | .8391 |

The selected configuration recovers more area than P170 and marginally lowers its false alarm ratio. It avoids the extra dry-site coverage of the widest method. Orienting the texture along weather gradients produced similar scores and fewer artificial edges per wet pixel. No evidence yet that this orientation improves position. The F13–24 development score increases from .2730 to .3806, with area ratio .985. For F36–60, when both r27e and the candidate predict echoes, trimming to the smaller forecast area gives the candidate a .0158 FSS advantage but 0.42 percentage points *lower* individual pixel precision. The field can improve at regional scales and still miss an individual town. The 35 dBZ FSS improves from .0186 to .1281, but about 92% of the candidate's predicted 35 dBZ cells miss the measured 3 km echoes. Treat precise intense cells with particular caution.

### Locked method and controls

* Predict nested 5, 20, 35 and 45 dBZ probabilities with separate heads for expected area and occurrence within a 15 km square. The selected network uses local pressure profiles, adjacent weather and recent parcel histories. Interpolate to 3 km on actual forecast centers. Where the weather supports rain, increase the expected fraction toward the conditional area given any echo. Vary the intensity using a common advected field. Give local precipitation, 700 hPa moisture and upward motion a bounded effect on texture. Limit strong echoes using SharpNet. Keep probability forecasts separate from sampled maps.
* Start a sequence with the six-step local wind spin-up from the first study. Advance the same state for consecutive hours of the same launch and site. Reset across missing steps and omit their change scores. Use the same unrotated 700 hPa wind convention as the original SharpNet tile reference for all arms. This is a sensitivity to check later, particularly in the west.
* Hold the coverage-to-map transform fixed and remove parcel histories, spatial context or both. Each control uses its own 0.17 SharpNet prior and predicted probabilities. Include an alternative using the original point profile calibration. On development dates the fast cached profile ablation used the spatial reference for the sharp core. The independent sample uses a matched profile reference for that arm. The main comparison remains the selected configuration against r27e and the original 0.235 soundings benchmark.
* Generate and hash all forecasts before reading verification values. Check every batch against the signed-off calendar. Compare the upper two rows of the table and the single selected forecast at F36–60 against exactly the same measured support. Use 8,000 paired draws of seven-day blocks anchored to the start of each three-hour window. The two primary 97.5% intervals use the 1.25% and 98.75% percentiles. Other scores are diagnostic.
* For the 20 km event use the third-highest return, requiring the full projected neighborhood to be observed. This diagnostic uses 3 km projected cells and the original FART probability. The area heads have a different target. Score them directly against observed coverage and report their calibration separately. For persistence tests also measure previously correct echoes that linger after clearing and echoes removed too soon.

No operational input, output or promotion changes with this decision. The development choice is an experiment in storm extent and movement. It cannot establish exact location skill.

## Independent results · 06:32 UTC

**Keep the new maps private for further work.** The selected method got substantially closer to the observed regional pattern in every lead group and season. Its false alarms increased and its clearing time got worse. Even the better score is low. There is no basis for precise cell locations this far out.

The M1 completed all 10,590 site, issue and hour forecasts and recorded the final manifest at 06:18 UTC. The forecast receipt digest is `6702b556a86cef96c12ec89355a808f3370a53accf9349bb72e6486440fe03c9`. It then scored every saved version on the same measured radar cells. The 6,354 primary pairs contain 45,444,813 repeated cell comparisons over 120 windows in 47 weekly blocks. They are neither independent pixels nor 6,354 different storms. The new 20 dBZ fractions skill score in 33 km squares was **0.2080**, against 0.0959 for r27e and 0.1217 for the profile calibration. The gains and their locked, paired 97.5% intervals were +0.1121 [0.0676, 0.1565] and +0.0863 [0.0548, 0.1180] respectively.

| Lead | r27e | Selected | Forecast area / measured, r27e → selected | False alarm ratio, r27e → selected |
| --- | ---: | ---: | ---: | ---: |
| F13–15 | .2894 | .4056 | .557 → .941 | .744 → .748 |
| F24–26 | .2120 | .3256 | .396 → .938 | .773 → .797 |
| F36–38 | .1439 | .2463 | .318 → .855 | .815 → .841 |
| F48–50 | .0866 | .2092 | .211 → .776 | .851 → .864 |
| F58–60 | .0501 | .1602 | .140 → .593 | .876 → .879 |

At F36–60 the new method found 230,829 of 2,210,445 measured cells with at least 20 dBZ. The baseline found 79,220. Forecasting that much more area also produced 1,407,310 false alarms versus 413,798. The 3 km critical success index rose from .0302 to .0638. At 35 dBZ the 33 km score rose from .0114 to .0648, but 94.2% of the selected forecast cells missed a corresponding 3 km measurement. Performance across the West was still weak (.0833 to .1282 at 20 dBZ), with only 41% of the observed echo area. These are replay results in radar coverage. No offshore observations are implied.

![Three fixed quantiles comparing late echoes to radar](fart-sequence-examples-20261227.png)

Of 213 late comparisons with a measured connected area of at least 100 cells and at least 100 forecast cells in both principal maps, the figure shows the 10th, 50th and 90th percentiles of the change. The circular boundaries mark the verification mask. The scores above include all cases. When both methods had echoes, retaining only the strongest equal number of cells at each site left a +.0144 [.0060, .0230] advantage in 33 km score on 714 pairs at 20 dBZ. Exact precision changed by −0.48 percentage points [−1.15, +0.12]. The different support means those changes cannot be subtracted from the main result to allocate a percentage of credit.

### What matters most

* On the same cases, a sharp map with the broader prior (P170) scored .1835. Synthesis added .0245 [.0113, .0352]. With the new synthesis, a local point forecast scored .1892 and adjacent profiles .2018. Adding parcel history to adjacent profiles gave +.0062 [−.0024, .0163]. Band orientation changed the score by −.0007. The expensive trajectory calculation has yet to show a clear gain over spatial weather alone. Raw area and occurrence probabilities have similar Brier scores to the simpler calibration.
* The 4,203 late paired steps showed better regional correspondence for first appearances (.0752 to .1595) and departures (.0751 to .1580). At the same time, the gain over holding each method's **own** previous image still was just .0008 [−.0061, .0073] for the selected method. The data do not establish better one-hour steering.
* An additional [common-hit check](fart-sequence-common-20261227.json) restricts prior forecasts to cells that both versions got right. Among 30,643 hits that stayed wet, retention rose from 44.7% to 63.0%. Among 17,880 that cleared, the proportion incorrectly staying wet also rose, from 40.7% to 53.6%. At previously dry cells where both methods started dry, the new method found 4.77% of new echoes versus 1.25%, and false initiation rose from 0.36% to 1.71%. This is why persisting more echoes is insufficient.
* [Full scores](fart-sequence-scores-20261227.json) contain the two primary tests and descriptive breakdowns. Other intervals use paired 95% weekly draws and are exploratory. The score matrix SHA-256 is `863f3b370cb9333f752d2e9663f06636db70def6d019a8e299c506d3474693f1`. Regenerate with `sequence_report`, `sequence_common` and `sequence_figure` from the Vibe study folder `independent/`. Both hosts retain the forecast batches and observations. After verifying the copies, I recorded the M1 intermediate forecast inventory in `retired-replay-2026.json` and removed only those regenerable 10,590 tile caches, returning about 14 GiB to the M1.

## Next comparison

The [additional calendar](fart-following-dates-20261227.json), SHA-256 `d0aafedf62de58954ffa65959289b398e260190bbdfc26bee923e18af9351106`, reserves 120 other three-hour sequences. The 106 sites occur 11 or 12 times each. All target times avoid the earlier studies and this sequence study by more than three hours. A weather system may still appear in both samples. Fewer December dates remain available. Use these 3,600 scheduled volumes only for evaluation. Select any revised physics and map method on development data, then fix the forecasts and compare with both the previous candidate and r27e. The main endpoint is still F36–60, 20 dBZ, 33 km. Test clearing on common hits, dry areas, probabilities, intense cells and computing cost. Keep short-range tests separate.

## Second sequence study in progress

The three-hour [second calendar](fart-following-dates-20261227.json) reserves 120 separate 2026 periods with ten stations each. It uses the issue and the next two forecast hours at lead windows 13–15, 24–26, 36–38, 48–50 and 58–60. The M1 acquired 3,512 of 3,600 requested radar samples. Do not use availability to select forecasts. Forecast every location at all three hours and exclude unverifiable locations only at scoring. Keep these outcomes out of training, selection and forecast code.

To choose a rule, first replay pairs of **2025** forecast hours 23–24, 35–36, 47–48 and 59–60. `earlier_scans` obtained the preceding radar volume for 1,644 of 1,646 planned measurements. The two missing volumes were UDX at 21 UTC on 20 August and DGX at 13 UTC on 9 October. `episode_labels` validated geometry and scan times before joining the measurements with the original development targets. M1 and Vibe copies of `episodes/observed/paired.npz` have SHA-256 `98faf03b234c268a91b66e7197f9659c9a2ff73ad793fc62ea67a91a28ff9811`.

`episode_weather` calculates the forecast pressure profiles needed for the trajectory at −6, −3, −1 and 0 hours relative to each valid time, all from the same launch. It reuses the histories across consecutive leads. All 106 projected antenna centers matched the original development geometry. The final forecast in each of 20 pairs at five sites reproduced the previous weather grids, scoring inputs, motion, moisture and spatial tensors exactly. `episode_cache` verifies further comparisons while running, generates a single moving noise field per sequence and records weather and predicted maps separately from the radar observations. The M1 started the 6,584 pairs at 07:48 UTC using one CPU thread and Metal for the networks. Each chunk has a receipt for resumption. No additional service or timer is required.

### Separating wind errors from echo growth

* `episode_pairs` joins only the specified development forecasts and 2025 observations at matching antenna centers, lead times, and issue times. The full comparison checks forecast hashes. The new 2026 study remains closed.
* `storm_motion` rotates the FART wind profile into map coordinates using the projected grid derivatives. It omits pressure levels below the terrain. `transport_test` carries the **earlier measured echo** one hour with each trial wind, for diagnosis only. Its 15 km fractions use fully measured neighborhoods at the target and at every upstream point across the alternatives. This deliberately loses cells near the radar footprint boundary. The score answers how well the predicted wind steers a known storm. It has access to earlier radar that the F36–60 issue could never have seen. Keep it separate from forecast verification.
* `storm_synthesis` uses **only forecasts** from the same launch. It calculates how the available moisture and precipitation support change along the steering current. A smooth weight prevents new artifacts at stencil boundaries. Versions vary sensitivity to moisture loss, ascent, advection and storm texture. `storm_dev` measures the actual forecast maps and the change from keeping each method's previous frame. It records hits, new echoes, clearing, retention, and persistent dry areas on common earlier predictions. All versions remain private.

### Paired 2025 development replay

On 27 December the M1 completed all 6,584 forecast pairs. There were 6,576 pairs with two usable radar times, representing 1,644 different observed episodes each examined at four leads. The M1 receipt in `episodes/dev/receipt.json` has SHA-256 `cfb03cb118490ea59c80af6e7e4a67cc6eb872064e8e3be5b594876635899796`. The heat stress on the other Mac is a reason to leave that host out until it is available on AC with the lid open and no thermal warnings.

The steering diagnostic compared the previous radar scan shifted with a **forecast** wind against the next scan. The numbers are pooled fractions skill for 15 km neighborhoods on 26,170,754 cells with full support. The level called upper weights above-ground 700, 500 and 400 hPa winds by 1, 2 and 1, then rotates the vector into grid coordinates. Speeds are fractions of that vector. These measurements suggest different motions for weak background returns and stronger cores. They do not measure FART forecast skill.

| Threshold | Stationary scan | Current steering | Best on this sample |
| --- | ---: | ---: | --- |
| 5 dBZ | 0.8626 | 0.8420 | 0.8626 stationary |
| 20 dBZ | 0.6696 | 0.7041 | 0.7081 at 55% of upper wind |
| 35 dBZ | 0.4599 | 0.5684 | 0.5880 at 90% of upper wind |

The next table is a different experiment. Here every forecast is generated from initialization-time data. Scores use the 4,932 pairs ending at F36, F48 and F60 and the 20 dBZ threshold. The FSS neighborhood is 33 km. Area is forecast divided by measured echo area. The last two columns evaluate grid cells that were both predicted and observed to change between these consecutive hours.

| 2025 development variant | FSS | CSI | False alarm ratio | Area | Onset CSI | Clearing CSI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| r27e | 0.1297 | 0.0407 | 0.8112 | 0.2613 | 0.0165 | 0.0144 |
| Original sequence challenger | 0.2581 | 0.0807 | 0.8333 | 0.8109 | 0.0311 | 0.0291 |
| Same recipe with flow | 0.2588 | 0.0811 | 0.8327 | 0.8123 | 0.0309 | 0.0292 |
| More organized texture, stronger drift | 0.2789 | 0.0864 | 0.8406 | 0.9971 | 0.0332 | 0.0316 |

The full-area adjustment in the last row gives better coverage while increasing the proportion of false alarms. On cells correctly forecast wet by both it still kept 65% wet when observed radar cleared. It would be premature to promote. Evidence under `episodes` includes `transport-0-1.npz` and `storm3.npz`. The common-hit counts must be divided separately for each pair of competitors. The overlap population differs by competitor.

### Learning the lifetime of a storm

`storm_labels` retains 1,766,904 neighborhoods with at least 20 of 25 cells jointly measured at the earlier and later times. The outcome counts distinguish continuing dry weather, new echoes, clearing and sustained echoes. `storm_fit` estimates coverage plus separate responses for formation and survival. Inputs come from the same FART issue. Earlier radar is used only in defining the targets. Development estimates use four alternating groups of four-week blocks. Training excludes both the scored weeks and one adjacent week on either side. Both hours of each sequence use the same excluded block.

At 20 dBZ the late-hour unconditional Brier score was 0.038651 before recalibration, 0.038454 with local forecast features, 0.038498 with the pressure column and 0.038619 with added motion terms. Lower is better. The conditional fits are useful for shaping a forecast. Scoring them after revealing whether a cell was already wet would give an unfair advantage. `storm_response` and `storm_trial` test the full maps with that information withheld. `storm_flux` additionally tests a one-hour transfer of forecast cloud support with faster motion for stronger cells, accounting for changes in the wind along the path. No rendered return is fed back into the next map. These studies do not touch the 2026 radar holdout.

The first full trial used the four folds for all 6,576 pairs. On the 4,932 later pairs the `sector` version gained in CSI from 0.0807 to 0.0870, FSS from 0.2581 to 0.2661 and lowered the false alarm ratio from 0.8333 to 0.8306. It left 4.63 percentage points more stale echoes on common earlier hits than the first challenger. The `weak` version reduced stale echoes by 1.70 points but lost 2.16 points of useful retention. The first 987-pair later-hour motion pilot reduced coverage and lost FSS relative to carrying its own earlier field forward. Treat all of these as development diagnostics. Before considering release we want better clearing without suppressing still-active areas, more accurate timing, and confirmation on the untouched calendar.

Reproduce the two main comparisons with the following commands after building `episodes/dev`, `episodes/observed`, the 2025 transition labels and the corresponding fits. The two commands require fresh output paths. `storm_trial --flux` uses transport. The scripts record the source and weight digests with each result.

```bash
D=data/performance/fart-moisture-20261227
P=data/plains/env/bin/python
"$P" -m scripts.fart_moisture.storm_trial "$D/episodes" "$D/episodes/results-replay.npz" --variants thermal move detail weak sector
"$P" -m scripts.fart_moisture.storm_trial "$D/episodes" "$D/episodes/transport-replay.npz" --step 5 --flux
```

## Learning motion and clearing from pairs · 10:00 UTC

The follow-up uses 6,576 pairs of 2025 FART forecasts and radar scans. They cover 1,644 site and time pairs, with four forecasts for each storm. In this sample 4,932 pairs are in the late group, ending at F36, F48 and F60. Four alternating groups of four-week periods, with adjacent weeks withheld from fitting, test new versions before a separate [2026 comparison](fart-following-dates-20261227.json). Forecast variables include the FART pressure columns and their changes, terrain, 700 hPa steering, humidity along the flow, and texture already simulated by FART. Observations at either end of the interval are targets only.

The `storm_limits` tests use the 2025 fit from `storm_fit`. Their `storm10.npz` results are mixed. Compared with the first challenger, `ring` raises 20 dBZ FSS from .2581 to .2745 and CSI from .0807 to .083, at the cost of another .007 in false alarm ratio. `clear` reduces lingering echoes by 4.6 percentage points on common initial hits while losing 5.4 points where the rain continued. Neither resolves the timing problem.

A separate trial learns growth and erosion directly. It optimizes neighborhood placement, grid cell matches, formation and decay from two consecutive forecasts and two radar images. The tensor manifest is `5910ba44d05c96d014792d4c7126eff22896f9f877087dbf383d8618decb10b7`. Every observed cell inside the verification annulus is included. A missing observation is excluded. For development speed, these are cropped 3 km predictions before cleanup and after half-dBZ packing of the control. Returns at or above 35 dBZ are protected. Final comparisons must use native precision and cleanup.

The first five-epoch fit, `lifetime-1`, lifted the 5 dBZ FSS from .324 to .531. Its area was 2.12 times the observed area. It lost 20 dBZ placement skill (.258 to .248) and increased false alarms (.833 to .857). Subtracting up to 4 dBZ from the weaker echoes did not repair both losses. Do not release this fit.

```bash
"$P" -m scripts.fart_moisture.echo_training "$D/episodes" "$D/episodes/tensor-1"
"$P" -m scripts.fart_moisture.echo_fit "$D/episodes/tensor-1" "$D/episodes/nets/lifetime-1" lifetime --epochs 5
"$P" -m scripts.fart_moisture.echo_validate "$D/episodes/tensor-1" "$D/episodes/nets/lifetime-1" "$D/episodes/storm11.npz"
```

The M1 repeated the 2025 out-of-fold study with a stronger false alarm cost, `focused`. On F36–60 the linear version reached .2483 FSS and .8465 false alarm ratio. Adding 12 hidden units and two epochs yielded .2400 and .8485. Restricting the linear variant to local predictors (`--context point`) gave .2541 and .8398. The first candidate scored .2581 and .8333 on those same pairs. None of the three outperformed it. False alarm cost alone does not discriminate enough between clearing and continued precipitation. The 2026 verification windows remain unopened.

## Testing light and moderate echoes separately · 11:37 UTC

The 2025 radar pairs expose a problem with using one score to choose an entire map. There is some value in the predicted extent of a storm system, even on a day when the locations of the heaviest cells are uncertain. At F36–60 the public algorithm simulated only 17.6% of the observed 5 dBZ area and 26.1% at 20 dBZ. Increasing the area unconditionally would also increase false alarms. The 5 dBZ threshold includes very weak returns which need not be rain reaching the ground.

The [development simulations](../scripts/fart_moisture/cell_trial.py) separate the weak envelope from the moderate rain and constrain the stronger cores. The table covers the same 4,932 forecast pairs at F36, F48 and F60. The last two columns give changes in percentage points relative to r27e. Both methods in a pair had to forecast the correct echo initially. A smaller lingering rate and a larger retention rate are preferable.

| 2025 version | 5 dBZ FSS | 20 dBZ FSS | 20 dBZ CSI | 20 dBZ false alarm ratio | Area ratio at 20 | Lingering change | Retained change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r27e | .157 | .130 | .041 | .811 | .261 | 0 | 0 |
| First private candidate | .324 | .258 | .081 | .833 | .811 | +17.9 | +18.6 |
| Broader coverage (`loose`) | .579 | .274 | .091 | .831 | .978 | +26.4 | +25.9 |
| Protected cores (`cool`) | .546 | .206 | .062 | .821 | .486 | +2.8 | 0.0 |
| Discontinuous rain (`film`) | .557 | .189 | .058 | .806 | .398 | +1.9 | +0.4 |
| Reduced coverage (`tight`, layers) | .556 | .174 | .054 | .802 | .346 | −2.2 | −2.3 |

The first result for `cool` on every fifth case looked better for clearing. It did not hold up across all development cases. The hashes of `storm21.npz` and `storm23.npz` are `2ae74f233cb4cbf7cef4b80f89b1a2a638983460452506c2ead5c79e314b58b6` and `f2f4c8f67d239c92e8c275a26de63624898c2ec41b0f0044b3a9da01f1790780`. All results in this section are for method development.

A [private national replay](../scripts/fart_moisture/margin_national.py) of 10Z F13–15 found that an extra correction to the edge of existing FART echoes can use the original SharpNet run. On the three hours the new work cost about 1.5–1.7 CPU seconds per frame, plus data preparation. All 35 dBZ cores were identical. The northeastern fringe gained a broad area of weak returns in a visual check. This raises a risk of joining separate regions into one rain shield. A distinct [orientation experiment](../scripts/fart_moisture/storm_axis.py) uses the same pressure-profile derivatives as the original project. It follows the [horizontal frontogenesis convention](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.frontogenesis.html) to test whether strengthening temperature gradients, convergence and warm advection can better organize these weak echoes. Calculations exclude layers below terrain. None of these changes are enabled in production.

## Keeping the original storm cores · 11:51 UTC

The [margin trial](../scripts/fart_moisture/storm_refresh.py) held every predicted return of 35 dBZ or stronger fixed. It also prohibited adding any above that level. On the 4,932 late pairs in 2025, the `patch` experiment raised FSS for 5 dBZ from .157 to .561 and for 20 dBZ from .130 to .182. At 20 dBZ, CSI rose from .041 to .057 and the false alarm ratio fell from .811 to .799. The paired interval for the change in false alarm ratio includes zero. Among initially correct 20 dBZ returns common to this experiment and the public algorithm, it left 5.0 percentage points more echoes in areas that cleared and retained 4.4 points more in areas where precipitation continued. The net ability to distinguish those two outcomes did not improve. The development archive is `storm24.npz`, SHA-256 `7b3be38c0a11beb08ffe9185bd30b5b5a69d1d8f206e7f6b4edf3564f8743f1f`.

The [thermal band trial](../scripts/fart_moisture/storm_bands.py) tests a new direction and forcing term. In the separate 10Z F13–15 full-grid replay, 5 dBZ coverage at F13 grew from 197,613 cells to 239,270. At 20 dBZ it went from 94,663 to 122,005. This is a change in predicted area, with accuracy still unknown. All protected storm cores were identical after packing. With three field models, the added steps for one rule cost up to about 2.1 CPU seconds per hour in this small replay. See `$D/margin/bands-1` and `$D/figures/margin-bands-1-13-all.png`.

The [joint-outcome network](../scripts/fart_moisture/echo_joint.py) uses paired radar images to label four possible outcomes in a grid cell. It estimates continued dry weather, formation of a new echo, clearing, or a continuing echo. It only sees weather predicted by FART for the hour being forecast. Neither radar image, any alternate rendered image, a station ID nor the answer to whether it rained during the preceding hour can enter. The 2025 development sample has 1,766,904 squares with at least 20 paired measurements on the 5 by 5 grid of 3 km cells, representing 43,874,536 valid cell comparisons per threshold. All 20 dBZ labels matched the earlier logistic study exactly. Removing the unavailable alternate image fields reproduced all training predictors on 28 checked frames. Scores on prior-wet or prior-dry points measure conditional skill with the true initial state known only to the scorer. Check both unconditional placement and realistic timing before considering use in the viewer.

## What did the atmospheric terms add? · 12:00 UTC

On all 4,932 late pairs in `storm25.npz`, `thermal` reached .197 for 20 dBZ placement and .810 for false alarm ratio. The matched control `omit` removes the frontal forcing and directional filtering. It recorded .198 and .809. At 5 dBZ, scores were .491 and .492 respectively. The specific frontal calculation made no material improvement in these aggregate measures. Against r27e, the thermal rule increased lingering moderate echoes by 7.8 percentage points, with 7.2 points more retained in continuing precipitation. Do not ship this rule. The archive digest is `6851877cf47a441faa14723ca1fe860cd3768a54633c8043f7dc9e9a3219cb4b`.

The M1 trained [paired classifiers](../scripts/fart_moisture/echo_joint_fit.py) on its GPU. Four out-of-period folds excluded the neighboring weeks. The development-only score below is relative reduction in Brier score. The baseline uses the frozen spatial output with a fixed rule for association between consecutive hours. The prior-wet and prior-dry scores both use radar to select evaluation cells. A positive number favors the fitted classifier. These scores say nothing directly about the area of echoes drawn on a map.

| Inputs | Hidden units | 5 dBZ | 20 dBZ | 20 dBZ on prior-dry cells | 20 dBZ on prior-wet cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| Point | 0 | +0.01% | +0.49% | +0.28% | +1.83% |
| Point | 12 | +0.10% | +0.24% | +0.03% | +2.08% |
| Pressure column | 12 | −0.54% | −1.01% | −0.38% | +0.83% |
| Column and transport | 0 | −0.29% | +0.27% | +0.15% | +2.15% |
| Column and transport | 12 | −1.04% | −2.17% | −0.63% | +0.18% |

Use the simpler point adjustment as the first [map experiment](../scripts/fart_moisture/echo_evolution.py). Its inputs already include coverage calculated from full FART atmospheric profiles and their spatial gradients. The additional explicit columns in the bottom three rows provide new inputs only to the final adjustment. In `$D/episodes/thermal`, `point-0-1.npz` and `path-0-1.npz` are the seven-epoch linear fits and the three files with 12 hidden units use nine epochs. Each contains 4 out-of-period fits and one fit to the entire development sample. Only the latter is eligible for new dates. Keep verification data for the [2026 study](fart-following-dates-20261227.json) closed.

## Learned onset and clearing · 12:30 UTC

The [joint transition trial](../scripts/fart_moisture/echo_evolution.py) uses estimates of the probability of rain at adjacent hours, new echoes given a previously dry location and survival given an echo. These are unconditional on future radar. Only the current FART issue supplies predictors. All variants leave every pixel at or above 35 dBZ in the public forecast unchanged. They cannot create a new 35 dBZ return.

Development sample of 4,932 pairs at F36, F48 and F60, using all four time splits. FSS uses 33 km neighborhoods. “False count” gives the **number of false cells divided by the original number**. The false alarm ratio can fall at the same time the number of false forecasts rises. Retained and lingering changes are in percentage points at 20 dBZ.

| Version | 5 dBZ FSS | 20 dBZ FSS | 20 dBZ CSI | 20 dBZ false alarm ratio | 5 dBZ false count | 20 dBZ false count | Retained | Lingering |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| r27e | .157 | .130 | .041 | .811 | 1.00 | 1.00 | 0 | 0 |
| First private candidate | .324 | .258 | .081 | .833 | 2.16 | 3.19 | +18.6 | +17.9 |
| `fast` | .496 | .176 | .054 | .799 | 2.95 | 1.28 | +3.0 | +2.2 |
| `middle` | .500 | .178 | .054 | .803 | 3.01 | 1.32 | +2.0 | +1.5 |
| `lean` | .464 | .170 | .051 | .800 | 2.62 | 1.22 | +1.2 | +0.5 |

A matched block interval for the FSS difference at 20 dBZ for `lean` was +.019 to +.062 at 95%. Its false alarm ratio difference interval was −.029 to +.006. These are exploratory since the parameter choices used the same dates. The archive is `storm27.npz`, SHA-256 `023e48c9267aab0f14486fe642f12ef18d955f69fff9a982820bf6faf03e1801`. Public forecasts were unchanged.

[National replay](../scripts/fart_moisture/margin_national.py) using `--evolution point` on 10Z F13–15, 24, 36, 47–49, 59 and 60 averaged 2.22 added CPU seconds per hour for `middle` including field prediction. Maximum process memory reached 2,931 MiB. The images still had too much fine-scale rain off the Atlantic coast. Private archive `$D/margin/ev-1`. At F13, the number of national cells at 5 dBZ went from 197,613 to 229,284, and at 20 dBZ from 94,663 to 115,058. The 10,558 cells at 35 dBZ and 569 cells at 45 dBZ were identical to the original. Forecast area alone is insufficient to judge accuracy.
