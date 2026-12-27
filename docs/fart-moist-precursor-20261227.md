# Physics before FART generates reflectivity

**Development only · 27 December 2026 · UTC**. Vibe publishes r29a. The earlier F04–12 work has its [own comparison and limits](fart-cell-placement-20261227.md#additional-storm-placement-check). This experiment asks whether spending more time on the atmosphere before producing F13–60 gives better rain placement or development.

**Decision at the end of the study.** Keep r29a on the site. The M1 can provide the national 6 km, 12-layer atmosphere ahead of the F13–60 generator in the [timing replay](#delivery-and-time-budget). The [independent recount of development scores](#independent-recount) found too many extra false echoes for F24–35. Forecasts without the new solver almost matched the guided version. [Aggregate evidence](fart-precursor-results-20261227.json) includes rejected methods, timing, weather checks and report hashes. No independent weather test was opened for this candidate.

## Position in the forecast

1. Assemble FART’s own surface and upper-air observations and run its preliminary station and sounding forecast. All valid hours come from the same launch. No later measurements, external analyses, model products or model forecasts enter the inputs. The tests below start from saved outputs of that first step. They do not replace the initial analysis.
2. Project the provisional profiles to the national mesh and integrate the new [hydrostatic solver](../scripts/fart_analysis/moist_model.cpp) from F00. Carry pressure, two wind components, potential temperature, vapor, cloud water and falling condensate between hours. Relax toward the changing same-launch guidance, interpolated in time from three-hour anchors. Adjust winds to pressure differences, transport heat and water with the air, allow ascent, latent heating, evaporation, fallout and entraining convective plumes with compensating return flow.
3. Keep the resolved ascent, plume energy, water transfer, cloud and rain budget, pressure response and confidence at each output time. Make each lead available independently. In the retrospective test the extra channels enter a small spatial network before the existing 3 km sharpener. The weather conditioning can change. The sharpener, its noise, support function and filtering are fixed. This first experiment leaves the generated image intact. The [subsequent combinations](#combining-the-two-forecasts) also test how much of a second generated field to retain.
4. Score generated samples directly against quality-controlled measured Level II reflectivity, withholding whole forecast dates and all associated verification hours from their fits. The 2025 archive is development data. The separate [external scorecard](fart-cell-placement-20261227.md#independent-scorecard) is only for comparison.

**Limits.** The base test uses 12 equal pressure-mass layers between each local surface and 250 hPa. Interpolation uses the actual surface pressure and height, omits buried pressure levels and never uses the viewer’s extrapolated values. The original air inputs still provide only eight pressure levels. The model has approximate momentum advection, a terrain-following pressure correction about FART’s background, open edges with a relaxation zone and no independent nonhydrostatic vertical momentum, detailed ice categories, radiation or evolving soil model. Faster fall speeds in warm air are only a bulk approximation. The parcel calculation parameterizes deep convection. The rain output is an experimental water flux. Keep it out of displayed QPF. Running this at finer spacing alone cannot supply unobserved individual cells. Background reading on the physical distinctions includes the [NCAR dynamics description](https://www2.mmm.ucar.edu/wrf/users/docs/technote/v4_technote.pdf#page=24) and [NCAR convection guide](https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/physics/cumulus.html). The implementation and forecasts here are local to FART.

## Measurements on the M1 Pro

16 GiB M1 Pro, eight CPU threads, C++20. The Apple GPU was not needed for these timings. The run begins after loading the compiled kernel with the station files already on the Mac. The times include national projection, setup, integration, per-hour diagnostic checks and any local output indicated. They exclude generating station predictions, transferring files across the network, ML sampling, drawing maps and publication. The national grid is the same fixed extended domain at all spacings.

| Case | Setup | F01 | F13 | F36 | F60 | Peak resident memory |
|---|---:|---:|---:|---:|---:|---:|
| 3 June 2025 18Z, 12 km, saved fields | 12.4 s | 15.5 s | 51.7 s | 121.6 s | 194.5 s | 1.16 GiB |
| Same case, 6 km, saved fields | 47.9 s | 71.1 s | 345.0 s | 865.7 s | 1,408.5 s | 2.745 GiB |
| Same case, 6 km, 24 layers, saved fields | 48.4 s | 95.1 s | 645.8 s | 1,700.6 s | 2,803.2 s | 3.25 GiB |
| Same case, 3 km, 12 layers, saved through F03 | 46.7 s | 214.0 s | — | — | — | 3.84 GiB |
| 3 January 2025 02Z, 12 km, summary only | 12.4 s | 15.5 s | 50.6 s | 117.9 s | 188.6 s | 1.17 GiB |

At 12 km, 116,723 atmospheric columns × 12 layers × 200 advances per forecast hour × 60 hours gives 16.81 billion layer updates. At 6 km, 466,870 columns × 12 × 400 × 60 gives 134.46 billion. The June 6 km integration itself took 1,341.63 seconds, just over 100 million layer updates per second. Maximum local hourly water residual was .000466 mm including explicitly accounted boundary transport and nudging. Maximum transport Courant number was .102 rounded up. The June 12 km residual stayed below .00024 mm. These are numerical checks, separate from forecast skill.

With 24 layers at 6 km the solver performed 268.92 billion layer updates. Integration took 2,720.4 s. Maximum hourly water residual was .000431 mm, maximum transport Courant number .113 rounded up. The number of grid-hours reaching .1 mm dropped to 942,121 and peak rain to .793 mm. Increasing vertical resolution changed the water budget substantially. The input soundings still have the same number of observed or predicted levels.

The 3 km, 12-layer test stopped as planned at F03 in 542.07 s. It took 491.43 s to integrate three simulated hours at a 5 s step. Extrapolating just that integration to 60 hours gives 164 minutes before full setup and outputs. This is an estimate from three hours. The older fast 3 km diagnostic did much less work.

**Scheduling.** A 20Z publication on Vibe took 3,007.5 seconds of an approximately 3,450 second budget. A serial 23.5 minute wait before starting to render would exceed the budget. Instead send a single same-issue station bundle to M1 as early as possible. Calculate F01–12 while Vibe handles radar and shorter forecasts. Transfer each later lead as soon as its diagnostics pass. A release would need a sealed issue ID, input, source, grid and weight digests, a finite-value and water-budget check and an explicit deadline with original r29 behavior on missing or invalid input. Never borrow the preceding run’s physics. No service or timer has been changed here.

### Failed starts and interpretation

- The initial unsmoothed run crossed the wind stability guard near a 3,719 m Sierra grid point at F04. Save the failed source under `moist/v0`. Momentum advection, consistent surface-mass smoothing after interpolating only valid levels, and a limit on how much rain can evaporate corrected this instability. The executable stops on an unstable step.
- A June run with the corrected terrain treatment but no convective parcel was almost dry. In 183.15 s it reached F60 with just four grid-hours at or above .1 mm and a peak .139 mm/h. Its earlier source is retained under `moist/relief-src`. The parcel version reached 390,469 such grid-hours at 12 km and 1,531,867 at 6 km. Peak hourly proxy amounts were 1.077 and 1.281 mm. January 12 km produced only 2,481 and peaked at .272 mm. These totals describe the solver alone. Do not infer superiority from producing more water.
- The first training assembly stopped on missing 700 hPa humidity and vertical motion. Zero standardized increments and a presence flag now represent unavailable levels. The 850 hPa temperature and shear lack a reliable terrain flag in this archive. Omit both from the new network. The production control remains identical in construction.

## First paired development experiment

Two M5 workers ran 135 full-domain 30 km integrations from F00 to each last requested hour across 24 dates in 2025. The archive contains 11,664 radar-site maps in 3,888 three-hour windows. It took approximately ten minutes. Networks with identical capacity predict the measured 20 and 35 dBZ echo fraction of a 15 km square. The control uses FART weather, observed-station-based rain-band predictions and previously learned FART probability channels. The second also uses the 12 standardized features from the new model. Both use two seeds and three disjoint groups of launch dates. No verifying hour of a held-out group enters training for that group. Retain 25×25 samples on the same 15 km forcing grid. Each sampled 128×128 result uses FART’s 3 km grid.

| Coverage MSE | 20 dBZ, weather only | 20 dBZ, with physics | Physics change and 95% paired date interval |
|---|---:|---:|---:|
| F13–35 | .028815 | .029101 | +.000287 [.000032, .000607] |
| F36–60 | .034773 | .034947 | +.000174 [−.000048, .000402] |

Smaller errors are better. At 35 dBZ the changes were +.000041 and +.000021 and both intervals spanned zero.

### Results after drawing echoes

[Precipitation conditioning](../scripts/fart_analysis/moist_issue.py) modifies rain chance and mean rate according to the predicted wet and core fractions before the frozen generator runs. There were 11,454 matched forecasts and 210 missing radar matches. MPS re-batching gave 73,714 floating-value differences in roughly 191 million control cells, with **zero** changes at the 20 dBZ threshold. Use the jointly generated control for the comparison. Figures below use 33 km FSS20 and 35 dBZ core matches within 24 km.

| Hours | Maps | Condition | FSS20 | Extra false cells per 1,000 clear | Change in one-hour lingering | Core hits |
|---|---:|---|---:|---:|---:|---:|
| F13–35 | 5,613 | r29 | .1580 | — | — | 302 |
| F13–35 | 5,613 | Learned weather | .2570 | +14.62 | +16.01 points | 827 |
| F13–35 | 5,613 | Learned weather plus physics | .2484 | +15.05 | +15.25 points | 819 |
| F36–60 | 5,841 | r29 | .11273 | — | — | 122 |
| F36–60 | 5,841 | Learned weather | .17118 | +10.60 | +12.46 points | 378 |
| F36–60 | 5,841 | Learned weather plus physics | .17106 | +10.56 | +10.79 points | 415 |

**Reject both versions.** Of 16,032 later observed cores, the physics version matched 415 while issuing 3,174, versus 122 from 751 issued by r29. The apparent FSS improvement depends on the much larger area. Equal-area skill fell by .00176. The false fraction at 20 dBZ rose .269 points and lingering after two hours rose 7.50 points. The limit is 3 additional false cells per 1,000 radar-clear grid cells. The isolated late FSS contribution of the physics was −.000118 [−.00980, .00954] by paired weather week. Changes to protected strong cores and F13–15 are also ineligible for routine promotion. The larger calculation is useful for testing a new mechanism, but this way of feeding it to the generator does not justify the extra scheduling risk.

## Reproduction and working files

Use the existing private workspace `data/performance/fart-moisture-20261227/analysis-20261227` on Vibe. M5 uses `~/plains-m5/research/fart-moisture-20261227/results/analysis-20261227` and M1 uses `~/plains-ai/research/fart-moisture-20261227/results/analysis-20261227`. In the commands below `$J` points to that host’s workspace and `$P` to its environment Python. Start in the host’s research code root with the same modules and environment as [the wind and moisture replay](fart-wind-moisture-20261227.md#where-the-experiment-runs). Keep the existing manifests immutable. Use a new directory for any different recipe.

```bash
export WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1
"$P" -m scripts.fart_analysis.moist_run "$J" plume12
"$P" -m scripts.fart_analysis.moist_run "$J" plume6 --km 6
"$P" -m scripts.fart_analysis.moist_run "$J" deep6 --km 6 --layers 24
"$P" -m scripts.fart_analysis.moist_run "$J" winter12 --issue 482186 --no-save
"$P" -m scripts.fart_analysis.moist_run "$J" june3 --km 3 --end 3
# Run each archive command twice, with separate stripe values 0 and 1.
"$P" -m scripts.fart_analysis.moist_archive "$J" plume30 --stripe "$STRIPE"
"$P" -m scripts.fart_analysis.moist_learn "$J" plume30
"$P" -m scripts.fart_analysis.moist_issue "$J" plume30
"$P" -m scripts.fart_analysis.moist_verify "$J" plume30 --workers 4 --receipt "$FORECAST_SHA"
"$P" -m scripts.fart_analysis.moist_tight "$J" paired12 --stripe "$STRIPE"
"$P" -m scripts.fart_analysis.moist_resolution "$J"
"$P" -m scripts.fart_analysis.moist_compare "$J" --receipt "$PAIR_SHA"
"$P" -m scripts.fart_analysis.moist_train "$J"
"$P" -m scripts.fart_analysis.moist_apply "$J" issue --receipt "$LEARN_SHA"
"$P" -m scripts.fart_analysis.moist_apply "$J" review --receipt "$APPLY_SHA"
```

Use the forecast or fit SHA printed by the preceding command. The original 30 km learning receipt is `40f8a2562bc3b7e706656cfbb540b8d1d61524134b0d7a4793056f0fbc1c98ab`, the issued receipt is `8e5718a2dae6014eaabafd9f6f8795c1d57220c909a632ee2697b832cc3415f3`, and the review report is `2b46065872c71919a8feb11cfa41977a4b036966243c028fd93eba94ee1a5635`. Preserve raw and development data outside Git. Vibe holds small receipts and summaries. The as-issued maps and learned parameters stay on the Macs.

## Conditioning learned through the sharpener

A second [training routine](../scripts/fart_analysis/moist_train.py) uses the gradient of map errors through a frozen copy of FART’s generator. [Two small networks](../scripts/fart_analysis/moist_response.py) see the same 15 km FART columns. The 12 physics features are zeroed for the weather-only control. The networks never see generated pixels, noise or verification coverage as inputs. The training loss uses measured 20 dBZ hits, nearby echoes, false coverage, one- and two-hour clearing and continuation, plus 35 dBZ and area-change penalties. It discourages wiping out whole maps. The first synthetic check simulated removing two entire frames and triggered that penalty. A separate local clearing example exercises the intended change. The correction keeps conditional rain intensity fixed, preserves F13–15, ramps in through F21 and has an explicit bound.

Each fold uses two seeds, four epochs, six three-hour sequences per batch and the same 24 dates and disjoint verifying times as before. 1,549 of 3,888 triplets had enough initial rain chance or rate for useful gradients. Every triplet is still predicted and every available radar scan is scored. Use the [ordinary generator implementation](../scripts/fart_analysis/moist_apply.py) to evaluate withheld predictions, with the same weights, weather and noise.

Numerical check before issuing the second experiment found different coordinate rounding between OpenCV remapping one mask channel and two values on partial cells. The learned treatment now uses the same separable weights for numerator and denominator during both fitting and application. On the 30 km dynamics archive all 11,664 × 625 forcing centers had at least .99 physical support. No production code changed. The synthetic checks cover partial masks and isolated valid centers. The M5 forward and derivative check on simulated weather reproduced the generator conditioning within 2.4e−7 and support weights within 1.4e−6.

**Result of learning through the generator.** The M5 fit took 808 seconds. All 11,454 radar matches remained available and none of 98,218 tiny control differences from batching crossed 20 dBZ. At F36–60 the response with dynamics reduced FSS from .11273 to .10269, a change of −.01004 [−.01512, −.00531]. The weather-only version gave .10181. The isolated physics change was +.00087 [−.00085, +.00276]. One-hour lingering dropped 2.41 points and retention fell by 2.54. Two-hour lingering dropped 1.80 points and retention fell 3.10. Matches of 35 dBZ cores fell from 122 to 89. Earlier FSS went from .1580 to .1510. **Reject.** Removing rain indiscriminately can improve the trail count.

## Resolution and the source of placement errors

The [grid comparison](../scripts/fart_analysis/moist_compare.py) repeated a subset on 12 km dynamics with the original 30 km learned weather-to-rain relationship. The two forecasts differed only in the supplied dynamics. One preselected launch per date, 24 dates, 3,159 scheduled and 3,105 verified maps. The 12 km integrations took about 32 minutes on two M5 workers. Initializations include other seasons and geographic locations than the June timing example.

| F36–60, 1,522 matches | 33 km FSS20 | Matched 35 dBZ cores of 4,538 |
|---|---:|---:|
| Original r29 | .11569 | 13 |
| Weather without dynamics | .18399 | 84 |
| 30 km | .18099 | 91 |
| 12 km | .18092 | 92 |

The direct change from a finer mesh was −.000076 [−.00259, +.00175]. Against r29 the 12 km version added 13.33 false cells per 1,000 clear and 9.78 points of one-hour lingering. Equal-area FSS fell .00425. The wettest 5% of each radar area selected by physical rain had only 5.25% measured 20 dBZ coverage at 12 km and 5.65% at 30 km. The overall measured fraction was 5.71%. Ranking by modeled rain inside each patch was ineffective on this sample. This experiment cannot distinguish all native-grid structure because the final learner receives 15 km centers.

A [spatial and temporal diagnostic](../scripts/fart_analysis/moist_location.py) correlates the forecast fields with measured 20 dBZ coverage in 15 km squares. Compare the weighted mean of each radar patch, variations about each patch mean, then variations about each location’s mean over the three consecutive hours. Use the same paired hours and days. The two late uncertainty intervals for the weather network’s local and temporal correlations both include zero.

| Late field | Across patches | Within each patch | Within three hours |
|---|---:|---:|---:|
| Weather network before image generation | .372 | .020 | .029 |
| Original r29 echo area | .232 | .006 | −.002 |
| 12 km physical rain | .042 | .005 | .016 |

A registration check on the central 195 km of each patch shifted the weather signal by 15, 30, 60 and 90 km on both axes. The largest local correlation stayed below .020. This gives no basis for a fixed shift. Those probes cannot correct tracks that change direction. Development scores include overlapping forecast issues. Earlier and later comparisons always use the same support for both methods.

## Upper-air verification

The M5 performed [24 separate 12 km replays](../scripts/fart_analysis/moist_air.py) at the same fixed launch times and archived the differences between the simulated state and guiding profiles at 77 radiosonde sites. The [balloon check](../scripts/fart_analysis/moist_air_check.py) joins observed temperature, relative humidity and wind only after the forecasts are sealed. Compare 925, 850, 700 and 500 hPa over F13–60. The first eligible flight depends on the launch clock. Exclude buried levels and omit unavailable observations. A missing physics contribution leaves the original prediction in place. The solver compared at 1,284 hourly checkpoints stayed below .144 maximum transport Courant number and .00030 mm maximum hourly water residual. A first assembly check caught incorrect NumPy indexing of temperature, fixed before evaluating. The zero-increment control reproduced 1.86142°C.

| Metric | Level matches | r29 | 10% physics | Full physics | Bias only | Fitted physics and bias |
|---|---:|---:|---:|---:|---:|---:|
| Temperature MAE, °C | 22,739 | 1.8614 | 1.8584 | 1.8533 | 1.8619 | 1.8456 |
| Relative humidity MAE, points | 22,729 | 17.0895 | 17.0579 | 16.9739 | 17.0635 | 16.8683 |
| Vector wind RMSE, m/s | 22,739 | 7.9998 | 7.9984 | 8.1014 | 7.9926 | 7.9941 |

The full adjustment worsened wind by .1016 m/s [.0477, .1541]. At 300 hPa it also worsened humidity by .90 points. Changing every variable by the same percentage would ignore that difference. A [three-fold development check](../scripts/fart_analysis/moist_weights.py) fitted each field and level on the other 16 dates. Gains were 0, .10, .25, .50, .75 or 1 with an optional offset. Require at least .99 physical support for a nonzero increment. Use the median residual for scalar offsets and a separate mean for each wind component. No held-out sounding hour was used to fit its own prediction.

Compared with bias correction alone, the combined correction improved humidity MAE by .195 points [.124, .267] and temperature MAE by .0163°C [.0096, .0228]. Wind changed by +.0015 m/s [−.0084, .0116]. These are small development differences. Check humidity and temperature independently, keep a bias-only control, and leave wind unchanged until different weather confirms a benefit. The new gains have not been fed to the radar generator. Changing a balloon score cannot establish an echo gain.

## A different forecast question

The [nearby echo test](../scripts/fart_analysis/moist_nearby.py) asks if at least one measured grid point reaches 20 or 35 dBZ within a 30 km radius at the stated hour. A disk contains 317 possible 3 km samples. Require a measured center, 90% measured coverage and complete forecast coverage. A dry radar return is a valid observation. Missing radar cannot count as dry. Only 2025 dates enter these experiments. This probability describes a nearby radar event. It cannot certify measurable rain at a particular address.

Use equal networks, disjoint groups of dates, two seeds, corrected training class odds and the same radar event. A separate control estimates risk from the final r29 map and lead. The other branches forecast directly from the FART weather and its earlier probability channels before drawing any echoes. Brier error is the mean squared difference between probability and the observed 0/1 outcome. Lower is better.

| 20 dBZ Brier error | Training frequency | Calibrated r29 map | Weather | Weather with 30 km physics |
|---|---:|---:|---:|---:|
| F13–35 | .22314 | .21717 | .19468 | .19527 |
| F36–60 | .21825 | .21371 | .19716 | .19702 |

**Stricter comparison.** The [context check](../scripts/fart_analysis/moist_context.py) supplies time of day, season, lead and location to every participant. Retain only the longest lead per site and valid hour within each broad range. In this check 2,690 unique late scans produced 526,968 eligible, overlapping centers. Resample all 24 weather dates as blocks. The 20 dBZ error went from .20822 to .19986, a 4.0% reduction. It was lower on 19 of 24 dates. The paired change was −.00836 [−.01330, −.00313]. The 35 dBZ error went from .09243 to .08891. The earlier 20 dBZ result was .20657 to .19661 on 2,537 unique scans.

The late gain consists of .00716 in mean coverage error and .00121 in within-map error. Gains over the central states and in the cooler half-year are uncertain. Across all late cases the 50–75% band averaged 58.7% forecast and 52.3% observed. Above 75% it averaged 77.7% versus 53.1% over just 1,479 overlapping points. Calibrate that high end on other weather before considering a public probability layer. No new layer is enabled.

[Three examples](fart-nearby-20261227.png) show the 10th, 50th and 90th percentiles of error reduction over 1,690 mixed-weather scans with 140 or more eligible points and 10–90% local occurrence. The plots mask unreliable radar areas on both forecasts. The rings in these diagnostic plots are the common verification footprint. The [recount](../scripts/fart_analysis/moist_examples.py) reproduces the full 2,690-scan late Brier scores from the original radar files before selecting any illustrations.

## Delivery and time budget

![How the three M1 integrations compare to the five Vibe schedules](fart-m1-timing-20261227.png)

**Measure the deadline for each field.** [Timing replay](../scripts/fart_analysis/moist_timing.py) uses the profile loading log entry as time zero on the five completed 17–21Z cycles on 27 December. The exact instant at which a generator needed its inputs was unavailable. For hour h the final image timestamp gives an upper bound. With two outstanding workers at most, at least h−2 previous hours must already have written their reflectivity files. The corresponding ordered timestamp gives a conservative lower bound. Check the timestamps against the original rendering logs. No weather values from those cycles entered the experiment.

For each of 48 hours per cycle, compare both bounds with the M1's cumulative elapsed time for the June case. Add 15 s for startup and getting the station bundle to M1 and 1 s for the individual return. The solver can continue during each transfer. The stress test uses 30 s, 2 s and a 10% slower M1. These are assumptions for a replay. A service has yet to demonstrate the entire path under load.

| Mesh and layers | Early enough | Indeterminate | Too late | Early enough under stress | Smallest margin to lower bound under stress |
|---|---:|---:|---:|---:|---:|
| 12 km × 12 | 240 | 0 | 0 | 240 | +571.86 s |
| 6 km × 12 | 240 | 0 | 0 | 240 | +249.23 s |
| 6 km × 24 | 18 | 52 | 170 | 0 | −749.10 s |

The deepest version missed the upper bound by up to 350.38 s in the normal scenario and 646.69 s under stress. A 15–30 minute serial delay once per cycle would eat more time than Vibe had available. Use the existing work on F00–12 to overlap the two hosts. For a future operational test, first measure the cost of the additional inference on all national tiles and the transition into F13–24. Keep the old path available for late, interrupted, incomplete or mismatched issues. A test of timing alone cannot authorize release.

### What the M1 sends

The compact [transfer format](../scripts/fart_analysis/moist_delivery.py) samples ten diagnostics and their support at the actual 15 km forcing centers. The native 3 km output grid has 5×5 blocks centered on offsets 2, 7, 12 and so forth. These are inputs for FART before the map is generated. The transfer trial used 14 individual leads, F13, F17–19, F25–27, F39–41, F52–54 and F60. Each has an hour, launch, method and content check.

| Data | Payload for 14 hours | Time to encode on M1 | Transfer to Vibe |
|---|---:|---:|---:|
| Native 6 km, 12 layers | 261,448,992 bytes | Already saved | 34.85 s |
| Compact 12 km, 12 layers | 21,491,816 bytes | 2.05 s | 3.19 s |
| Compact 6 km, 12 layers | 20,412,025 bytes | 2.38 s | See native comparison |
| Compact 6 km, 24 layers | 19,973,337 bytes | 1.82 s | 3.12 s |

The transfer cap was 7,500 KiB/s. The 12-layer 6 km input yielded byte-identical compact packets when encoded independently on Vibe in 2.42 s. The 24-layer receipt checked on Vibe in .251 s. Compact verified inputs are retained separately from the disposable native arrays. The M1 and Vibe scratch cleanup verified the summary, recipe, packet and file hashes first, then removed 243 and 14 native arrays respectively. The [evidence file](fart-precursor-results-20261227.json) lists the exact receipts. Recreating the native rasters requires a fresh run of the archived recipe.

### Does the finer atmosphere reach the map?

[One launch held constant](../scripts/fart_analysis/moist_sensitivity.py) used 3 June 2025 18Z and the same previously learned response network for every mesh. The M5 reproduced the 30 km response before scoring. Over 108 verified site maps and 772,479 measured cells in the four triplets, replacing 30 km with 12 km, 6 km and 6 km with 24 layers changed **3, 2 and 3 cells** respectively at 20 dBZ. The corresponding FSS values were .209928, .209931 and .209947. The 30 km version gave .209940 and r29 gave .211816. The 24-layer case matched seven of 298 observed cores, the same as 30 km. This was a sensitivity test of the earlier response network, separate from the final combination below.

This one case shows how little the trained response used the finer fields. It cannot establish that 6 km physics is intrinsically ineffective. The learner was trained with 30 km forecasts and the transfer discards sub-15 km detail. A more informative future test would first ask whether the native fields can predict an observed onset or a clearance in the correct area. Retain local maxima and spatial gradients on that test before spending time on a much larger integration.

## Combining the two forecasts

The following development trials reused 2025 forecasts. The network fits excluded each evaluation date, but repeated decisions used this calendar. The uncertainty intervals describe variation across weather blocks and cannot compensate for repeated selection. The M5 ran both a FART-only weather control and a version with the new hydrostatic forecasts. Every row below compares against the same r29 reconstruction on the same 5,841 F36–60 maps. Scores use 20 dBZ and 33 km neighborhoods. False coverage means extra false pixels per 1,000 radar-clear pixels. Lingering is the change in percentage points after radar cleared, among shared initial hits.

| Change | FSS change, weather / physics | Extra false, weather / physics | 1 h lingering, weather / physics | Decision |
|---|---:|---:|---:|---|
| [Rain chance anomaly](../scripts/fart_analysis/moist_anomaly.py) | +.01379 / +.00636 | +1.72 / +.69 | +3.77 / +1.55 | Reject for lingering and changed strong echoes |
| [Local limit](../scripts/fart_analysis/moist_limits.py) | +.00488 / +.00171 | +.60 / +.18 | +.31 / −.03 | Both miss the .010 placement improvement |
| [Wet member](../scripts/fart_analysis/moist_reserve.py) | +.04324 / +.04420 | +6.20 / +6.42 | +2.54 / +1.97 | Too wet, with excess trails |
| [Power weighting](../scripts/fart_analysis/moist_power.py) | +.01307 / +.01474 | +1.88 / +2.26 | +.61 / +.55 | False alarm ratio rose .177 / .209 points |
| [Power and decay](../scripts/fart_analysis/moist_storm.py) | +.01158 / +.01326 | +1.31 / +1.69 | −.43 / −.46 | Passed pooled late checks only. Keep offline |

**Before generation.** Two FART estimates of nearby risk must agree about departures from the expected odds for that location, time and season. The anomaly test changes input rain chance by at most five percentage points while keeping conditional intensity fixed. The physics version uses net condensation, evaporation and ascent. Neither version uses the calibrated comparator that reads the old image. Both trail too often. Protecting the strongest returns and limiting the change by the predicted local area largely removes the benefit.

**At ensemble combination.** The remaining trials reuse a wetter member generated from the original coverage estimate with or without dynamics. The probability of nearby weather determines how much of a proposed change to keep. Limit the added linear radar power by expected 20 dBZ coverage, then convert back to dBZ. The final trial also uses the earlier fixed storm decay rule of up to 2.5 dBZ in existing weaker echoes where thunder guidance is high but gauge support is low. It leaves F13–15 intact and phases in through F24. This last correction occurs after sampling. The scientific question is how much of the gain can be attributed specifically to atmospheric guidance upstream.

**Attribution.** Late FSS rose from .11273 to .12430 with weather alone, and to .12599 with dynamics. The total guided change was +.01326 [+.00346, +.02366]. The isolated contribution of physics was only +.00168 [−.00440, +.00848]. Equal-area placement improved .00241 against r29 and was slightly better without the solver. The evidence supports retaining a cheaper comparator in any subsequent test.

## Independent recount

The [second counting implementation](../scripts/fart_analysis/moist_audit.py) uses integer summed-area tables with at least 109 of 121 measured pixels and a measured center. It reads the sealed maps and 2025 radar again. The same weather is being recounted. It independently reproduced hits, false cells, FSS to 1e−6 and all one- and two-hour retention and lingering changes. The table assigns each forecast to its actual lead. Earlier tables that classify triplets by their first hour give slightly different counts near the boundaries.

| Actual lead | Maps | FSS r29 | Weather only | With physics | Extra false per 1,000 clear with physics | Extra false counting each scan once |
|---|---:|---:|---:|---:|---:|---:|
| F13–23 | 2,691 | .18940 | .20770 | .20560 | +1.15 | +1.80 |
| F24–35 | 2,922 | .12874 | .15898 | .15730 | **+4.40** | **+4.71** |
| F36–47 | 2,739 | .11624 | .12948 | .12824 | +1.71 | +1.86 |
| F48–60 | 3,102 | .10982 | .11998 | .12413 | +1.67 | +1.10 |

At F36–60 r29 hit 99,698 of 2,191,457 observed 20 dBZ pixels. Guidance hit 114,070. Detection rose from 4.55% to 5.21%, leaving most echoes missed. On 39,583,685 clear pixels false forecasts rose from 480,036 to 546,904, an increase of 1.69 per 1,000 [0.78, 2.68]. The false share of issued echoes changed from 82.80% to 82.74%, a difference of −.061 percentage points [−1.26, +1.06]. Lingering fell .457 and .590 points at one and two hours. Retention rose .856 and .533 points. At the lower 5 dBZ threshold false coverage rose by 6.55 per 1,000. The owner’s three-cell allowance applies at 20 dBZ.

Counting only the longest forecast per site and verifying hour within each broad band leaves 2,690 late maps. Their FSS went from .08853 to .09523, a gain of .00670. That misses the chosen .010 target and sits close to .09475 without the solver. The earlier band in this check had 2,537 maps and 4.42 extra false cells per 1,000. In the all-map count the earlier false alarm ratio rose .253 points. The weather-only comparator also exceeded the false coverage cap at F24–35 with +4.17. Averaging across the entire range hides a real failure.

The reconstructed control crossed none of the 5, 20, 35 or 45 dBZ boundaries relative to the saved source. Both variants preserved every F13–15 value across 594 issued maps and every value at or above 35 dBZ, including membership. Each variant nevertheless changed the list of smoothed core coordinates on 11 maps. [Peak finding](../scripts/fart_analysis/cell_metrics.py) uses neighbors above 27 dBZ in a 5×5 smoothing window before retaining 35 dBZ peaks. Treat the late 122 to 123 core matches out of 16,032 as a measurement sensitivity. There is no convincing improvement in isolated intense storms.

## Decision and next check

**Keep r29a.** Freeze the two comparable variants and the failed lead ranges. The forecast receipt is `f87e9fb11ace400bf134226f1df05f94841ef3ae6af6895eb65c2ee135eec536`, the review is `105f65fb6e03d3964124791e6c362116114ca1f0a7e36e51a1997b051d868084` and the recount is `b96b6d3da8e135675d38a16d26339942229d72ff3aeb207a4eabd28f0784f498`. Preserve these as controls. No site, model weight, public product, learning job, service or schedule was changed by this study.

The strongest new evidence concerns regional occurrence before sampling. Next verify locally specific lift, convergence, net condensation, persistence and clearance against radar at native scale. Use one issue per verifying site and hour in the primary count, and all matched forecasts as a sensitivity check. Keep the probability and intensity tests separate. Compare the same features at 12 and 6 km before training a new generator. Require a gain over weather-only and spend no more M1 cycles on extra vertical layers until they show value. A release needs a preregistered test on unseen weather, the existing placement, false coverage, false ratio, retention, trails and strong-echo checks, robust lead subsets, and a full national timing replay including inference. Previously opened 2025 and 2026 cases are development data. HRRR stays confined to [the separate comparison](fart-cell-placement-20261227.md#three-way-comparison-on-the-additional-storm-sample).

### Reproducing the extensions

Keep copies of the exact source, environment, manifests and archived inputs on their original hosts. Digests in the [summary](fart-precursor-results-20261227.json) identify each trial. The reconstructed r29 control, paired12, plume30 and response steps above must already exist. The delivery encoder requires native arrays before scratch cleanup. The timing replay uses the retained cycles file because the public map history rotates. The forecasting commands finish and seal receipts before each review reads radar. All research commands are manual.

```bash
# On M1, after each national run, supply the SHA of its summary.json.
"$P" -m scripts.fart_analysis.moist_delivery "$J" encode "$TAG" --receipt "$SUMMARY_SHA"
# On Vibe, after copying the delivery directory, use its receipt.json SHA.
"$P" -m scripts.fart_analysis.moist_delivery "$J" verify "$TAG" --receipt "$PACKET_SHA"
"$P" -m scripts.fart_analysis.moist_timing "$J" --tag "$TAG"

# On M5 with the compact packets, repeat for plume12, plume6 and deep6.
"$P" -m scripts.fart_analysis.moist_sensitivity "$J" "$TAG" --deep-receipt "$DEEP_PACKET_SHA"
"$P" -m scripts.fart_analysis.moist_location "$J"
for stripe in 0 1
do
    "$P" -m scripts.fart_analysis.moist_air "$J" --stripe "$stripe"
done
"$P" -m scripts.fart_analysis.moist_air_check "$J" --receipts "$AIR0" "$AIR1"
for step in weights nearby context examples
do
    "$P" -m "scripts.fart_analysis.moist_$step" "$J"
done
"$P" -m scripts.fart_analysis.moist_anomaly "$J" issue
"$P" -m scripts.fart_analysis.moist_anomaly "$J" review --receipt "$ANOMALY_SHA"
# Use atmosphere and water separately with the corresponding forecast SHA.
"$P" -m scripts.fart_analysis.moist_limits "$J" "$KIND"
"$P" -m scripts.fart_analysis.moist_limits "$J" "$KIND" --review "$LIMIT_SHA"
# Repeat this pair for reserve, power and storm in order with each printed SHA.
"$P" -m "scripts.fart_analysis.moist_$STEP" "$J"
"$P" -m "scripts.fart_analysis.moist_$STEP" "$J" --review "$FORECAST_SHA"
"$P" -m scripts.fart_analysis.moist_audit "$J"

# On Vibe with the returned small reports, receipts and example arrays.
"$P" -m scripts.fart_analysis.moist_summary "$J" docs/fart-precursor-results-20261227.json
"$P" -m scripts.fart_analysis.moist_figures "$J" docs/fart-nearby-20261227.png
"$P" -m scripts.fart_analysis.moist_figures "$J" docs/fart-m1-timing-20261227.png --timing
```

## What the generator can learn from the 6 km fields

**27 December 2026, 23 UTC follow-up.** These are read-only diagnostics of the same development outputs. There was no new training, release or change to the running application. The 6 km review concerns one June launch. The separate full-calendar check below concerns the existing r29 inputs.

### How much fine structure reaches the network

The [transfer](../scripts/fart_analysis/moist_delivery.py) evaluates ten diagnostics at 74,733 valid 15 km centers using bilinear interpolation. On the actual national mask, 167,854 of the 466,870 valid 6 km columns enter any such interpolation directly. The other 299,016 can still affect their neighbors during integration. A synthetic tracer set to one at just those omitted points disappeared completely in the exported fields. In the interior, five source positions along an axis are sampled at offsets 0.5 and 3, touching three of the five positions. Across two axes that covers nine out of 25 positions.

An overlap calculation between each 6 km square and each valid 15 km box used 466,533 source columns, or 99.93%. The remaining 337 were near the boundary. This was a geometric coverage check. An area mean still discards local peaks and the location of gradients. It does not prove a gain in forecast skill. Retain a native 6 km path alongside the broader context for the next test.

The [experimental adapter](../scripts/fart_analysis/moist_response.py) was fitted on 30 km forecasts. It supplies one bounded adjustment to rain probability. Rain rate follows that probability to preserve conditional intensity. At probability zero the adjustment is zero. The 14 spatial inputs to the frozen generator include no direct channel for the 6 km fields. In the 108 June maps the mean absolute change in adjusted rain probability from substituting 6 km for 30 km was .00138 percentage points on 772,479 measured pixels. Two pixels crossed 20 dBZ.

### Why simply admitting more echoes fails

On the June 6 km version, 23,913 of the 32,042 missed radar pixels at 20 dBZ had zero [weather support](../pipeline/plains/refl_gen.py). The support rule can force a clear output even for a large raw prediction. This does not establish that the model predicted a storm there. The M5 replay applied the same network and forecast noise with the original weights and then with full support everywhere inside the valid domain. The ordinary pass reproduced every original 5, 20 and 35 dBZ decision. Both passes retained the same small-echo filter. At 20 dBZ, hits rose from 3,941 to 4,160 and false pixels from 19,743 to 28,701. That buys **219 extra hits for 8,958 extra false pixels**, or 12.16 extra per 1,000 measured clear pixels. Of the new hits, 196 were in originally zero-support cells. Reject a blanket removal of the dry rule.

The full 2025 replay measured the original FART precipitation inputs against Level II radar. Missing radar pixels are omitted. Counts below refer to 20 dBZ at individual 3 km grid cells. The training exclusion is specific to [the experimental response fit](../scripts/fart_analysis/moist_train.py), which requires some prior rain potential in at least one of three consecutive frames. The exclusion counts are part of the overall sample and can overlap the zero-support counts.

| Hours | Maps | Observed wet pixels | Misses | Misses at zero support | Observed wet pixels in triplets excluded from fitting |
|---|---:|---:|---:|---:|---:|
| F13–35 | 5,613 | 1,881,046 | 1,761,877 | 1,262,705 (71.7%) | 570,922 |
| F36–60 | 5,841 | 2,191,457 | 2,091,759 | 1,461,466 (69.9%) | 588,746 |
| F36–60, longest lead per site and valid hour | 2,690 | 951,525 | 919,452 | 678,697 (73.8%) | 321,788 |

Only 1,549 of 3,888 triplets qualified for the response fit. Even setting every eligible adjustment to the largest positive value permitted by the response formula left 1,011,301 of 2,191,457 observed late echo pixels with zero support. The support rule and the fit selection both depend on pre-existing rain forecasts. Raising the physics weight alone leaves the learner with little opportunity to predict formation in the areas FART calls dry.

### Recommended controlled experiment

1. Keep the native 6 km fields for each sampled radar area and consecutive forecast hours before downsampling. Preserve spatial context around each area. Include net condensation, falling water, evaporation, pressure change and ascent. Save peak lift and water import already computed by the solver alongside the current diagnostics. Keep pressure levels below ground excluded.
2. Train a small network directly on measured onset, continuation, clearance and conditional intensity at the new scale. Predict an echo from the atmosphere even when the original rain chance is zero. Include dry forecasts that became wet as well as comparable forecasts that stayed dry. Keep sampling weights representative for probability calibration. Use earlier same-launch simulated fields for the time history. Align previous positions using forecast winds so passage of a storm is distinguishable from local decay. Later radar serves only as labels.
3. Supply the predicted occurrence, intensity and location to the 3 km generator before sampling. Test a limited additional support term for high-confidence initiation. Keep geography, missing input protection and conservative suppression elsewhere. Measure the resulting new hits and false coverage as a separate cohort.
4. Compare r29, the same architecture with FART weather alone, the new 6 km inputs and a control with their positions shuffled inside each area. Hold time, location, weather, noise and model size fixed. Score equal-area placement and timing on independent storms. Require separate F24–35 results, at most three extra false cells per 1,000 clear, no higher false alarm ratio and the existing trajectory and strong-echo checks. Keep the evaluation independent of other models.

**Reproduction.** Vibe holds four standalone diagnostic scripts and their outputs under `data/performance/fart-moisture-20261227/analysis-20261227/moist/input-diagnostic-2301`. Run `footprint.py` from the Vibe project root. Run `archive.py`, `june.py` and `no_weight.py` with the M5 research interpreter, matching project working directory, module paths and saved inputs described above. The latter checks the original generator and runs the support comparison before scoring against radar. The public publisher never reads this directory.
