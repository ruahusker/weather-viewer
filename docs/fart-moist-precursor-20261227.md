# Physics before FART generates reflectivity

**Development only · 27 December 2026 · UTC**. Vibe publishes r29a. The earlier F04–12 work has its [own comparison and limits](fart-cell-placement-20261227.md#additional-storm-placement-check). This experiment asks whether spending more time on the atmosphere before producing F13–60 gives better rain placement or development.

## Position in the forecast

1. Assemble FART’s own surface and upper-air observations and run its preliminary station and sounding forecast. All valid hours come from the same launch. No later measurements, external analyses, model products or model forecasts enter the inputs. The tests below start from saved outputs of that first step. They do not replace the initial analysis.
2. Project the provisional profiles to the national mesh and integrate the new [hydrostatic solver](../scripts/fart_analysis/moist_model.cpp) from F00. Carry pressure, two wind components, potential temperature, vapor, cloud water and falling condensate between hours. Relax toward the changing same-launch guidance, interpolated in time from three-hour anchors. Adjust winds to pressure differences, transport heat and water with the air, allow ascent, latent heating, evaporation, fallout and entraining convective plumes with compensating return flow.
3. Keep the resolved ascent, plume energy, water transfer, cloud and rain budget, pressure response and confidence at each output time. Make each lead available independently. In the retrospective test the extra channels enter a small spatial network before the existing 3 km sharpener. The weather conditioning can change. The sharpener, its noise, support function and filtering are fixed. No image smoothing, manual storm placement or echo replacement is applied after generation.
4. Score generated samples directly against quality-controlled measured Level II reflectivity, withholding whole forecast dates and all associated verification hours from their fits. The 2025 archive is development data. The separate [external scorecard](fart-cell-placement-20261227.md#independent-scorecard) is only for comparison.

**Limits.** There are 12 equal pressure-mass layers between each local surface and 250 hPa. Interpolation uses the actual surface pressure and height, omits buried pressure levels and never uses the viewer’s extrapolated values. The original air inputs still provide only eight pressure levels. The model has approximate momentum advection, a terrain-following pressure correction about FART’s background, open edges with a relaxation zone and no independent nonhydrostatic vertical momentum, detailed ice categories, radiation or evolving soil model. Faster fall speeds in warm air are only a bulk approximation. The parcel calculation parameterizes deep convection. The rain output is an experimental water flux. Keep it out of displayed QPF. Running this at finer spacing alone cannot supply unobserved individual cells. Background reading on the physical distinctions includes the [NCAR dynamics description](https://www2.mmm.ucar.edu/wrf/users/docs/technote/v4_technote.pdf#page=24) and [NCAR convection guide](https://www2.mmm.ucar.edu/wrf/users/wrf_users_guide/build/html/physics/cumulus.html). The implementation and forecasts here are local to FART.

## Measurements on the M1 Pro

16 GiB M1 Pro, eight CPU threads, C++20. The Apple GPU was not needed for these timings. The run begins after loading the compiled kernel with the station files already on the Mac. The times include national projection, setup, integration, per-hour diagnostic checks and any local output indicated. They exclude generating station predictions, transferring files across the network, ML sampling, drawing maps and publication. The national grid is the same fixed extended domain at all spacings.

| Case | Setup | F01 | F13 | F36 | F60 | Peak resident memory |
|---|---:|---:|---:|---:|---:|---:|
| 3 June 2025 18Z, 12 km, saved fields | 12.4 s | 15.5 s | 51.7 s | 121.6 s | 194.5 s | 1.16 GiB |
| Same case, 6 km, saved fields | 47.9 s | 71.1 s | 345.0 s | 865.7 s | 1,408.5 s | 2.745 GiB |
| 3 January 2025 02Z, 12 km, summary only | 12.4 s | 15.5 s | 50.6 s | 117.9 s | 188.6 s | 1.17 GiB |

At 12 km, 116,723 atmospheric columns × 12 layers × 200 advances per forecast hour × 60 hours gives 16.81 billion layer updates. At 6 km, 466,870 columns × 12 × 400 × 60 gives 134.46 billion. The June 6 km integration itself took 1,341.63 seconds, just over 100 million layer updates per second. Maximum local hourly water residual was .000466 mm including explicitly accounted boundary transport and nudging. Maximum transport Courant number was .102 rounded up. The June 12 km residual stayed below .00024 mm. These are numerical checks, separate from forecast skill.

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
