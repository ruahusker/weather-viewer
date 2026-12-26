# FART late reflectivity study · 26 December 2026 UTC

This is private research. No fitted coefficients from this study participate in public forecasts, selection of operational weights or daily learning. The public r27e change addresses the hard edge and publication memory. An improved edge does not establish a forecast skill gain.

![Radar misses and the frequency of very moist profiles by forecast hour](fart-echo-physics-20261226.png)

## What FART has to predict

F00 is the observed starting field. F01–03 track echoes. Through F12 the generator can still use radar-guided growth and motion, with a transition at F04–05. From F13 through F60 the generator starts from hourly precipitation probability, rain rate and thunder. It uses FART temperatures and winds, vertical shear, time and correlated noise to produce structure. In r27e 700 mb humidity and pressure velocity affect only the transition between allowed echoes and clear air. The separate 20 km echo probabilities do not directly drive this generator. Other products continue through F84.

A later map can have convincingly sharp cells in the wrong place. Check both location and how much of the area is covered. A low-level single-site scan is an imperfect target for a vertical composite.

## Balloon test

A saved 22Z check sampled every finite above-ground 850, 700 and 500 mb humidity grid value at F13, F24, F36, F48 and F60. None reached 90%. The 700 mb maximum decreased from 80.1% at F13 to 71.3% at F60. These grids were produced before withdrawal of the partial issue. This is one issue, with no assumption about future observations.

The [balloon replay](../scripts/fart_echo_humidity.py) tests whether the loss of very moist forecasts is evident even at station locations before horizontal interpolation. It uses FART's three v2a members, the base air blend and eight additional air-v3 networks. The operational core blends in additional members and uses further corrections. For each launch from January 6 through December 15, predict at 00 or 12 UTC from each lead, respect the two-hour balloon reporting lag and retain finite temperature/dew point pairs above terrain in both forecasts and observations. Compute RH over liquid water using the project formula. At 700 mb in 2026 there were 45,070 matched pairs, including 4,293 measurements at or above 90% RH. The table counts how often the forecasts reached 90%, regardless of whether those particular cases verified.

| Lead | Forecasts ≥90% | Mean forecast RH when observed ≥90% | Skill of calibrated probability vs constant frequency |
|---|---:|---:|---:|
| F13 | 932 | 69.4% | 13.95% |
| F24 | 402 | 65.1% | 10.73% |
| F36 | 106 | 61.4% | 8.16% |
| F48 | 14 | 57.8% | 5.66% |
| F60 | 0 | 54.8% | 3.93% |

The F48 mean across **all** cases was 45.8%, compared with 48.6% observed. Adding three points everywhere would do little for the missing moist extremes. The last column uses five-percentage-point forecast bins by lead and level, fit only on 2025. Each bin uses 20 pseudo-observations at that year's overall event rate. Brier skill is relative to forecasting that same overall rate everywhere in 2026. This modest reference excludes local and seasonal information. These are humidity scores. They cannot establish a gain in reflectivity. The replay shows that some of the range is already missing before gridding. It does not identify a single cause.

## Matched radar test

- **Sampling.** One site per UTC day on the existing rotating schedule, across 106 sites. Select four whole hours six hours apart, rotating the starting hour by day, from January 6 through December 15. Keep only archive scans started within 15 minutes of the hour and produced by it. Include wet and dry cases. The observation is low-elevation NEXRAD base reflectivity sampled as the median of nine 1 km values per 3 km cell. Missing gates in the original archive can share the clear sentinel. Clutter, beam blockage and beam height remain limitations.
- **Pairing.** The same 48 disjoint 11×11 cell squares per scan lie entirely between 15 and 150 km from the radar. All five leads use the exact same verifying observations. A mismatch aborts scoring. Each pair of forecasts shares the same generator realization. Repeated forecasts of one storm do not count as independent events for uncertainty.
- **Forecast reconstruction.** The [replay](../scripts/fart_echo_physics.py) uses three frozen v2a members like the late-echo training data. The history window ends at issue. Balloon interpolation uses the age of the latest eligible launch. Interpolate station forecasts onto the 128×128 research tiles and apply the r27e ReflSharpNet checkpoint with seeded spatial noise and the soft edge. The experiment uses simplified station gridding, terrain-aware low levels, base anchors, and an independent noise field per case. Operational forecasts add members, specialist corrections, overlapping tiles and time-correlated noise. This is an approximate experiment with matched controls. The larger operational forecast needs separate verification.
- **Comparison.** The [scorer](../scripts/score_fart_echo_physics.py) fits separate ridge logistic models for the observed area fraction above 20 and 35 dBZ. The control uses precipitation probability, expected rain, thunder, temperature, dew point, wind speed, upper temperatures, shear, mean generated dBZ, generated coverage, lead and time. Fit on 2025 only. Freeze centering, scaling, clipping and coefficients before evaluating 2026. The underlying networks have previously been evaluated on some 2026 data, so future independent dates are still needed.
- **Physics.** Add pressure-weighted humidity from the surface to 700 mb, 500 mb humidity and a surface drying term. Separately add continuity-based ascent, horizontal convergence of the vertically integrated moisture transport, the lapse rate to 500 mb and moist ascent and convergence terms. Integrate specific humidity times wind with pressure thickness divided by gravity, using only above-ground levels. Smooth the transport over 18 km before taking derivatives. Estimate lift using FART's one-hour pressure tendency and wind field. Moisture transport is one predictor alongside lift and the vertical moisture profile. For the meteorological rationale see [Banacos and Schultz (2005)](https://journals.ametsoc.org/view/journals/wefo/20/3/waf858_1.xml).
- **Map test.** For existing echoes only, take twice the change in log odds with all physics predictors, capped at ±3 dBZ. Blend the 20 and 35 dBZ adjustments linearly between those thresholds. Preserve the clear mask and bounds. This patchwise sensitivity test cannot initiate an echo and is unsuitable for direct map rendering.
- **Scoring.** Lower mean squared error of the predicted 33 km area fraction is better. Gain is 100 × (1 − candidate error / control error). Also record per-cell Brier scores using the shared patch probability. For actual dBZ maps score the fractions skill score over these squares, 3 km critical success index, frequency bias, detection and false alarm ratio. FSS and CSI increase toward one. Area bias is ideally one. The 95% intervals resample seven-day blocks 2,000 times with all matched leads and cells together. These blocks provide a rough uncertainty check. They do not eliminate all dependence between weather systems or adjust for multiple comparisons.

### Results and limits

2025 contributed 1,333 scans on 339 days. The 2026 test had 1,347 scans on 343 days and 7,823,376 matched cells per lead. Of those scans, 741 had a return ≥20 dBZ somewhere in the scored squares and 287 had a return ≥35 dBZ. The saved 2025 fit and the coefficients used to score 2026 matched exactly.

**Empty** means the percentage of observed cells at the given threshold whose entire 33 km square had no forecast cell even at 5 dBZ. A small miss across a square boundary can count as empty. **Bias** is forecast area divided by observed area at that threshold. The scores describe a replay with a smaller core. Do not present them as the production system's scores or as the percentage of storms missed.

| Lead | 20 dBZ empty | Bias | FSS | 35 dBZ empty | Bias | FSS |
|---|---:|---:|---:|---:|---:|---:|
| F13 | 46.2% | 0.805 | 0.2669 | 44.8% | 0.293 | 0.0673 |
| F24 | 58.0% | 0.696 | 0.1857 | 52.5% | 0.234 | 0.0305 |
| F36 | 63.6% | 0.586 | 0.1401 | 54.8% | 0.201 | 0.0182 |
| F48 | 77.6% | 0.501 | 0.0813 | 73.2% | 0.114 | 0.0057 |
| F60 | 90.8% | 0.235 | 0.0352 | 87.2% | 0.055 | 0.0064 |

**F36, F48 and F60 pooled** across the same targets. An apparent gain less than zero means the extra predictors increased error. Neither pooled interval establishes an improvement.

| Comparison | ≥20 dBZ | ≥35 dBZ |
|---|---:|---:|
| Coverage gain with moisture predictors | −0.030% | +0.054% |
| Coverage gain with dynamics predictors | −0.056% | −0.093% |
| Coverage gain with both, 95% interval | −0.187% [−0.621, +0.249] | −0.057% [−0.343, +0.242] |
| Brier gain with both | −0.113% | −0.019% |
| Map FSS, original → adjusted | 0.0901 → 0.0891 | 0.0104 → 0.0098 |
| Map CSI, original → adjusted | 0.02766 → 0.02735 | 0.00160 → 0.00153 |
| Fraction of observed cells in empty squares | 77.3% | 71.7% |

For 20 dBZ the 95% interval on the FSS change is [−0.00197, +0.00015]. For 35 dBZ it is [−0.00148, +0.00007]. Keep the intensity correction offline. In the saved 22Z domestic footprint the fraction at or above 20 dBZ went from 2.49% at F13 to 0.44% at F60. Weather can evolve substantially between valid times. One run's coverage change alone cannot show underforecasting.

**Follow-up on initiation.** This exploratory [ranking check](../scripts/fart_echo_initiation.py) was added after reviewing the main scores. It uses the frozen models, with a separate 2025 90th-percentile cutoff per lead for predicted coverage in otherwise empty squares. Of 180,424 empty square/lead pairs in 2026 at the three longer leads, the combined model flagged 9.26% and captured 24.90% of the missed ≥20 dBZ cells in those squares. The control flagged 9.09% and captured 24.66%. Among flagged squares in the combined test, 78.91% had no verifying cell at that threshold. At 35 dBZ the combined model flagged 9.33%, captured 33.44% and had no verifying cell in 90.87% of flags. The control captured 33.95%. These probabilities supply some separation of higher and lower risk. Adding the extra physics terms did little to improve that separation.

## Recommended next experiment

1. Verify issued runs against matching observations before changing the public product. Save compact matched samples while the issue is retained, including forecast layer profiles, precipitation probability, expected rain, echo probabilities and generated coverage. Use quality-controlled radar coverage, matched composite volumes and a separate gauge check. Separate season, terrain, lead and storm type. Report both timing and displacement errors.
2. Predict the joint chance of a deep moist layer, ongoing lift and instability in a neighborhood. Use held-out soundings to calibrate humidity spread by level and lead. Keep the ensemble variation through the saturation calculation. Check vertical consistency rather than independently raising RH or imposing a single triggering cutoff. The current mean forecast loses most of its moist extremes at long leads.
3. Test a small time-evolving moisture budget upstream of the image generator. Transport water vapor and cloud water with FART winds over several hours. Constrain condensation by ascent and available vapor and let falling precipitation evaporate in dry air. Use measured radar sequences to learn where echoes start, grow, move and decay. Compare against a version with identical inputs and training but no budget term. Distinguish the chance of an echo anywhere nearby from the expected area covered.
4. Keep that output private until new dates show gains in coverage, placement, bias and false alarms across weather regimes. Recheck F00–12, temporal consistency, storage, CPU and memory under a complete national run. A small calibration gain alone does not justify generating extra cells. No external forecast or analysis fields belong in the training or inference inputs.

## Reproduction

Mac workspace `~/plains-ai/research/fart-echo-20261226/` contains the research code, frozen r27e pipeline copy, `sharp_best.pt` (SHA-256 `4d7bbfbfe2b44d0a66cd50da4392bca2ffb40098b61820b49f3d0653c61e684e`) and `fart-air-v3/`. Its `data` and `.venv` links point back to the training workspace. Keep the data read-only during experiments. The Apple GPU ran the sharp network and the CPU ran the station forecasts, physics and scoring. Across 12 pilot targets at five leads, CPU and GPU predictions agreed on all scored 5, 20 and 35 dBZ threshold crossings. Stored float16 values differed by at most 0.015625 dBZ.

The original `results/` holds the patch archives, frozen 2025 fit, study scores, logs and checksums. Use a fresh output directory for a repeat. The main replay ran in about 22 minutes on this Mac. The balloon check ran separately in about five minutes. Live archives can be refreshed over time. Use the stored patch files for an exact scoring comparison.

```bash
cd ~/plains-ai/research/fart-echo-20261226
export WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1 PYTHONPATH=.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
out=$(mktemp -d results/repeat.XXXXXX)
.venv/bin/python scripts/fart_echo_physics.py 2025 "$out"
.venv/bin/python scripts/fart_echo_physics.py 2026 "$out"
.venv/bin/python scripts/score_fart_echo_physics.py "$out" "$out/scored.json"
.venv/bin/python -m scripts.fart_echo_initiation "$out" results/frozen-2025.json "$out/initiation.json"
.venv/bin/python scripts/fart_echo_humidity.py "$out/humidity.json"
```

On Vibe the scripts live in `scripts/` and the compact evidence is under `data/performance/fart-edge-20261226/`. See `scored.json`, `humidity.json`, `initiation.json`, `hashes.sha256`, `22z-profiles.json`, `22z-extent.json` and the publication logs. The results do not trigger automatic model promotion.
