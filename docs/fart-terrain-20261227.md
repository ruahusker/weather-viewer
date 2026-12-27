# Checking temperature adjustments against the correct terrain

## What was displaced

FART's terrain height and vertical masks already use the extended national grid. The optional `terrain_v2b` correction to the near-surface temperature samples its own topographic descriptors. Both the old fitting script and the installed correction use the earlier origin when indexing the larger terrain file. On this grid that selects cells 153 columns west and 53 rows north of the intended cell, or 459 km and 159 km in projection coordinates. Separately, the old distance-to-coast calculation used the edge of the domain as water. The adjustment applies at full strength **within** 45 km of an ASOS site, then decays. It is capped at 2.5°F. The operational publisher applies it starting at F01.

## Reproduction and new candidate

* Reproduced the exact old 14 coefficients from 138,935 2024 CWOP and airport matches on the M1. The extended raster with the old lookup reproduced every coefficient. Using the earlier, smaller raster did not. There is no reason to move the old coefficients onto a different terrain field.
* Projected 6 km and 24 km topographic position, roughness and slopes onto the correct grid. Padded terrain with the nearest valid value along the outer boundary before taking derivatives. The coast predictor uses the original signed NOAA ETOPO relief. Only below-sea-level areas connected to the outer ocean count. This treats landlocked lakes separately from ocean water and keeps inland depressions such as Death Valley from creating false coasts. Reprojected all 1,867,520 map centers back to the same cells.
* The two fits share airport interpolation, lapse adjustment, CWOP quality checks, station selection, regularization, maximum change and distance constraints. The first 120 files in 2025 contain 138,976 development pairs. Recovered the deployed settings exactly. The new fit chose a strength of 0.75, ridge penalty 50, and 45 km with a 40 km decay scale. This selection used temperature alone. Dew point is constrained to be no higher than the adjusted temperature.
* The remaining 119 CWOP files from July 4 onward supply 136,777 separate pairs. These are checks of contemporaneous spatial interpolation. Forecast skill requires future observations.

| Temperature error in °F | Without optional adjustment | Deployed fit | Registered and retrained |
| --- | ---: | ---: | ---: |
| Development MAE | 1.934 | 1.931 | 1.920 |
| Remaining 2025 MAE | 1.963 | 1.961 | 1.949 |
| Remaining 2025 bias, estimate minus station | +0.259 | +0.234 | +0.079 |
| At 50 km or more, remaining 2025 MAE | 2.313 | 2.312 | 2.289 |

## Forecast verification plan recorded before 2026 scoring

Use the same frozen FART ensemble, same grid points and same initial weather for all three arms. Replay two issue times per day 12 hours apart, rotating by a fixed random seed, for 341 days in 2026. Evaluate F01, F03, F06, F12, F18, F24, F36, F48 and F60. Save temperatures, dew points, rain chances and amounts after the precipitation and surface response networks. Verify the baseline against the original grid implementation. The archive omits transient corrections and cannot reconstruct the timeliness of every observation. Previous FART releases have been assessed on these reference instruments.

The primary result is the change in pooled temperature MAE on direct NOAA USCRN thermometers compared with both the installed correction and no correction. Use the independent reference network only at verification. Report paired 95% intervals by resampling whole weeks of valid times. Check bias, RMSE, hot, cold and near-freezing observations, station distance, calendar months, forecast hours and the fraction of sites helped. Check routine ASOS temperature, dew point, wet-hour Brier score and liquid amount separately. A coordinate fix requires a credible reference improvement and acceptable secondary impacts before deployment. Avoid further tuning on the reference observations.

## Reproduction

The research directory on Vibe is `data/performance/fart-moisture-20261227/topo/`. The M1 counterpart is `~/plains-ai/research/fart-moisture-20261227/results/topo/`. The candidate record SHA-256 is `493e9b3452002156ec68b1cf99d0bd1f8d7083d5aca7251b760909ecdfa14a7d` and the input grid SHA-256 is `71c47bfd2e278ee5c5717c236df3b579ddd2dcab99c4049431f2c461b9cdb3f6`.

Run with the extended national research environment. Start with an empty trial directory. Run `scripts.fart_moisture.terrain_static` on Vibe with the original DEM. Copy its static file to the M1 and run `terrain_fit` then `terrain_transfer`, passing the trial directory and original CWOP folder to each. For `positions.json`, serialize `points.locations(True)` using sorted JSON keys and a trailing newline on Vibe. It contains only locations and station identifiers. Run `terrain_trials` with the trial directory on the M1. Check the resulting SHA-256 independently before joining the predictions with observations using `terrain_score` on Vibe. Numerical libraries can change coefficients or file bytes. Investigate any unexpected digest instead of weakening the checks.

## Decision after evaluating the 2026 forecasts

**Retain r28a for now.** The alignment fix helped CWOP interpolation but did not clearly improve the main forecast measure over the installed correction. Independent NOAA station bias improved, and conditions close to freezing improved. Hot days and remote stations became worse. Airport forecasts showed a small but consistent loss. Keep the aligned terrain for subsequent experiments. Do not pair the corrected grid with the old weights.

The [station and lead breakdown](fart-terrain-results-20261227.json) uses 682 issues. USCRN supplied 126 reporting sites from the 132 locations in the roster. Temperature and dew point use °F. Bias is estimate minus instrument. The earlier CWOP fitting code stores the residual with the opposite sign. Hourly expected rain uses inches.

| Network and metric | Installed | Omitted | Registered |
| --- | ---: | ---: | ---: |
| USCRN temperature MAE, 765,404 pairs | 3.54451 | 3.54843 | 3.54417 |
| USCRN temperature RMSE | 4.94811 | 4.95234 | 4.95060 |
| USCRN temperature bias | +0.31931 | +0.33478 | +0.20786 |
| ASOS temperature MAE, 6,327,334 pairs | 2.82625 | 2.82382 | 2.83510 |
| ASOS temperature bias | −0.06777 | −0.04841 | −0.14684 |
| ASOS dew point MAE | 3.01670 | 3.01640 | 3.01720 |
| ASOS wet-hour Brier score | 0.0333020 | 0.0333020 | 0.0333024 |
| ASOS hourly rain MAE | 0.0045711 | 0.0045707 | 0.0045710 |

The registered correction saved 0.00034 °F of USCRN MAE relative to the installed one. Its 95% interval runs from −0.00232 to +0.00293 °F saved, with improvement at 71 sites and deterioration at 55. Relative to omitting the correction, the saving was 0.00425 °F [0.00123, 0.00726]. At ASOS the increase in error over the installed correction was 0.00886 °F [0.00706, 0.01063].

At USCRN, error fell 0.017 °F near freezing, rose 0.050 °F at or above 90 °F, and rose 0.018 °F more than 50 km from the nearest ASOS. The registered change helped most often at short range. Confidence intervals for individual months are omitted when any resampled year lacks the month. Some instruments and times appear repeatedly at different leads. Do not interpret the pair counts as independent samples.

The M1 saved forecasts under `topo/predictions.npz`. Vibe verified SHA-256 `7f1d6cc6b0e8bb280d060d3a39ed664c38b6c1bef106669bd4bfffbf2a684d24` before joining observations. The next useful alternative is to learn on errors of actual multi-hour forecasts, separating station, seasonal and terrain effects. Fresh verification would need measurements outside the selection data.

## Learning from the error of the actual forecast

The earlier adjustment estimated the difference between nearby measurements at a single instant. This test instead calculates FART errors at several forecast hours and locations. The [frozen station trial](fart-local-lock-20261227.json) was recorded before scoring. Only the private test uses these corrections.

* The M1 replayed FART forecasts from the hourly archives at four sampled leads in F01–05, F06–13, F14–30 and F31–60 for each valid hour. Replays use the pinned station networks and spatial forecasts through QPF and surface response. Live-only updates are absent. Site selection uses the positions and times, with a seeded draw of up to 2,048 distinct 3 km cells per hour. Personal stations require a fresh report, agreement with nearby instruments and elevation within 100 m of the cell. ASOS and CWOP reports are verified separately.
* The regression fits use 117 hours in 2024. The fields include solar time, season, FART cloud, wind, moisture, lead, terrain and distance to an input station. The aligned raster is used. No sensor ID or observed error enters inference. The trial compares r28a with omission of the old terrain correction, an airport fit, a combined fit and that combined fit with a smooth distance weight. The selected correction applies to 2 m air and dew point with a maximum change of 2.5°F relative to the omitted forecast before enforcing saturation. Wind changes showed too little improvement on development dates to carry forward.
* On 231 hours in 2025 the combined fit helped volunteer-station dew point but degraded the airport result. Use the weight d² / (d² + 14²), where d is distance to the nearest airport in km. The selected version cut CWOP dew point MAE from 3.556 to 3.046°F (1,508,960 pairs), with airport error 2.8215 to 2.8213°F (944,844). Temperature went from 2.955 to 2.931°F at CWOP stations and 2.640 to 2.639°F at airports. A different sensor network could have a different bias. The distance weight also risks introducing artificial gradients near airports.
* The primary test uses 110 of 230 available 2026 hours after excluding valid times in both recent station studies. Evaluate dew point MAE at independent U.S. Climate Reference Network locations. Use all four leads, pairing every method and grouping uncertainty by valid week with 6,000 resamples. Check the other 120 hours separately as part of the all-times sensitivity comparison. The [NCEI five-minute format](https://www.ncei.noaa.gov/pub/data/uscrn/products/subhourly01/README.txt) supplies temperature and measured relative humidity for the final five minutes ending on the hour. Require RH flag zero and plausible values. Compute dew point the same way as for CWOP. The 1.5 m wind sensor is unsuitable for direct comparison to a 10 m forecast.
* Run `local_weather` on the M1 with the study directory, CWOP directory and year. Run `local_labels` separately after creating the forecasts. Fit 2024 on Vibe with `local_fit` and run it with `--develop` for 2025. Run `reference_air` to retain just hourly samples, then `local_test` on the full 2026 roster with the original radar study calendars. Verify the forecast manifest against the frozen file, then use `local_score` to join observations and report the matched errors.

### Independent humidity result

**Reject the combined correction.** The volunteer-station dew point improvement was reproducible at other times on that network and went in the opposite direction at NOAA reference sites. No change to the public dew point calculation or its live CWOP input follows from this test. Comparing the bias across different site mixes cannot by itself identify a sensor defect.

The M1 completed the station forecasts at 06:41:56 UTC. Vibe saved all five versions at 06:42:37, pushed the frozen forecast receipt in `c71d564`, then joined the measurements. It retained only the hour-ending five-minute readings, 5.1 MB of local observations from 132 source files. The [matched results](fart-local-results-20261227.json) cover 110 eligible hours grouped into 47 weekly blocks. The table gives mean absolute error in °F. Intervals are for the paired change from r28a.

| Field and network | Comparisons | r28a | Candidate | Change and 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Dew point, USCRN (primary) | 55,400 | 3.781 | 4.174 | +0.393 [0.346, 0.442] |
| Dew point, CWOP | 719,848 | 3.549 | 3.038 | −0.511 [−0.612, −0.417] |
| Dew point, ASOS | 453,336 | 2.8962 | 2.8959 | −0.0003 [−0.0005, −0.0002] |
| Air temperature, USCRN | 56,792 | 3.440 | 3.419 | −0.021 [−0.030, −0.012] |
| Air temperature, CWOP | 723,896 | 2.974 | 2.954 | −0.020 [−0.030, −0.011] |
| Air temperature, ASOS | 454,208 | 2.731 | 2.728 | −0.003 [−0.005, −0.001] |

The dew point bias, forecast minus measurement, rose from +1.22 to +2.45°F at USCRN and changed from −2.08 to −0.92°F at CWOP. At USCRN the share of errors above 10°F rose from 6.25% to 8.00%, with a large penalty beyond 30 km of an input station. The sensitivity test on all 230 hours gave similar results. Local temperature alone merits a new test, with attention to the effects on saturation, downstream products and weather near station boundaries. Caches under `topo/` include the fit, the 2025 diagnostic file, station forecasts, observational labels and a digest for every reference file. Keep reference readings out of training.
