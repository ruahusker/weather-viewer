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
| Remaining 2025 bias | −0.259 | −0.234 | −0.079 |
| At 50 km or more, remaining 2025 MAE | 2.313 | 2.312 | 2.289 |

## Forecast verification plan recorded before 2026 scoring

Use the same frozen FART ensemble, same grid points and same initial weather for all three arms. Replay two issue times per day 12 hours apart, rotating by a fixed random seed, for 341 days in 2026. Evaluate F01, F03, F06, F12, F18, F24, F36, F48 and F60. Save temperatures, dew points, rain chances and amounts after the precipitation and surface response networks. Verify the baseline against the original grid implementation. The archive omits transient corrections and cannot reconstruct the timeliness of every observation. Previous FART releases have been assessed on these reference instruments.

The primary result is the change in pooled temperature MAE on direct NOAA USCRN thermometers compared with both the installed correction and no correction. Use the independent reference network only at verification. Report paired 95% intervals by resampling whole weeks of valid times. Check bias, RMSE, hot, cold and near-freezing observations, station distance, calendar months, forecast hours and the fraction of sites helped. Check routine ASOS temperature, dew point, wet-hour Brier score and liquid amount separately. A coordinate fix requires a credible reference improvement and acceptable secondary impacts before deployment. Avoid further tuning on the reference observations.

## Reproduction

The research directory on Vibe is `data/performance/fart-moisture-20261227/topo/`. The M1 counterpart is `~/plains-ai/research/fart-moisture-20261227/results/topo/`. The candidate record SHA-256 is `493e9b3452002156ec68b1cf99d0bd1f8d7083d5aca7251b760909ecdfa14a7d` and the input grid SHA-256 is `71c47bfd2e278ee5c5717c236df3b579ddd2dcab99c4049431f2c461b9cdb3f6`.

Run with the extended national research environment. Start with an empty trial directory. Run `scripts.fart_moisture.terrain_static` on Vibe with the original DEM. Copy its static file to the M1 and run `terrain_fit` then `terrain_transfer`, passing the trial directory and original CWOP folder to each. For `positions.json`, serialize `points.locations(True)` using sorted JSON keys and a trailing newline on Vibe. It contains only locations and station identifiers. Run `terrain_trials` with the trial directory on the M1. Check the resulting SHA-256 independently before joining the predictions with observations using `terrain_score` on Vibe. Numerical libraries can change coefficients or file bytes. Investigate any unexpected digest instead of weakening the checks.
