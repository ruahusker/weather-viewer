# Independent 24-hour liquid and snowfall checks

## Results

**Keep FART.** The archive version with fresh Astra decisions missed most wet locations and almost all measurable snow. Across 29 launches the reconstructed FART forecast detected 95,727 of 134,281 observed liquid events of at least 0.01 inch. Astra detected 15,190. FART found more events on every date. At locations with measurable snow, FART's Kuchera estimate was closer than Astra on 14 dates and tied on one.

[Full scores and daily counts](daily/summary.json) · [Original report audit](daily/raw.json) · [Forecast delivery checks](daily/delivery.json) · [Sample plan](daily/plan.json)

| 24-hour measurement | Reconstructed FART | Astra program | Astra with decisions |
|---|---:|---:|---:|
| Liquid detected, at least 0.01 in | 71.29% | 9.60% | 11.31% |
| Liquid detected, at least 0.10 in | 58.18% | 7.11% | 8.25% |
| Liquid critical success, 0.01 in | .498 | .090 | .106 |
| False share, 0.01 in | 37.70% | 39.74% | 38.47% |
| False calls per thousand dry reports, 0.01 in | 169.72 | 24.90 | 27.82 |
| Mean absolute liquid error, all reports, in | .0979 | .1108 | .1110 |
| Mean absolute liquid error, wet reports, in | .2963 | .3711 | .3704 |
| 10 to 1 snow detected, at least 0.1 in | 54.32% | 3.85% | 6.72% |
| Kuchera snow detected, at least 0.1 in | 53.66% | 4.09% | 7.05% |
| Kuchera snow detected, at least 1 in | 18.34% | 1.44% | 2.62% |
| Kuchera critical success, 0.1 in | .240 | .037 | .062 |
| False share, Kuchera 0.1 in | 69.75% | 73.07% | 64.71% |
| Mean absolute 10 to 1 error, snowy reports, in | 1.395 | 1.624 | 1.615 |
| Mean absolute Kuchera error, snowy reports, in | 1.356 | 1.626 | 1.624 |
| Mean absolute Kuchera error, all reports, in | .0384 | .0306 | .0309 |

**Why the all-report snow result reverses.** Only 6,386 of 348,822 snow measurements reached 0.1 inch. Predicting zero snow everywhere would achieve .0301 inch average absolute error, beating all three by that measure. Kuchera detected 3,427 such reports for FART and 450 for Astra with decisions. Both have difficulty at one inch, with 650 and 93 detections respectively out of 3,545. FART's own high false share and low heavy-snow detection warrant attention.

**Uncertainty.** Resampling 8,000 sets of entire launch dates, the 95% interval for the change in mean absolute error with fresh Astra decisions versus reconstructed FART was +.0034 to +.0247 inch for liquid across all reports, +.0465 to +.1108 inch for liquid at wet locations and +.143 to +.393 inch for Kuchera at snowy locations. Only 15 dates had at least one report of measurable snow. These are diagnostics on the same previously viewed weather. They cannot be treated as hundreds of thousands of independent storms.

### Verification details

* The [raw audit](../../scripts/fart_astra/daily_raw.py) read the annual GHCN table and station metadata again. It matched the readings, local report times, coordinates and 803,235 distinct interval endpoints across 17,731 observers. The median station-to-grid-center distance was 1.20 km. Coastal assignments reached 4.70 km. The 475,585 liquid observations cover 452,078 distinct pixel and hour combinations. All reports receive equal weight. The source file stops at 17 UTC on December 12, before the final launch. December 12 contributes no daily score.
* [Location selection](../../scripts/fart_astra/daily_plan.py) sent the hour and grid cell to the sampling process. [M5 extraction](../../scripts/fart_astra/daily_extract.py) reproduced all 85 full-domain digests for each of the 58 paired Astra forecasts and calculated the differences of the two cumulative endpoints. This required no new Astra calls.
* The [FART reconstruction](../../scripts/fart_astra/daily_control.py) used the frozen launch drivers and operational snow calculation. The [Vibe check](../../scripts/fart_astra/daily_check.py) recalculated the earlier station pathway on the original 655 ASOS pixels for all 60 hours of each included issue. The largest absolute difference out of 1,139,700 hourly amounts was .00000525 mm between machines.
* The [scoring code](../../scripts/fart_astra/daily_score.py) uses reports with matching end times, explicit snow, and both interval boundaries for each pair. It measures accumulated new snowfall, without settling or melt. All totals here use 24-hour windows **ending** between F24 and F60, including earlier hours of the launch. These results concern the portable archive experiment. The direct December 28 programs use different weather equations.

## Plan recorded December 28 at 20:27 UTC

This extends the [30-date archive comparison](README.md). The forecast programs, the decisions and every full-domain hourly field were fixed before selecting the 24-hour reports. This follow-up was proposed after seeing the radar and hourly ASOS scores and counting eligible daily reports. Its purpose is to verify actual new snowfall and precipitation amounts. Do not use these observations in forecasts, selection of weights or retraining.

* Use all available [CoCoRaHS daily reports](../../pipeline/plains/daily_reports.py) in Vibe's 2026 archive for the 30 registered launches. Accept a reported 24-hour interval only when both endpoints fall on forecast hours and the end lead is F24 through F60. Use the reporting time in UTC. Verify the grid location and do not use subsequent reports to fill gaps. Explicit zeros and traces are dry at the measurable threshold. Snow must have the matching report clock. Omitted snow is unknown.
* On the M5, rerun the original Astra program with both fixed decision settings. Check **all 13 fields** against the original byte-level digest for every recomputed lead. Only time and location are needed to sample the totals already issued. No meteorological targets go to either forecast. Use the same FART archive drivers, terrain, surface response, precipitation and profile pathway as the previous station study, with the operational wet-bulb partition and two snow ratios. This reconstructs historical predictions and omits live corrections. Require a cross-check against the previous computations.
* Measure differences in accumulated precipitation, 10 to 1 snowfall and Kuchera snowfall over each exact interval, in inches. Use mean absolute error, bias, error on observed wet reports, detection, critical success, false share and false reports per thousand dry. Evaluate at least 0.01 and 0.10 inch of liquid, and 0.1 and 1 inch of new snow. Snowfall measures depth of new snow, separate from existing snowpack. A forecast of zero at all locations is a useful reference for rare amounts.
* Score every eligible report on common support and show counts and uncertainty grouped by launch date. Many reports concern the same weather system. Limit conclusions to the sampled dates and forecasts. The final December launch may be partly covered. Report availability by date. This check cannot qualify a forecast for release.

The original archive delivery receipt is `9b6d100b1ec956f55caaba03da587a1d0794986c44aeb626827466c267356798`. The source daily table hash is `4d578725206429f078eb8eb5ef2c60a6328c9b6f971aa342ab52863b5e56d1d3`.
