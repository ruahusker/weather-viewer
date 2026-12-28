# Station forecasts on additional weather dates

**Result at 21:56 UTC.** Broader chances of measurable precipitation retained useful skill on different dates. Predicting the coldest reading separately reduced absolute errors on both networks. It did not reliably beat a simple bias correction at independent stations, and its range was too narrow there. Hold the hourly temperature change. [Precipitation](#measurable-precipitation) · [Air temperature](#first-freeze-and-temperature-error) · [Low temperature](#the-coldest-reading) · [Verification files](#reproduce-the-checks)

## Plan recorded December 28 at 21:45 UTC

The [30-date replay](fart-temperature-timing-20261228.md) indicates first freezes tend to be late and the average low is a little warm. The [ground precipitation study](fart-precipitation-windows-20261228.md) suggests useful wet timing that weakens after F36. Check how both findings hold up on additional weather, using the same FART reconstruction. Keep the site and training schedules unchanged. No third-party forecast or products based on one may enter this work.

**Date selection.** Take all 2026 times on the earlier [analysis calendar](../scripts/fart_analysis/calendar.py) more than 84 hours from every start in the 30-date Astra comparison. This leaves 164 starts on 34 UTC dates. There is no overlap in the 24 hours of history plus 60 hours of weather used for the two checks. Multiple issues within each date are strongly related. Resample **whole start days** each time. The dates have been used in earlier, different FART research. They are new to this particular comparison. No external forecast is needed. Never fit on any 2026 data.

* Produce all numerical fields at ASOS and the same independent USCRN sites on M5 using the fixed observation-based FART driver. Only use the coordinates of the independent instruments in generation. Keep forecasts and labels separate. Verify agreement with the prior reconstruction on the 2025 development archive. The independent temperature instruments are at their own sites. Their records cannot be training inputs.
* Check the **unchanged three-hour and six-hour probabilities**, including the adjusted three-hour odds from 21:28 UTC. Repeat the original wet period tests and the check for overly persistent wet conditions. Use all complete periods on both networks. Compare timing against the same odds flattened over each 12-hour period.
* Test one simple correction for the **temperature of the coldest hours**, against unaltered FART, using 2025 ASOS only for development. It must be a separate derived research product. Protect daylight and warm conditions. Check hourly error and bias along with F01–24 and F25–48 minima and first sustained freeze from a warm start. Include the independent thermometers. Freeze timing is diagnostic, so report false calls and missed freezes even if average temperature error is lower. Record the exact candidate and criteria before scoring. An improvement in this replay alone is insufficient grounds to deploy.

## Cold periods and the verification rule at 21:47 UTC

This is a **separate temperature estimate** at a location, with no change to the fields that drive precipitation, phase or wind. Use a ridge regression with absolute-error weighting on the residual of the frozen hourly temperature. It can use the shape of FART's own temperature curve (its nearby mean, range and trend), near-surface dew point depression, cloud, wind, forecast spread, precipitation chance, local solar time and lead. No other forecast, station ID, future observation or 2026 outcome enters the fit. The regression is trained on the 144 station forecasts in 2025, with all six runs of each date together in alternating development folds. Predictions for Vibe verification are produced on M5.

* Taper the adjustment to zero for daylight well above the horizon and for temperatures of 65 °F or above. Limit its absolute effect to 2.5 °F, and never reduce temperature below FART's dew point. A separate check applies the 2025 average low bias with the same limits. The hourly residual estimate is the preselected candidate even if the simpler estimate performs better.
* The primary measure is absolute error of the minimum temperature over F01–24 on an entire day of measured hourly readings. Require a lower mean and a paired interval entirely below zero at ASOS and USCRN to claim a convincing improvement. Check F25–48, all available hourly measurements, cold nights, daytime, warmer nights and temperature near freezing. Show any deterioration. As in the 30-date check, require complete preceding and forecast reports for the first-freeze comparison. Show timed hits within ±3 h, misses and false calls. Treat any increase in false-call share or more than three extra false calls per 1,000 non-events on either network as a reason to hold a timing change, even when minimum temperature error improves. This is a conservative research check for the new temperature question. The owner's existing radar criterion applies to radar.
* These data are retrospective. A same-clock temperature at or below 32 °F on two consecutive readings describes a station event. Treat claims about surface ice and precipitation type as out of scope. No public promotion from this test.

## A second, separate question at 21:50 UTC

The hourly correction was fitted on M5 using 2,462,279 eligible hourly samples in the 2025 development archive. Before reading scores on the additional 2026 dates, blocked 2025 checks found first-day low MAE of 2.358 °F unaltered, 2.345 with the regression and 2.255 subtracting the typical bias with the same limits. The average bias of the unaltered hourly estimates was only +0.24 °F versus +1.04 °F for the low. This suggests a reason to predict the **minimum directly**. A smooth hourly average can be well centered and still miss a short cold spell.

Keep the first experiment as registered. Add a separate point estimate and interval for the coldest temperature during each full 24 hours, with no change to any hourly value. Fit conditional quantiles of the low's error using the 2025 ASOS replays. The inputs are summaries of one location's own forecast for that period, including forecast spread, how many hours are near the low and conditions at the coldest hour. No observed station ID, neighboring forecasts, additional model or future measurement. Score the median absolute-error objective using mean absolute error of the conditional median, nominal 80% central interval coverage and mean interval score. Report probability error for any hour at or below 32 °F, a different event from the two consecutive hours in the timing test.

The same empirical error distribution everywhere, fitted separately by 24-hour period in 2025, is an important simple control. Compare median error against both this control and the unadjusted minimum of the FART hourly temperatures. Compare probability and interval results against the period-wide distribution. Preserve ties, report any regression, and require a negative paired interval versus both controls on both networks for a strong first-day low claim. No timing claim from this product. Freeze risk is for air temperature only. This secondary idea was added after looking at development data and before checking either method against the additional dates.

## Measurable precipitation

The forecasts are based entirely on FART, with the original weights and the three-hour adjustment fixed before this check. The comparison concerns at least one hour with 0.01 inch of liquid equivalent. A complete forecast/observation pair requires all hourly measurements in a period. Each of the 164 launches contributes many periods. The uncertainty estimates use 34 UTC start days and keep all forecasts and instruments on a given start day together. Different days may still share a large weather system.

| Network | Forecast hours | Three-hour periods | Wet | Reduction in Brier error vs local seasonal odds | Gain vs flat timing |
|---|---|---:|---:|---:|---:|
| ASOS | 1–12 | 407,949 | 29,915 | 41.95% | 10.69% |
| ASOS | 13–36 | 812,851 | 56,355 | 24.37% | 3.15% |
| ASOS | 37–60 | 811,978 | 50,531 | 7.16% | 0.42% |
| USCRN | 1–12 | 81,562 | 5,801 | 39.71% | 9.12% |
| USCRN | 13–36 | 162,814 | 11,459 | 22.67% | 2.60% |
| USCRN | 37–60 | 162,717 | 10,893 | 7.45% | 0.38% |

At F13–60 the three-hour forecast lowered squared probability error against the seasonal baseline by **16.12%** at ASOS (95% interval 12.44–20.15%) and **15.22%** at USCRN (11.47–19.22%). Independent sites use the nearby ASOS seasonal reference. Keeping the same chance flat across all four three-hour windows of each 12 hours cost 1.72% and 1.42%, respectively, relative to the flat forecast. When only one of the four was wet, the highest probability picked it 44.93% of the time at ASOS and 42.57% at USCRN. Conditioning on a single wet window limits how this result can be used in real time.

The six-hour forecast lowered probability error on its own verification sample by 20.58% and 18.95% vs seasonal odds at F13–60. The six-hour event has different odds and a different denominator. The best argument for showing longer periods after F36 is the tiny value of specifying a tighter time then.

**Persistence is still a problem.** Of 805,230 paired late ASOS periods, the three- and six-hour chances imply 36,295 with precipitation in both halves but only 29,108 occurred. The independent counts were 7,040 predicted and 6,067 observed in 162,409 pairs. F37–60 ASOS periods were wet 6.22% of the time while the forecast averaged 7.91%. More conservative late probabilities and better estimates of continuation would help. [A subsequent 31-launch check](fart-wet-spells-20261228.md) reduced the duration bias. Its change to three-hour odds was inconclusive. [All scores and counts](fart-station-replay-20261228/separate/rain.json)

## First freeze and temperature error

There were 74,611 ASOS and 16,735 USCRN complete station starts above 32 °F. A freeze required two consecutive readings at or below that temperature. The table counts first-hour predictions within ±3 h, with all the observed freezes as the denominator. The regression estimates a change to the hourly temperature. The simpler shift subtracts the average first-day low bias from 2025, subject to the same temperature, dew point and sunlight limits.

| Network and forecast | Timed hits | All observed freezes | Missed entirely | False calls | False share of forecast events |
|---|---:|---:|---:|---:|---:|
| ASOS FART | 5,320 | 12,546 | 4,206 | 655 | 7.28% |
| ASOS regression | 5,536 | 12,546 | 3,916 | 745 | 7.95% |
| ASOS simple shift | 6,398 | 12,546 | 3,238 | 1,027 | 9.94% |
| USCRN FART | 999 | 2,682 | 951 | 338 | 16.34% |
| USCRN regression | 1,030 | 2,682 | 899 | 379 | 17.53% |
| USCRN simple shift | 1,137 | 2,682 | 804 | 449 | 19.30% |

**Keep the original hourly forecast.** First-day low MAE improved with the regression by 0.027 °F at ASOS and 0.012 °F at USCRN. The paired intervals were 0.018–0.037 and 0.002–0.023 °F. Neither is a large practical difference. The extra false calls per thousand non-events were 1.45 and 2.92. The forecast false share increased on both networks. The simple shift added 5.99 and 7.90 false calls per thousand. Overall hourly error barely moved with the regression (3.156 to 3.152 °F at ASOS, 3.812 to 3.812 at USCRN). The daylight subset did not change. On observations of 65 °F or warmer, errors worsened slightly on both networks. A forecast-temperature cutoff cannot guarantee that every observed warm hour stays untouched.

## The coldest reading

The direct method predicts a **distribution of the minimum temperature** from a single location's 24-hour forecast. It leaves the weather fields unchanged. The fixed alternative applies one error distribution learned from 2025 to all points within a lead period. Both are evaluated at the median. Conditional quantiles are sorted and the chance of a reading at or below 32 °F is interpolated between them, limited to 1–99%. The existing FART map for the chance of freezing at a particular hour concerns a different event.

| Network and period | Complete lows | Original MAE | Fixed MAE | Conditional MAE | Original bias → conditional bias |
|---|---:|---:|---:|---:|---:|
| ASOS F01–24 | 98,794 | 2.455 °F | 2.313 °F | 2.272 °F | +1.189 → +0.272 °F |
| ASOS F25–48 | 98,727 | 3.382 °F | 3.228 °F | 3.167 °F | +1.374 → +0.059 °F |
| USCRN F01–24 | 20,613 | 3.645 °F | 3.454 °F | 3.450 °F | +1.345 → +0.398 °F |
| USCRN F25–48 | 20,599 | 4.289 °F | 4.092 °F | 4.112 °F | +1.418 → +0.078 °F |

The first-day changes versus original were −0.183 °F (95% interval −0.237 to −0.130) and −0.195 °F (−0.234 to −0.158). Against a simple fixed distribution, the conditional advantage was 0.041 °F at ASOS. It was just 0.004 °F at USCRN with an interval for the difference of −0.029 to +0.019. The second day slightly favored the fixed alternative at USCRN. For second-day observed minima ≥65 °F, errors rose from 2.246 to 2.403 °F at ASOS and from 3.051 to 3.108 °F at USCRN.

| Network and period | Fixed → conditional coverage of nominal 80% range | Interval score, °F | Brier error for any freeze |
|---|---:|---:|---:|
| ASOS F01–24 | 79.4 → 78.2% | 11.10 → 10.32 | .03273 → .03070 |
| ASOS F25–48 | 80.6 → 79.1% | 15.07 → 14.17 | .04009 → .03883 |
| USCRN F01–24 | 64.8 → 61.8% | 18.44 → 18.13 | .04894 → .04806 |
| USCRN F25–48 | 71.4 → 68.4% | 20.14 → 19.57 | .05136 → .05079 |

The interval score penalizes width and the distance a measurement falls outside the range. Lower is better. A narrower band that improves this score can still be overconfident. **Do not publish an 80% band.** Only 61.8% of independent lows fell inside it on day one. Check distance from the observation network, elevation differences and local conditions before generalizing beyond airports. [Temperature scores](fart-station-replay-20261228/separate/thermals.json)

## Reproduce the checks

In the observation-only research tree with the existing core F60 environment, use the same analysis root as the [experiment log](fart-storm-formation-20261228.md). No production scripts or data are written. The versioned JSON files carry the archive and program identities. All 84 focused tests passed.

1. On M5 run [new_dates](../scripts/fart_windows/new_dates.py) once for `training` and once for `separate`. The 2025 replay reproduced every hourly and six-hour precipitation probability. [Development inputs](fart-station-replay-20261228/training/forecasts.json) · [Additional inputs](fart-station-replay-20261228/separate/forecasts.json)
2. Run [cooling](../scripts/fart_windows/cooling.py) and [minimum](../scripts/fart_windows/minimum.py) with the root as a positional argument. Run each again with its own `--fit` receipt digest. The first check on the Mac encountered a linked station catalog before fitting. The resolved catalog had the exact pinned digest. [Hourly fit](fart-station-replay-20261228/training/fit.json) · [Hourly issue](fart-station-replay-20261228/separate/cool.json) · [Low fit](fart-station-replay-20261228/training/low-fit.json) · [Low issue](fart-station-replay-20261228/separate/low.json)
3. Copy only these private research forecasts and recorded fits to Vibe. Run [new_observations](../scripts/fart_windows/new_observations.py), [rain_timing](../scripts/fart_windows/rain_timing.py) and [low_metrics](../scripts/fart_windows/low_metrics.py) under `scripts.fart_windows` against the same relative analysis root. Use [whole-day resampling](../scripts/fart_windows/replay_metrics.py). The ASOS history uses 23 hours from December 31 for the January 1 cases if needed. An absent prior hour at USCRN makes that particular complete-history check ineligible. [Observation receipt](fart-station-replay-20261228/separate/observations.json)
4. The [Vibe recount](../scripts/fart_windows/extra_audit.py) reproduced all M5 adjusted hourly and low quantile arrays exactly. It repeated the three- and six-hour Brier errors and measured event counts using direct sums, plus absolute error for five estimates on 238,733 24-hour lows. [Audit](fart-station-replay-20261228/separate/audit.json) · [Tests](../tests/test_plains_storm_station_replay.py)
