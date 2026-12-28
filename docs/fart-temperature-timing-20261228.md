# Can the two forecasts time a temperature drop?

[Additional 164 FART starts](fart-station-replay-20261228.md#the-coldest-reading) tested two ways of estimating the low. The conditional median helped compared with the minimum of the hourly forecasts. The interval was overconfident on independent thermometers. No release.

## Design at 21:40 UTC on December 28

The owner asked for a different direction from radar. In addition to [precipitation at the ground](fart-precipitation-windows-20261228.md), check a question that an hourly thermometer can answer directly. When will the temperature first fall to freezing and stay there for at least two reports? Separately, can we anticipate a rapid temperature drop in any season? A station air temperature alone does not establish frost, road ice, precipitation type or frontal passage. Research only.

This comparison uses the **same 30 2026 issues** as the [Astra archive](fart-astra-archive-20261228/README.md). These dates have already been scored for aggregate temperature errors. This new timing test is exploratory, with no fitting, model selection or release on this sample. The forecast choices and thresholds below were recorded before computing new event counts.

* Use the fixed archived FART station reconstruction, Astra program, the program with Astra decisions and a repeat of the previous 24 measured hours at the same clock times. A site must have all reports for the prior day ending at launch and through hour 60. Keep the comparison paired. Report attrition. An absent reading never becomes a warm or dry station.
* For the freeze test start with sites above 32 °F at launch. Check every first pair of readings at or below 32 °F. Call the earlier report the first hour, F01–59. Report a single-hour sensitivity through F60. Also check for the first 10 °F or larger drop over three hours on the full sample. Only use drops entirely inside the forecast from the common observed launch temperature onwards. An ordinary evening cooldown can qualify.
* Count correct event forecasts and misses at all times. Credit a timed hit only when both predict and observe the event and their first times are within three hours. A timing miss counts against the numerator. Give missed and false events, timing errors on co-detections, and false alarms per thousand no-event locations. Show separate detection by early, middle and late observed first time. Include a 10,000 draw paired bootstrap resampling whole starts. Show the minimum temperature error for hours 1–24 and 25–48 too.
* Reproduce the original archived station temperature counts and errors before accepting the comparison. These are the 30 portable-program replays. Keep the direct 18Z and 20Z forecasts separate. Use only primary observations as truth. No outside forecast contributes to these calculations.

## Temperature results at 21:44 UTC

**FART has an advantage timing a freeze.** Of 19,650 station starts, 16,544 had complete reports, and 15,100 of those started above freezing. At 2,432, the temperature fell to 32 °F or below on two successive hours. This happened on 23 of 30 start dates. All hours are relative to the forecast start, so the first 24-hour low is not necessarily a calendar night's low.

| Forecast | Detected in 60 h | First hour within ±3 h | Misses | False forecasts | False per 1,000 non-events | Mean absolute timing error when detected |
|---|---:|---:|---:|---:|---:|---:|
| FART reconstruction | 71.8% | 1,182 (48.6%) | 686 | 126 | 9.95 | 6.16 h |
| Astra program | 45.0% | 638 (26.2%) | 1,338 | 215 | 16.97 | 8.25 h |
| With Astra decisions | 45.0% | 638 (26.2%) | 1,338 | 216 | 17.05 | 8.25 h |
| Repeat yesterday | 55.2% | 480 (19.7%) | 1,089 | 457 | 36.08 | 12.32 h |

A paired 95% interval for FART's advantage in timing over Astra with decisions was +11.4 to +31.1 percentage points. Over repeating yesterday it was +17.0 to +38.1 points. With a single report sufficient, the timed detection rates were 44.0%, 24.5% and 20.8%. The differences between the two Astra versions were very small. A forecast event can miss the three-hour goal even when it fell within the 60 hours. Timing errors on detected cases exclude misses, while the timed detection rates include them.

| Observed first hour | Events | FART within ±3 h | Astra with decisions within ±3 h |
|---|---:|---:|---:|
| 1–12 | 1,062 | 699 (65.8%) | 492 (46.3%) |
| 13–36 | 952 | 409 (43.0%) | 135 (14.2%) |
| 37–59 | 418 | 74 (17.7%) | 11 (2.6%) |

A broader window is warranted farther out. FART's average forecast time for freezes that both occurred and were forecast was 3.06 hours late. More than half the events after hour 36 were missed or timed outside three hours. Yesterday's first repeated event must fall within the first repeated day if it occurs, with a possible extra hour for confirmation across the day boundary.

| Minimum air temperature | FART | Astra with decisions | Repeat yesterday |
|---|---:|---:|---:|
| Mean absolute error in F01–24 | 2.39 °F | 4.09 °F | 5.13 °F |
| Within 3 °F in F01–24 | 70.6% | 49.5% | 47.4% |
| Mean absolute error in F25–48 | 3.30 °F | 5.97 °F | 6.48 °F |
| Within 3 °F in F25–48 | 55.4% | 36.1% | 39.5% |

FART's mean low-temperature bias was +1.07 °F and +1.01 °F in these two periods. On the separate question of the first 10 °F fall in three hours, 11,365 station periods qualified. FART timed 40.8% within three hours, Astra with decisions 20.5% and repeating yesterday 40.4%. The difference against yesterday ranged from −3.19 to +4.01 points, so a timing advantage is unclear. Yesterday's repeated pattern made 1,762 false calls versus 216 from FART and 168 from Astra. An ordinary sunset drop counts. This test alone cannot establish front timing.

[Reconstruction](../scripts/fart_windows/thermometers.py) · [Receipt](fart-temperature-timing-20261228/temperatures.json) · [Timing code](../scripts/fart_windows/temp_change.py) · [Scores](fart-temperature-timing-20261228/report.json). The paired forecasts reproduced 32,400 station totals from the original comparison of 1,151,027 hourly measurements, with the largest numerical difference below 4 × 10⁻¹¹. A second count in Fahrenheit scanning individual station records agreed exactly on all four sets of timed detections, false calls and misses.
