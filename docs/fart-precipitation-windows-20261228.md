# Does FART know when it will rain?

**Yes, at the scale of a few hours.** The most useful forecast beyond tomorrow is the chance of a wet period. The closer you get to the event, the more useful the specific three-hour time slot becomes. These are research results from historical observations. The live viewer has not changed.

## Results from the 30 earlier launches

At hours 13–60, a three-hour probability made from FART's existing hourly probabilities reduced mean squared probability error by **16.68%** compared with local seasonal odds. It won on 29 of 30 launch days. Of 297,874 station windows, 24,040 were wet. The average probability was 8.63% and the observed frequency was 8.07%. The method leaned wet, especially beyond hour 36.

| Forecast hours | Three-hour windows | Wet windows | Error reduction vs local odds | Error reduction vs flat timing |
|---|---:|---:|---:|---:|
| 1–12 | 74,800 | 5,672 | 38.96% | 11.23% |
| 13–36 | 149,092 | 12,159 | 22.18% | 2.22% |
| 37–60 | 148,782 | 11,881 | 11.04% | 0.60% |
| 13–60 pooled | 297,874 | 24,040 | 16.68% | 1.37% |

**How much is timing worth?** In each complete 12-hour period, keep the same average probability but remove the variation across four three-hour windows. Compared with this flat forecast, accurate ordering lowered error by 1.37% at F13–60, with a 95% interval of 0.89–1.94%. It beat the same four windows in reverse order by 4.98% (3.93–6.27%). Against local seasonal odds, the interval was 12.01–22.21%. Most of the useful information farther out concerns the broader wet period.

**Could you plan around a single wet window?** Among 72,841 complete late station periods, only 5,864 had exactly one wet window. In those cases alone, always choosing one of the four at random would average 25%. FART picked the right window 43.11% of the time (41.12–45.20%). The local climate baseline got 29.68%. This score assumes someone already knows the other three windows will be dry. It does not measure the accuracy of declaring a specific start time in advance.

| Forecast hours | Single wet window | FART first choice | Local odds first choice | FART when dry at start |
|---|---:|---:|---:|---:|
| 1–12 | 1,436 | 59.40% | 32.38% | 54.63% |
| 13–36 | 2,937 | 47.46% | 29.30% | 44.69% |
| 37–60 | 2,927 | 38.74% | 30.06% | 36.04% |

### What to try on the viewer

Give each point a row of three-hour wet chances, with a wider six- or twelve-hour summary farther out. For a specific date and location, show time in the local zone and define “wet” as a measurable hour of liquid equivalent. The precipitation could be rain, freezing rain or snow. A separate phase product is needed to label it. Keep the existing radar layer accessible. Validate arrival, clearing and amounts separately before adding them. A window with a 60% chance of measurable precipitation does not imply it rains 60% of those three hours.

### Checks on the result

| Width at F13–60 | Local odds | Repeat launch | Largest hourly | Independent hours | FART or fitted window | Skill vs local odds |
|---|---:|---:|---:|---:|---:|---:|
| 1 h | .04576 | .08427 | .03976 | .03976 | .03976 | 13.11% |
| 3 h | .07271 | .11154 | .06242 | .06573 | .06058 | 16.68% |
| 6 h | .09985 | .14191 | .08769 | .09777 | .07900 | 20.88% |
| 12 h | .13686 | .19066 | .12697 | .14240 | .10469 | 23.51% |

Lower Brier error is better within a row. Event frequency changes with window length. Compare each forecast to its own reference. The current six-hour calculation has considerable information. The three-hour blend improved probability error over taking the largest hourly probability. The simpler maximum ranked the right slot 43.38% of the time, essentially tied with the blend for first choice.

The M5 produced the station replays, the ten-year baseline, the 2025 weights and the first 2026 evaluation. Vibe reran the computation. Replacing the loop over adjacent bin edges with its equivalent Python iterator and rerunning on x86 gave a maximum numerical difference of 2.23 × 10⁻¹⁶ or less. A [separate calculation](../scripts/fart_windows/recount.py) started again from the archived hourly reports on Vibe. It matched all 55,018,626 historical three-hour windows used for the climate baseline, the wet counts, the three-hour error scores, timing gains and first choices. All sites, times and forecasts of a launch are resampled together in 10,000 draws. These 30 dates have been used in other weather tests. [Independent gauges](#independent-gauge-result-at-2119-utc) confirm the pattern. Additional dates would test whether it carries over to other weather.

[Gauge handling](../scripts/fart_windows/gauges.py) · [Weights and forecasts](../scripts/fart_windows/fit.py) · [Scoring](../scripts/fart_windows/verify.py) · [Frozen weights](fart-precipitation-windows-20261228/issued.json) · [Scores, counts and probability bins](fart-precipitation-windows-20261228/report.json) · [Independent recount](fart-precipitation-windows-20261228/recount.json)

## Design

**Question recorded December 28 at 21:05 UTC.** The owner asked for another direction after the Astra trials. Investigate the timing of measurable liquid precipitation on the ground, including the liquid equivalent of snow. Keep the operational forecast unchanged. The current public fields already include the chance that one hour reaches 0.01 inch, the chance any hour in six does, and a 24-hour product. The new question is whether the station can distinguish **which three hours** will be wet and whether that adds information to a broader wet period.

## What would count as useful

* Reconstruct the observation-only FART rain pathway at the same station pixels as the [30-date comparison](fart-astra-archive-20261228/README.md). Use 144 launches in 2025 as development data. Use exactly the same 30 already-scored 2026 launches as the Astra trial for the paired year check. Prior work has seen these weather periods. This is an exploratory check, with no model promotion or selection on 2026.
* Use the observation archive and the FART weather calculated at launch. No other weather forecast, reanalysis, analyzed precipitation or model-filled observation. Reconstruct the numerical station forecast from the frozen drivers without late live corrections. Separate forecast extraction from the verification observations. Use the monthly gauge completeness test for labels. Require measured amounts for **all** hours in a window. Treat a trace as below 0.01 inch. Do not assign zero to missing reports.
* Compare one, three, six and twelve hours, in non-overlapping windows. Report F01–12, F13–36, F37–60 and pooled F13–60. A wet window has at least one hour with at least 0.01 inch. Estimate how often that happens locally from earlier observations by station, month and time. Include a persistence forecast based on the last known hour at launch. Keep common support and use mean squared probability error (Brier score), calibration and event counts. Avoid comparing raw losses across different event frequencies.
* Start with the existing one-hour and six-hour FART probabilities. For a new window, use both the largest hourly probability and the chance implied by independent hourly predictions as transparent benchmarks. Check a calibration learned on earlier data. Report any loss as well as any gain. Do not rely on a broad wet region to demonstrate timing. In each 12-hour period compare the four three-hour forecasts against the same probabilities in reverse order and a forecast flat across all four windows. Within periods with exactly one wet window, check how often the forecast ranks the right three hours first, with fractional credit for ties. Report the fraction of periods that qualify.
* Use whole launch groups when quantifying uncertainty. Geographically nearby stations and hours are not independent. Keep the public radar thresholds separate. The foundation for a new display would be a positive timing result in addition to useful broad precipitation probabilities. The evidence needed for sharp arrival and clearing estimates is stronger still.

## Paired test chosen before scoring at 21:08 UTC

The M5 [reconstructed](../scripts/fart_windows/extract.py) all 60 hourly rain forecasts from the archived FART numerical drivers at 655 ASOS sites. 645 have the static rain gauge flag. Hourly precipitation and the published 6-hour probability logic include the local weather response, precipitation specialist and the wet-event bounds. The reconstructions omit live corrections. Forecast hashes are `93f2dce5922e1c6c2d0fc10dbc5bf4826937742a3a5d1c7a605466a8702b8eea` and `3fc0eb42a2952ce5bf056b21f5cef221c93f300cf454b1b21ff754b53ab60684`. The 2026 launches are at least 172 hours apart.

1. Estimate station, ending UTC hour and month event frequencies on 2015–24 measured hourly reports. Use 60 equivalent windows of shrinkage toward that station's month, which itself has 120 toward the national month. Likelihood is for measurable precipitation in any hour. When estimating persistence, reuse the most recent launch-hour wet/dry report at the same location. Do not use subsequently revised coverage as a predictor.
2. The raw three-hour and twelve-hour references are the maximum hourly probability and the independent union, one minus the product of dry probabilities. Estimate a single weight per lead range and window width on **2025 only** by minimizing squared error between these endpoints, constrained to [0,1]. Report the raw endpoints too. Leave the native 1- and 6-hour probability calculation alone. Evaluate timing on 2026 using that frozen weight and the raw hourly-maximum ranking. Do not choose a new method on the 2026 sample.
3. Compare Brier error with the station baseline and persistence at each width. Evaluate three-hour timing on complete 12-hour groups, including those with zero or multiple wet windows. Compare the original four probabilities with both their mean and their reversal. Keep groups in their original lead ranges F01–12, F13–36 or F37–60. Pool the two later groups for the primary late check. Show the correct top slot among groups with a single wet window and compare the local baseline on the same groups. Add a check among groups starting with a dry gauge. Estimate paired intervals by resampling all stations and times of a 2026 issue together. No independence assumption across station reports.

## Separate instruments selected before the check at 21:17 UTC

Check the three-hour forecast on NOAA USCRN hourly precipitation gauges. Use every in-domain instrument in the existing annual archive with identifying location, on all 30 launches. These are additional gauges on the same weather. No fitting on these observations. Use the same FART method, 2025 coefficients, complete windows and timing comparisons. Require at least 0.254 mm during one hour. The resolution of these instruments differs from the ASOS reporting convention.

For a local seasonal reference, use the nearest eligible ASOS gauge's 2015–24 frequencies and report its distance. This is a proxy. Treat the comparison with flat or reversed timing within a 12-hour period as the primary independent-instrument check. Report the fraction with one wet window as before. Use the last issued hour's measurement at the gauge as a persistence comparison only. Today’s reference observations never enter a forecast.

### Independent gauge result at 21:19 UTC

The M5 made the [fixed forecasts](fart-precipitation-windows-20261228/independent/forecast.json) for all 132 instrument locations before Vibe opened the hourly amounts. Of those, 129 had at least one complete comparison. The reader skipped 32 empty annual records and used the actual hour-ending timestamps. A missing report could never count as dry. Given the instrument precision, 0.2 mm remained below the 0.254 mm threshold. The reference ASOS gauge was a median 38.6 km away. These are independent instruments on the same 30 weather dates.

| Hours | Complete 3-hour windows | Wet | Error reduction vs nearby seasonal odds | Timing gain vs flat | Correct top slot when one was wet |
|---|---:|---:|---:|---:|---:|
| 1–12 | 14,947 | 1,097 | 32.35% | 7.19% | 55.49% of 328 |
| 13–36 | 29,857 | 2,469 | 21.57% | 2.39% | 44.39% of 597 |
| 37–60 | 29,814 | 2,160 | 7.80% | 0.65% | 37.25% of 655 |

Across F13–60, the three-hour forecast reduced probability error by 15.10% vs nearby seasonal odds (95% interval 9.97–21.02%), 1.51% vs flat timing (0.97–2.14%) and 5.15% vs reversed timing (3.82–6.73%). Among the 14,833 complete 12-hour periods, 1,252 had exactly one wet slot. That slot ranked first 40.65% of the time (37.17–44.12%). At F37–60 the mean chance of 8.36% exceeded the observed 7.24%. A wider view is appropriate at those leads.

[Forecast method](../scripts/fart_windows/instruments.py) · [Gauge check](../scripts/fart_windows/check_instruments.py) · [Complete outcome](fart-precipitation-windows-20261228/independent/report.json)
