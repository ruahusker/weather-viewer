# Does FART know when it will rain?

**Yes, at the scale of a few hours.** The most useful forecast beyond tomorrow is the chance of a wet period. The closer you get to the event, the more useful the specific three-hour time slot becomes. These are research results from historical observations. The live viewer has not changed.

[Download the point forecast](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-precipitation-windows-20261228/preview/review.html). Save the file, open it in a browser and choose a station or date. No server is needed. The **Lowest daytime chances** section compares full three-hour slots from 7 AM to 7 PM, marking every tied minimum. Select a time to see that row and any corresponding measurement. See the [daytime check at two networks](fart-dry-window-20261228.md#daytime-results-at-2219-utc). The **Auto** view shows three-hour probabilities through F36 and six-hour probabilities after it. The wider view is a display choice based on the decline in exact timing skill. There are 655 locations, 30 historical replays with gauge checks and a December 28 snapshot. A missing comparison is shown as a dash. [File receipt](fart-precipitation-windows-20261228/preview/review.json)

At Boston Logan on the May 14 06Z replay, the 5–8 AM local forecast gave 57% odds. The first measured precipitation fell in the 2–5 PM window. The gauge recorded 0.08 and 0.11 inch during two successive three-hour windows. June 4 at 18Z shows a different error. FART gave the last three-hour window a 4% chance, and the airport measured 0.05 inch. These examples were selected for inspection after scoring.

[The check on 164 additional starts](fart-station-replay-20261228.md#measurable-precipitation) also found less than half a percent benefit from distinguishing three-hour windows beyond F36, with persistent wet conditions overpredicted.

[Choosing a drier period](fart-dry-window-20261228.md) lowered the chance of encountering measurable precipitation at both networks. The test assumed all four three-hour options were usable.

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

## Consistency check after scoring at 21:27 UTC

The first private preview compared the new three-hour probability with the existing six-hour chance. At the Kansas City International pixel of the 20Z launch, the F01–03 estimate was 26.25%, while the official F01–06 chance was 14.89%. The most likely individual hour also had a 14.89% chance. A shorter window cannot have a higher chance if the definitions are the same.

This was found after inspecting results. Keep the original sample, scores, calibration and timing evidence. For a separate display calculation make the smallest squared change to the two three-hour chances subject to the existing hourly and six-hour bounds. The new values must each be at least the largest chance of any hour they contain and at most the smaller of their summed hourly chances and the full six-hour chance. The two chances together must sum to at least the six-hour event. First absorb numerical storage roundoff if the displayed grid's six-hour chance is just beyond the hourly bounds. Only use the non-overlapping F01–06, F07–12 and subsequent periods. Repeat all three-hour tests and describe any loss. No re-fitting. No adjustment may use the verifying weather.

For the [20Z site snapshot](../scripts/fart_windows/live_case.py), the underlying 1 h and 6 h grid values were read at 21:21 UTC. Treat F01–03 as retrospective and test the new adjustment prospectively from F04 onward once frozen. This is a separate probability calculation, with no influence on any issued weather field.

### Corrected odds in the point preview at 21:38 UTC

The 2026 airport archive had 196,500 pairs. At least one half exceeded the full chance in 10,553 pairs. The two halves summed to less than the full chance in 43,695 pairs. Average absolute change per three-hour slot was 0.081 percentage point. In 1,088 of 393,000 slots the change exceeded five points. For Kansas City the two displayed chances now agree at 15% for the first three and first six hours.

One early internal check incorrectly required all solutions to lie on the line where the two chances add up exactly to the six-hour chance. When both halves can be wet, that line can lie entirely outside the feasible region. The check stopped before writing an adjusted forecast. The [fixed calculation](../scripts/fart_windows/coherence.py) uses the line only when the sum would be too low. The [replay](fart-precipitation-windows-20261228/independent/replay.json) of 237,600 independent-gauge hourly estimates matched the original exactly. The [forecast-only receipt](fart-precipitation-windows-20261228/aligned/prediction.json) includes the [20Z snapshot](fart-precipitation-windows-20261228/current/sample.json). It was frozen at 21:28 UTC. Small rounding adjustments to the issued six-hour chance in that snapshot reached at most 0.0201 percentage point.

| Period and network | Original Brier error | Corrected Brier error | Gain vs seasonal odds | Gain vs flat timing |
|---|---:|---:|---:|---:|
| F01–12 ASOS | .042444 | .042468 | 38.93% | 11.11% |
| F13–36 ASOS | .057174 | .057131 | 22.24% | 2.24% |
| F37–60 ASOS | .064003 | .064002 | 11.04% | 0.58% |
| F13–60 ASOS | .060585 | .060563 | 16.71% | 1.37% |
| F13–60 USCRN | .059151 | .059110 | 15.16% | 1.52% |

The first twelve hours worsened slightly at ASOS. Interpret the correction as a consistency fix. Both gauges indicate too much persistence. Across 147,740 complete ASOS pairs at F13–60, the implied chances predicted 7,796 wet in both halves against 6,698 observed. At USCRN the figures were 1,532 and 1,261. There were also 289 ASOS pairs and 57 USCRN pairs where the observed combination had zero implied probability. Avoid using that implied joint distribution to assert an exact onset or duration. [Full adjusted check](fart-precipitation-windows-20261228/aligned/checked.json) · [Test calculation](../scripts/fart_windows/consistency_check.py)

The [preview generator](../scripts/fart_windows/preview.py) uses the adjusted three-hour and original six-hour odds with consistency-preserving whole-percent rounding. The amounts are the sum of the existing hourly liquid predictions, rounded independently in each view. Measurement coverage and event counts agree with the scored samples. The [offline browser test](../tests/fart-precipitation.browser.cjs) checks all 203,050 pairs, measured counts, local clocks, missing measurements, example dates and eight browser widths. The viewer and operational fields are unchanged.

## Forward check planned at 21:58 UTC

Use the already frozen [20Z station snapshot](fart-precipitation-windows-20261228/current/sample.json) and [adjusted probabilities](fart-precipitation-windows-20261228/aligned/prediction.json) on the exact ASOS readings retained by the direct Astra evaluation. Use only complete three-hour and six-hour periods. Exclude F01–03 and the six-hour period overlapping those hours from this prospective score. The underlying probabilities are from the public run. The adjustment was fixed at 21:28 UTC before the beginning of the F04–06 period at 23Z.

Report Brier error against the prior station baseline and the maximum individual-hour chance. Keep categorical wet calls from each forecast's hourly amounts in a separate comparison using the same 0.01-inch threshold. The direct Astra forecast did not issue matching probabilities. Require the same sites for both amount forecasts and the launch report. Live observations lack the retrospective whole-month gauge check. A single weather system, adjacent station readings and multiple valid windows do not establish an improvement on their own.
