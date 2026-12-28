# Can FART tell a passing shower from a longer wet spell?

**Better estimates of how often both halves are wet. Little evidence of better placement.** Keeping the existing six-hour chance, the new calculation cut the excess number of periods predicted to be wet in both halves from 1,126 to 443 at ASOS. It came within ten of the measured USCRN count. Scores for the individual three-hour windows were inconclusive, and a 50% cutoff missed more events. Keep the preview unchanged and the method out of production. [Results](#results-at-2208-utc) · [Period preview](fart-precipitation-windows-20261228.md)

## Test design before additional replays · December 28 at 22:02 UTC

The [station comparison](fart-station-replay-20261228.md) indicated too many predictions of measurable precipitation in both halves of a six-hour period. Treat this as a timing question. Each half is wet if any hour reaches 0.01 inch liquid. The four possibilities are neither half, the first half only, the second only and both. Two wet halves do not prove that precipitation was continuous.

**Candidate.** Keep FART's hourly and six-hour probabilities exactly as in the existing [private timing calculation](fart-precipitation-windows-20261228.md). Given a wet six-hour period, fit one regularized three-class regression for the other three possibilities on verified, complete 2025 ASOS periods. Inputs may include the shape of FART's own hourly odds inside and next to the period, dew point depression, sky, wind, temperature, lead and the six-hour chance. Restrict any change to the hourly bounds and the fixed six-hour total, using the existing consistency calculation. No external forecast can contribute. The comparator is the adjusted probability from the private preview. Do not replace a probability, graphic or model used on the website.

**Additional weather.** Choose a clock grid on 2026 January 3 at 02 UTC through December 20 at 22 UTC in four-hour steps. Exclude all starts within 60 hours of any of the previously examined 30 + 164 starts. Use the earliest remaining clock and then the next at least 85 hours after the preceding selection. This defines 31 starts, including all seasons. Their future 60-hour precipitation verification windows have no overlap with earlier tests here. Other FART work may have seen a date. Do not call the sample a permanent untouched holdout. Use the archived primary observations on M5 to run the frozen FART surface forecasts, separately from the Vibe gauge comparison. Verify the method against existing 2025 launch outputs first. If an input time is unavailable, record it explicitly with no substitute date.

**Criteria.** Score F13–60 first, F01–12, F13–36 and F37–60 separately. Use complete six-hour groups including the dry ones, keeping locations and periods paired. Require lower mean Brier error for the three-hour marginal probabilities and lower summed four-state Brier error on both ASOS and USCRN. Use paired 95% intervals resampling whole starts. An interval that includes zero is inconclusive. Inspect the separate Brier error for both halves wet, observed versus expected counts, any increase in missed precipitation or in false share at a fixed 50% threshold, and position within the pair. Keep raw, adjusted and candidate calculations separate. A promising test leads to prospective checks, never automatic promotion.

This test concerns station probabilities. The three-per-thousand guard on false radar coverage still applies separately to any proposed radar change.

## Before opening the 31 dates

The M5 forecast path reran all nine FART surface members from archived reports with the project's own upper-air and surface adjustments. Only the station surface forecasts are needed here. Those are computed before the long-range profile transition. The first eight 2025 launches compared 2,200,800 station values against the earlier frozen outputs. All seven fields agreed exactly. The score calculation is separate and never calls an external model.

## Follow-up at 22:06 UTC

The 50% cutoff reduced both hits and false calls. Check whether the placement of wet odds changed when the two methods call the same number of stations. This is a secondary ranking check after reading the original result. At each issue and three-hour lead separately, retain the number of stations the previous method put above or at 50% on the paired sample, and count observed events in that many highest candidate probabilities. Fractional credit for ties at the boundary. Repeat once at 20% for sensitivity. A changed threshold can affect detection and false alarms even when the order is similar. Do not change the original decision criteria.

## Results at 22:08 UTC

The 2025 training sample contained 107,700 wet periods, with 31,967 first-only, 33,220 second-only and 42,513 wet in both halves. The M5 generated all 31 new runs and saved their probabilities before opening the corresponding gauges. Vibe reproduced the old and six-hour odds exactly, and the new three-hour odds to within 2.23 × 10⁻¹⁶. Each start has ten consecutive six-hour periods at 655 ASOS locations and 132 independent locations, before eligibility checks.

| F13–60 | ASOS | USCRN |
|---|---:|---:|
| Complete six-hour groups | 152,040 | 30,459 |
| At least one wet half | 17,020 | 3,409 |
| Both halves wet, measured | 6,478 | 1,351 |
| Both halves wet, previous expected count | 7,604 | 1,472 |
| Both halves wet, new expected count | 6,921 | 1,341 |
| Wet in both when probability was zero, previous → new | 132 → 1 | 33 → 0 |
| Three-hour Brier error, previous → new | .060910 → .060651 | .060097 → .059821 |
| Four-outcome Brier error, previous → new | .181487 → .180685 | .178555 → .177847 |

The expected counts sum the probabilities, with no threshold. A close aggregate alone says little about individual hours. Counting a tie as half correct, the forecast picked the right half 59.91% → 59.76% at ASOS and 59.86% → 59.23% at USCRN when just one half was wet.

| Relative reduction in probability error, 95% paired interval | ASOS | USCRN |
|---|---:|---:|
| Three-hour periods, F13–60 | 0.426% [−0.295, +1.227] | 0.459% [−0.252, +1.206] |
| Four possible outcomes, F13–60 | 0.442% [+0.098, +0.827] | 0.397% [+0.036, +0.791] |
| Both halves wet, F13–60 | 1.895% [−0.165, +4.233] | 1.772% [−0.235, +4.019] |
| Four possible outcomes, F01–12 | 1.045% [+0.737, +1.360] | 0.777% [+0.265, +1.269] |
| Four possible outcomes, F13–36 | 0.517% [+0.306, +0.780] | 0.445% [+0.166, +0.739] |
| Four possible outcomes, F37–60 | 0.370% [−0.195, +0.968] | 0.347% [−0.249, +0.984] |

The four-outcome score showed improvement across F13–60 on both networks. The intervals for three-hour probabilities included zero on both. At F37–60 even the improvement in the combined score was uncertain. The candidate did not pass the full test.

**At the fixed 50% threshold** the new calculation lost 219 ASOS and 53 USCRN hits while eliminating 291 and 55 false calls. The false share fell from 47.15% to 45.93% and 41.13% to 39.77%. The earlier forecast missed 21,025 of 23,498 ASOS wet halves and 4,239 of 4,760 USCRN wet halves. The threshold is for diagnosis. A probability well below 50% may still matter for a real decision.

**At the same number of calls**, the forecast went from 2,473 to 2,502 hits among 4,679 calls at ASOS and stayed at 521 among 885 calls at USCRN. With the more inclusive counts set by 20%, hits went from 11,436 to 11,426 and 2,335 to 2,347. All paired intervals for the change in detection included zero. The evidence concerns the probabilities of types of wet periods. It does not justify changing storm placement.

### Verification and locations

* On M5, [weather replay](../scripts/fart_windows/wet_replay.py) without a proof produced the [2025 path check](fart-wet-spells-20261228/check.json). Repeating it with `--proof` and that digest made the [31 forecasts](fart-wet-spells-20261228/weather.json). Each calculation used only its available primary measurements and FART internals.
* [Fit and issue](../scripts/fart_windows/duration.py) created the [2025 fit](fart-wet-spells-20261228/coefficients.json) and [issued probabilities](fart-wet-spells-20261228/issued.json). The three-way fit uses regularized multinomial logistic regression conditioned on the six-hour event. The previous odds in this check are the adjusted three-hour estimates in the private preview. Neither version is used to alter the other forecasts.
* On Vibe, the [paired test](../scripts/fart_windows/duration_check.py) made [these counts, losses and intervals](fart-wet-spells-20261228/scores.json). The [equal-count check](../scripts/fart_windows/duration_rank.py) reproduced the original 50% totals before [reranking](fart-wet-spells-20261228/rank.json). [Tests](../tests/test_plains_storm_wet_periods.py). Research files under `$J/unified/qc/windows/duration` on both systems. All comparisons hold the six-hour definition fixed.
