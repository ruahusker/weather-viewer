# Choosing a drier three-hour period

## Question set at 22:12 UTC on December 28

If someone has four interchangeable three-hour periods, how often can they avoid measurable precipitation by picking the lowest chance in the [point forecast](fart-precipitation-windows-20261228.md)? A good average probability score does not guarantee useful choices.

Use the [164 launches on 34 start days](fart-station-replay-20261228.md) and check the [31 separate starts](fart-wet-spells-20261228.md) on their own. These dates have already been examined for other measures. Do not pick new thresholds, retrain anything, or release a new forecast on this evidence. The additional wet-spell calculation stays excluded. Use the original three-hour and six-hour probabilities rounded exactly as in the preview. Report ASOS and USCRN separately.

Take consecutive 12-hour periods starting at launch with a launch report and all twelve gauge readings. A three-hour slot is wet if at least one hour records 0.01 inch of liquid equivalent. Ignore how much rain falls over that threshold. All four choices count, including nights. Compare with picking at random, the earliest option, the driest choice according to 2015–24 airport climate for that month and time, the lowest peak hourly chance in each slot, and randomly picking a half of the lower-risk six-hour window. USCRN uses the previous airport climate proxy. Average all tied choices equally. Report actual exposure, forecast risk at the choice, and paired 95% intervals on differences, resampling UTC launch days. A reduction means fewer wet choices.

The main comparison is against random choice at F13–36. Check F01–12 and F37–60 too. Especially at late hours, check how much of the benefit is already available from a coarser six-hour display. As a diagnostic, separate blocks in which the displayed three-hour chances differ by at least 20 percentage points. This subset is selected from forecasts alone. It cannot represent the frequency of success across all days. An unmeasured hour invalidates the entire choice.

## Results at 22:14 UTC

**Picking the lowest displayed chance worked.** For hours 13–36, that choice avoided about 23 wet outings per 1,000 decisions in the larger airport test. The independent gauges showed almost the same change. On the second set of dates, the corresponding figures were 20 and 23 per 1,000. The weather sometimes ruled out every choice. These rates describe all complete decisions, including days when all four options were dry.

The table shows the **percent of choices that got wet**, so lower is better. The last column is the absolute reduction against random choice, in percentage points. The interval is for that difference. Six-hour choice means picking either half at random from the better six-hour period. The other columns use three-hour slots.

| Starts | Gauges | Hours | Decisions | Random | First | Local climate | Six-hour choice | Lowest displayed | Reduction and 95% interval |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 164 | Airport | 1–12 | 99,934 | 7.34% | 7.34% | 6.85% | 4.93% | 3.72% | 3.62 (2.82–4.53) |
| 164 | Airport | 13–36 | 198,463 | 6.93% | 7.16% | 6.55% | 5.31% | 4.65% | 2.29 (1.72–2.92) |
| 164 | Airport | 37–60 | 198,481 | 6.24% | 6.09% | 5.72% | 5.36% | 5.03% | 1.21 (0.89–1.53) |
| 164 | USCRN | 1–12 | 20,274 | 7.12% | 7.24% | 6.59% | 4.88% | 3.83% | 3.28 (2.49–4.28) |
| 164 | USCRN | 13–36 | 40,436 | 7.03% | 7.04% | 6.57% | 5.51% | 4.83% | 2.20 (1.71–2.74) |
| 164 | USCRN | 37–60 | 40,454 | 6.70% | 6.56% | 6.00% | 5.84% | 5.52% | 1.19 (0.80–1.59) |
| 31 | Airport | 1–12 | 18,823 | 7.96% | 7.59% | 7.03% | 5.49% | 4.12% | 3.84 (3.22–4.51) |
| 31 | Airport | 13–36 | 37,713 | 7.80% | 7.87% | 7.33% | 6.42% | 5.80% | 2.00 (1.44–2.60) |
| 31 | Airport | 37–60 | 37,111 | 7.67% | 7.82% | 7.13% | 6.69% | 6.23% | 1.44 (0.93–2.04) |
| 31 | USCRN | 1–12 | 3,799 | 7.88% | 7.27% | 7.38% | 5.73% | 4.32% | 3.56 (2.84–4.34) |
| 31 | USCRN | 13–36 | 7,565 | 8.37% | 8.71% | 7.76% | 6.66% | 6.11% | 2.26 (1.68–2.88) |
| 31 | USCRN | 37–60 | 7,586 | 7.22% | 7.37% | 6.75% | 6.18% | 5.72% | 1.50 (0.81–2.25) |

### When it matters

* At F13–36 the airport sample contained 9,004 choices where the displayed odds differed by 20 points or more. In these 4.5% of cases the wet rate fell from 31.67% to 13.51%. At USCRN it fell from 31.86% to 13.36%. In the separate sample the reduction was smaller, from 26.00% to 15.88% and 30.12% to 17.10%. A better choice can still get wet.
* The minimum chance in the larger F13–36 test averaged 4.99% at airports and 4.78% at USCRN. Half the time there were ties for lowest. The simplest alternative, choosing the period with the lowest maximum hourly chance at full precision, scored 4.61% and 4.80% wet. On the separate starts it scored 5.80% and 5.99%. The evidence favors the information in FART's hourly probabilities. It gives little reason to build a more complex ranking method.
* A three-hour choice reduced exposure compared with using the better six-hour period at both networks. At F37–60 the difference in the larger sample was only about three wet choices per 1,000 decisions. An option to inspect three-hour odds can be useful. A claim about exactly when an echo arrives would need different evidence.

The comparison assumes complete flexibility within each block. For everyday use, check how it works with choices restricted to waking hours. The score misses drizzle below the hourly threshold. It gives equal weight to light and heavy precipitation and cannot assess lightning or other hazards. The campaign includes many related locations and multiple starts on some dates. The number of decisions greatly exceeds the number of independent weather events.

[Scorer](../scripts/fart_windows/choose.py) · [Checks](../tests/test_plains_storm_dry_choice.py) · [Launch-level counts and all intervals](fart-precipitation-windows-20261228/choices.json). A separate recount verified all totals from the launch-level data. The score uses the frozen gauge lists and a repeat of the prior probabilities on Vibe. The three-hour and six-hour error scores and counts for the 164 launches matched the earlier check. The 31 additional launches used the already saved probabilities. Neither test changes the public model.
