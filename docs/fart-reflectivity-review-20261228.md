# FART reflectivity review · 28 December 2026

**r29a remains live.** The [independent 2026 test](fart-independent-20261228/README.md) found better neighborhood placement at F36–60 and a small increase in the fraction of forecast echoes that were false. Both samples passed 16 of 17 checks. Keep the challenger private. [Download the offline radar comparison](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-independent-20261228/review/review.html). See [where FART misses strong echoes compared with HRRR](fart-forecast-comparison-20261228.md) and [whether newly matched radar echoes reached the surface](fart-independent-20261228/README.md#surface-reports-after-the-decision). The tables below cover the earlier development results.

[Current handoff](FART-HANDOFF.md#start-here) · [Full log](fart-storm-formation-20261228.md) · [Fixed evaluation rules](fart-echo-lifetime-20261227.md#release-criteria) · [Example forecasts and radar](fart-radar-placement-2025.png) · [National replay](fart-continental-10z-20261228.png)

[Why the early maps change after F03](fart-reflectivity-handoff-20261228.md) · [A private test design for an LLM-directed forecast](fart-llm-forecast-trial.md)

## Four proposed changes

| Experiment | What the comparison showed |
|---|---|
| [Pool the full 6 km columns and teach initiation](fart-storm-formation-20261228.md#native-initiation-forecasts-at-1318-utc) | Peak, 90th percentile and fraction above threshold gave 9,331 hits where r29a had no support in 2025. Point samples gave 9,250, displaced inputs gave 9,319 and weather without the new physics gave 9,502. All five variants lost placement skill at equal area in 2025. |
| [Predict regional area separately from location](fart-storm-formation-20261228.md#conditional-amount-results-at-1150-utc) | Hard regional counts created square boundaries and removed real echoes. Overlapping regions with a gentler change improved the maps. The best version makes half the proposed intensity change at long leads near recent simulated echoes. It passed all 16 original pooled development checks in each sample below. |
| [Learn when to initiate, retain or clear echoes](fart-storm-formation-20261228.md#transition-decision-at-1334-utc) | Tested one- and two-hour histories carried with FART winds, observed transitions, lead conditioning and other controls. All 21 map variants left too much echo two hours after clearing in the separated sample. |
| [Use flow over terrain and a wider network](fart-storm-formation-20261228.md#decision-on-regional-counts-and-terrain-at-0518-utc) | Repeated with aligned and displaced geography. Neither broader context nor the terrain terms showed a consistent placement advantage justifying more computation. |

## What improved relative to r29a

The regional candidate is called `survival-constant` in the files. Results use 20 dBZ reflectivity for forecast hours 36–60. Fractions Skill Score (FSS) compares wet area within 33 km squares. A larger score is better. Equal-area scoring asks whether placement still improves when the forecasts must cover the same amount of ground. Neither score measures how often individual storms are pinpointed.

| Development sample | Measured frames | FSS, r29a → candidate | FSS change and 95% interval | Equal-area change | Extra false cells per 1,000 clear | False-alarm share change, percentage points |
|---|---:|---:|---:|---:|---:|---:|
| 12 launches in 2024 | 2,032 | .1323 → .1486 | +.0164 [+.0041, +.0363] | +.00229 | +.20 | −1.761 |
| 24 launches in 2025 | 4,088 | .1376 → .1529 | +.0153 [+.0069, +.0259] | +.00122 | +2.04 | −.017 |
| 2025 daily sequences | 4,840 | .1176 → .1438 | +.0262 [+.0145, +.0408] | +.00536 | +1.27 | −1.353 |
| Separated subset of daily sequences | 2,334 | .0835 → .1162 | +.0326 [+.0138, +.0579] | +.00543 | +1.45 | −2.568 |

[Vibe reproduced the 2024 and 2025 results](fart-storm-formation-20261228.md#second-complete-cpu-replay-at-1438-utc) with all 16 checks passing. The intervals use 8,000 paired resamples by week. The last two rows overlap. The 2024 data also help select the training stopping point. None of these rows establishes independent performance or parity with HRRR.

**The narrowest margin is in the 24-launch sample.** Of 56,394 net new false alarms, 49,552 came from locations where the original weather calculation had ruled out echoes. Omitting one week at a time reversed the small false-alarm share improvement in 11 of 24 trials. The observed extra-false rate was within the owner's limit of three, with an interval spanning roughly .92 to 3.32. The two false-alarm measures have different denominators.

## Is the model actually putting storms closer?

On [4,840 daily frames](fart-storm-formation-20261228.md#daily-object-results-at-1426-utc), the candidate matched 581 radar areas within 33 km, up from 355. It also predicted 785 more areas. With wet area and object count held equal, the difference shrank to **337 versus 334**. The 95% interval for the difference was −13 to +20. At 99 km the gain persisted at +21 [+10, +33]. The stronger evidence is for finding the right general region. Exact storm placement remains an open problem.

## Why the radar target matters

- [Raw radar sensitivity](fart-storm-formation-20261228.md#quality-sensitivity-and-next-check-at-1341-utc) showed that raising the correlation screen from .78 to .90 reduced 10,923 new hits in unsupported locations to 6,783 in the 24-launch sample. The false-alarm share changed from a small improvement to a **.732 percentage point increase**.
- The [check across all qualifying volumes](fart-storm-formation-20261228.md#complete-native-screen-comparison-at-1430-utc) found a 2025 gain of +.01027 at .90 and +.00791 at .95, compared with +.01529 on the original radar. The .90 screen retained 2,085 of 2,093 paired station-hours with both precipitation and radar echoes across the two calendars.
- [Airport reports](fart-storm-formation-20261228.md#station-check-at-1348-utc) corroborated precipitation near 5 of 42 such hits in the two initial samples. On [more dates](fart-storm-formation-20261228.md#station-evidence-on-the-2025-daily-sequences-at-1415-utc), 6 of 28 had precipitation reports. A radar echo aloft can miss a gauge or evaporate before reaching the ground. These are small samples. The evidence raises concern about what the network learns from some returns.
- [One controlled training change](fart-storm-formation-20261228.md#one-training-change-registered-at-1348-utc) repeated the three full-observation networks with the new correlation cutoff of .90 at radar gates below 50 dBZ. It preserves missing correlation and strong gates. The launch inputs, code, seeds, original scoring rules and regional placement model stay fixed. No verifying radar, station report or external model becomes a predictor.

**[The controlled training change fell short](fart-storm-formation-20261228.md#stop-the-90-retraining-after-paired-maps-at-1515-utc).** Using the stricter radar filter throughout training reduced the additional false echoes in 2025 from 2.04 to 1.17 per 1,000 clear cells. The 33 km score improved by .00960 over r29a, below the required .010. In 2024 the gain was .00837. The original regional candidate remained the only eligible version.

[The larger radar check](fart-storm-formation-20261228.md#independent-comparison-earned-at-1549-utc) preserved a 33 km gain of +.01696 and an equal-area gain of +.00511 with the .90 filter. Extra false echoes stayed at 1.43 per 1,000 clear cells. The false-alarm share rose 0.13 percentage points overall and fell 0.95 points on separated dates. Both intervals include zero. This met the rule to test **one frozen version** on [30 additional launches](fart-storm-formation-20261228.md#frozen-forecasts-and-comparison-plan-at-1550-utc). The release checks still apply.

## Where the gain comes from

On the 24 launches in 2025, [within-scene agreement](fart-storm-formation-20261228.md#area-location-and-time-on-36-launches-at-1526-utc) accounted for about a third of the .01529 gain. The rest came from better agreement on the average across a radar scene. Given the same area to cover, the candidate had no clear advantage in placing rain within each scene. Both versions generally did better in the correct time order than when the same two hours were exchanged on that calendar. There was no conclusive improvement in timing over r29a.

[Across 357 dates](fart-storm-formation-20261228.md#location-and-timing-across-357-dates-at-1551-utc), there was a small measurable gain in local agreement even at the same coverage. It was less certain in the separated subset. Exchanging the two hours in a pair still made little difference to the scores.

[The clustering pattern persists](fart-storm-formation-20261228.md#clustering-on-the-signed-development-starts-at-1529-utc). Both forecasts crowd 20 dBZ returns together at 9 and 15 km, then scatter them too much at 99 km. [Repeating this on the daily data](fart-storm-formation-20261228.md#clustering-on-daily-scenes-at-1551-utc) found that the candidate increased the shortfall at 63 and 99 km.

## Delivery cost

[Skipping work on tiles that cannot affect the result](fart-storm-formation-20261228.md#exact-batching-and-the-service-budget-at-1512-utc) saved 36 seconds with exact outputs in one Vibe trial. A sequential implementation would still risk seven late publications in 24 recent successful issues. [Overlapping work on two CPUs](fart-storm-formation-20261228.md#overlapped-rendering-cost-at-1532-utc) added 162 seconds to drawing F16–60, exceeding the spare time in four of those 24 issues. Both measurements use reconstructed inputs. Live delivery requires an end-to-end test with full-precision weather.
