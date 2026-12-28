# Learning when to change a forecast storm

**28 December 2026 at 04:00 UTC · M5 private work.** Preserve r29a. The recent [spatial test](fart-spatial-share-20261228.md) showed damaging additions and removals in already active storms. Test whether a network can distinguish improvements from harmful changes after seeing the two forecasts that would actually go on the map. The proposed alternative is FART's three-part network with matched storm training, two-hour environmental tendencies, and the fixed geography rule. It had met all the pooled development checks except equal-area improvement.

## Preceding forecasts

1. Reconstruct the two candidate fields on every same-year F13–60 observation case in the daily 2020–24 training archive. Fetch no weather from later launches. [Wind lookback](../scripts/fart_unified/origin.py) obtains only missing six-hour spin-up leads from the original station networks and the same forecast initialization. Include F00 for the station model but keep the stored trajectory at every already available lead. The first attempt omitted the required anchor and stopped before producing usable fields. The new archive is `unified/wind-lookback`.
2. [Weather and texture](../scripts/fart_unified/native.py) use the first-frame definition of the r29a replay. In eight calibration examples the sparse implementation with the reference driver matched the old full trajectory implementation byte for byte on weather, texture and coverage. The [map check](../scripts/fart_unified/native_draw.py) requires exact equality for both the archived control and the matched fixed alternative on several complete batches. Passed on 72 calibration maps with 5,193 changed 20 dBZ decisions. These are reproducibility checks. The real national field uses a different texture, and the sparse historical station replay remains a retrospective approximation.
3. [Cross-fitting](../scripts/fart_unified/crossfit.py) excludes the entire year of each example and a seven-day buffer from matching, normalization and learning of the three-member probability model. Use only 2020–23 as sources. Use four epochs, the median stop on 2024 from the earlier matched trial. For 2024 use all earlier years subject to the buffer. The existing shared FART weather, generator and observation-derived station models stay fixed. Their retrospective use means the exercise cannot establish live performance. Use 2024 to stop and calibrate the new correction. Exclude 2025 and 2026 from all new training weights.
4. Predict without loading the radar measurement used to verify the decision. Use the 2025 daily cases for additional development and the 24 matched 2025 replay dates for comparable map and motion checks. Those 24 dates have already shaped the hypothesis. Keep all dates, missing measurements excluded, and use the [original gates](fart-echo-lifetime-20261227.md#release-criteria). The 3 per 1,000 limit and protection of the 35+ dBZ cores remain unchanged. No reserved weather or other model forecasts are used.

## Simple reference before training

In 12 matched 2024 calibration episodes, pooled F16–60 additions were correct in 31.2% of measured cells where r29a had no 20 dBZ rain anywhere in the measured patch. They were correct in 21.6% where r29a showed at least 50 wet cells, and 32.2% in the subset with more than 600. Only 6.0% of removals in this calibration sample lost an actual hit. An all-or-nothing rule at the radar boundary would be inappropriate. Neither the future verification mask nor a site-wide switch can be used to make the prediction.

First apply a continuous penalty only where there is a concentration of existing forecast rain nearby. Compare protecting both additions and removals within the broader storm, protecting additions only, and testing the same rule at a smaller scale. Use a 60 km Gaussian for the primary test, a 30 km variant, and half the change in linear reflectivity at 8% occupancy. Use only the released FART weather mask. Compare the same r29a and matched maps as before. The purpose is to see how much a correction model must improve over a simple geographical rule.

### Result of simple storm protection

The [implementation](../scripts/fart_unified/protect.py) interpolates in reflected power, limits the field to the two candidate maps, and preserves the strong echoes. The table uses the 24 previously studied 2025 starts, F36–60. Both normalized Gaussian widths address truncated weather support. Forecast tiles still truncate distant neighbors. National implementation would require a continuous field or overlapping padding and validation against a national replay.

| Protect | Δ FSS 33 km | Δ equal area | Δ false per 1,000 clear | Δ false share, points |
|---|---:|---:|---:|---:|
| Both, 60 km | +.01314 | −.00018 | +1.169 | −.601 |
| Adds only, 60 km | +.01104 | −.00049 | +.768 | −.712 |
| Both, 30 km | +.01328 | −.00043 | +1.214 | −.574 |

**Reject all three.** Each missed equal-count placement on the 24 development starts. In the 12 calibration starts each improved equal-count placement but the FSS gains were only .0084–.0088. Keep this reference for the new learning experiment. The five excluded-year fits (15 M5 networks) produced 16,865 guidance fields. Exclusion receipt `350556b0653df23bcd3ad8fa3cec5203d92f145e372a84eb7a94a506ce798fa4`. The 357 daily 2025 launches produced 2,864 forecast cases. Maps receipt `a7c10b8553f5573c55adb3d72c03fe7ac644a22339f7572ad2599b47f7bd714f`. Use [daily comparisons](../scripts/fart_unified/daily.py) to score [sealed decisions](../scripts/fart_unified/choices.py) in weekly blocks of verifying time. Also show the sample more than 72 hours from the entire F13–60 verification interval of every earlier paired launch. This smaller subset measures sensitivity to those dates and has no release authority.

## New evidence on daily forecasts at 04:06 UTC

The 2025 daily study uses 357 launches at 2,864 eligible site-hours, with repeated scans kept in the same verification week. It gave a different answer than the 24 paired dates. The original matched fixed version outperformed the extra storm-protection rules in late FSS, CSI and equal-count placement. All forecasts were frozen before scoring. These are additional measurements from the existing development archive. The sample is not a new independent test.

| Daily sample, 20 dBZ | Forecasts | Site/valid times | r29a FSS → fixed | Δ equal area | Δ false / 1,000 | Δ false share, points |
|---|---:|---:|---:|---:|---:|---:|
| F13–35 | 1,171 | 1,134 | .26308 → .27548 | +.00093 | +.602 | −.555 |
| F36–60 | 1,693 | 1,400 | .13125 → .15438 | +.00352 | +.693 | −1.781 |
| F36–60 beyond 72h exclusion | 821 | 691 | .10034 → .12972 | +.00423 | +1.121 | −2.401 |

The full late FSS change interval was [.0098, .0385]. Equal area [.00126, .00628]. The matched network added 5,687 hits in 21,408 new forecast cells and lost 766 hits in 8,436 removals. Net +4,921 compared with 23,203 r29a hits out of 482,029 observed. Detection is still low. The smaller excluded-date subset gave a positive FSS interval, [.0103, .0553], while its equal-area interval included zero. F36–47 and F48–60 both improved. At the 5 dBZ threshold, late FSS improved .03458. These snapshots have no aligned hourly transition data. Retain the paired evaluation for trails, persistence and the previous placement miss. Scores under `unified/development/guard/daily.json`, digest `463c3284c07b1bb76168afe8e92e8ae7192a9bfa168e88f2631eb58599632600`.

### Planned learned correction

Estimate the conditional probability of a future 20 dBZ echo on a 12 km grid given the same FART weather and probabilities, with or without the two competing maps. Fit a bounded correction to the earlier probability rather than retrain the entire generator. Give additional loss weight near proposed edits and existing rain. Weight using forecast coverage only. Stop on 2024 and report performance on actual edits separately from the overall probability error. Rotate only the competing forecast maps as a negative control. Retain a correction only if it improves the issued maps, protects existing storms and carries across both calendars. Test the conservative choice of accepting a fraction of each change in linear reflected power before considering new echoes outside either field.

## Evidence and work remaining at 04:10 UTC

See [the machine-readable daily results and paired checks](fart-storm-decisions-20261228.json). Source is in [scripts/fart_unified](../scripts/fart_unified). Use the [research environment](fart-unified-20261228.md#files-and-provenance). The Vibe mirror of the daily results is `data/performance/fart-moisture-20261227/analysis-20261227/unified/development/guard/`. M5 paths start at `results/analysis-20261227`. Keep raw observations and weights off GitHub.

- Finished M5 commands in module order were `origin`, `crossfit`, `native development`, `native_draw development --weather <native receipt>`, `choices <decisions receipt>`, `daily guard <guard receipt>`. Pass `"$J"` as the first argument to each module. For paired protection run `protect` on extra and fit with the respective fixed map receipt, then verify the resulting three pinned forecasts.
- Check `$J/unified/logs/native-train.log` and `$J/unified/logs/sweeps-train.log` on M5. The former reconstructs training weather. The latter collects pre-issue radar pairs. Both are separate from production. Wait for their receipts. Run `native_draw train --weather <training weather receipt> --excluded <exclusion receipt>` and `local train --version radar --workers 4` when their respective inputs complete. Use separate daily radar training and development pins for the full sensor trial. The initial match used radar only through F12.
- The candidate timing extension has 2,835 start/site/lead combinations with an existing F15–60 target across 357 launches in 2025. It needs up to 3,430 unique scans from the preceding two hours, all **verification only**. Verify at the original valid time and one and two hours earlier. Skip unavailable measurements and make no weather-based replacements. The 8,505 possible frames are a planned calendar. No new motion score has been measured yet.
- Vibe passed 570 related tests with the existing NumPy import warning. M5 passed the ten new reconstruction, time exclusion and blending tests. The production pin rechecked all 240 files and 15 companions at 04:10 UTC. No new model science deployed.
