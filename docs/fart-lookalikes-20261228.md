# Learning the difference between similar storms

**Private test, 28 December 2026.** The [three-part network](fart-unified-20261228.md) improved the area covered by real echoes but drew too many extras on the 2025 development dates. Keep the production run at r29a. The owner's extra false budget of 3 per 1,000 at 20 dBZ and the false-share safeguard remain in effect. No model inputs from other providers, numerical analyses, or verification labels at inference. The independent calendar stays closed.

## Training and control

The [matcher](../scripts/fart_unified/lookalikes.py) compares 96 km squares in the FART forecast. Each must have at least 60% valid forecast area and at least 60% measured composite radar. The matching weather uses the issued FART signals across a square. The outcome uses radar only over its measured area. Rainy squares have at least 10% at or above 20 dBZ and quiet squares at most 1%. The first training pass found 10,766 rainy and 58,197 quiet squares. Repeated forecasts of the same event are not independent storms.

Each [M5 fit](../scripts/fart_unified/contrast.py) starts with the same three seeds, optimizer, training order, architecture and stopping rule as the first network. The main loss remains. Each batch has one of two additional ranking exercises with coefficient .035.

1. For each wet square, take its closest quiet look-alike in the minibatch in the same F01–06, F07–18, F19–35 or F36–60 band. Compare precipitation potential, forecast rate, initial FART 20 dBZ likelihood, dew point, dew-point depression, relative humidity, ascent, shear, instability, local time, season and lead. Use only 2020–23 for matching and weights. Encourage the measured-area mean 20 dBZ probability to be higher in the wet square.
2. Keep exactly the same wet and quiet squares and shuffle the assignments within lead band. A third comparison comes from the previous network without any extra ranking objective. Stop on 2024. This first trial retains the previous restriction to direct low-sweep inputs through F12. Longer-lead forecasts still have the issued FART fields, station history, and GOES at launch. Later test full launch radar separately.

## Evaluation plan at 03:25 UTC

- For each arm, compare 20 dBZ probability error over all measured cells, between-region area error and local discrimination. Compare ordering of rainy versus quiet look-alikes within each site and across sites using only the same issue and lead. Check whether a gain survives shuffling. Show the primary F36–60 range in both 2025 calendars. Group repeated outcomes into the same weekly block. No assumptions of independent pixels.
- Test a map control in which only the network changes. Keep the 2024 trend rule exactly as registered in the first study. Test an area allocation change separately with the old network. Compare any combination with both controls. A budget that knows the actual clear-cell count is forbidden in a forecast.
- Use the existing scorecard including equal area, timing and intensity protections. Report trial failures including earlier lead bands. Verified 2025 weather has already been studied. Any eventual release still needs prospective or independent scoring and a timed national replay. Keep private output outside the public run and model directories.

## First paired fitting pass

M5 Metal completed all six networks by 03:28 UTC in four minutes. The matched examples had a mean normalized descriptor distance close to 1.7 versus 3.4 after shuffling. All 10,766 positive training tiles received a partner in each reported epoch. The M5 ran `python -m scripts.fart_unified.contrast "$J" pairs` followed by the regular forecast step on the 2024 calibration launches and two 2025 development calendars. Training receipts for matched and shuffled are `427c860019a8e2302280c3b5e63bf819fa99c0776babda7c4dc3a8c88d154250` and `86297273d27d5d6f5214935d0236fb6fad19b3e0f95c1fa42b4d61e31b3e5365`. Every result compares the same launch, lead, sites and radar verification. [Evaluation](../scripts/fart_unified/contest.py) matches within the same hour, using the fixed feature scales and no evaluation-fitted normalizer.

### Independent drawing check on development data

For each 2025 forecast, first run the already defined trend method without modification. The second method tests whether broad areas of elevated forecast probabilities should take priority over isolated peaks. Give a pixel 70% of its local probability and 30% of its 36 km Gaussian-smoothed probability. The primary competition ranks potential new 20 dBZ cells at the same forecast hour, across all forecast tiles in that hour using the weather footprint only. The forecast allocation is three candidate cells per 1,000 weather cells before considering cancellations. It counts total potential additions instead of assuming the unknown number of future radar-clear cells. Use a smooth ramp in returned power. For sensitivity compare a fixed ramp and the same allocation without the regional average. Protect all existing strong echoes, the F13–15 handoff and the original tendency-based dissipation. A sparse replay cannot establish if full-country allocation is the same. Check the direction of the effect across the three networks and individual bands. This is development, with all prior 2025 work disclosed.

## Decision at 03:34 UTC · no release

Full results live under `$J/unified/contests/pairs` and `$J/unified/models/{preliminary,pairs-matched,pairs-shuffled}/fit`. [Summary and digests](fart-lookalikes-20261228.json). The [allocation rule](../scripts/fart_unified/allocation.py) runs with the preceding trend map's SHA-256 receipt as `--parent`. Verify using the new receipts only after all maps are written. Every method retained F13–15 and all original cores of 35 dBZ or more. There was no independent test.

The held 2025 daily weather sample showed **no reliable probability improvement**. F36–60 Brier score was .035380 unpaired, .035483 matched and .035444 shuffled. The 24 paired replay dates had .050568, .050414 and .050603 respectively. The matched arm beat shuffled on this latter sample, but the interval against unpaired crossed zero. Across the 2,327 same-hour, different-site wet/quiet pairs, correct ranking improved from 59.39% to 60.59%. In 622 same-site pairs it slipped from 59.16% to 57.56%. Both changes have wide intervals. The daily sample likewise showed a small increase across sites and a small drop within sites. Additional pairing by itself does not establish better forecasts.

All entries below are differences **from r29a** for F36–60 on identical 2025 maps. Larger FSS is better. Equal area compares only the strongest echoes up to the smaller 20 dBZ forecast count for each measured radar frame. A frame where either forecast has no echoes cannot improve this particular metric. The fixed rule uses a 20% probability center after F36, 25% early and a smooth ramp in between. Both allocation variants also limit gross additions across the weather grid, which is a different denominator from measured clear cells.

| Training | Drawing | Δ FSS | Δ equal area | Extra false per 1,000 | Failed checks |
|---|---|---:|---:|---:|---|
| Unpaired | Trend | +.02915 | +.00049 | +5.358 | False share, coverage |
| Matched | Trend | +.02462 | −.00066 | +3.130 | Equal area, coverage |
| Shuffled | Trend | +.02977 | −.00049 | +5.525 | Equal area, false share, coverage |
| Unpaired | Regional allocation | +.00940 | −.00017 | +.590 | Primary, equal area |
| Matched | Regional allocation | +.00775 | −.00051 | +.397 | Primary, equal area |
| Shuffled | Regional allocation | +.00726 | −.00064 | +.709 | Primary, equal area |
| Unpaired | Point allocation | +.00969 | −.00017 | +.669 | Primary, equal area |
| Matched | Point allocation | +.00841 | −.00052 | +.478 | Primary, equal area |
| Shuffled | Point allocation | +.00768 | −.00063 | +.816 | Primary, equal area |
| Unpaired | Fixed | +.01790 | −.00039 | +2.227 | Equal area |
| Matched | Fixed | +.01331 | −.00072 | +1.074 | Equal area |
| Shuffled | Fixed | +.01804 | −.00092 | +2.654 | Equal area, false share |

The **matched, fixed** arm increased FSS from .13764 to .15095, change interval +.00467 to +.02475. It gained 11,554 correct wet cells, including 9,104 in areas previously suppressed. False share fell by .685 percentage points. Additional false coverage by band F16–23, F24–35, F36–47 and F48–60 was +.61, +2.10, +.94 and +1.21. It is the most useful starting point for a separate location test. Equal-area FSS .24770 → .24698 had a change interval −.00232 to +.00119. A result consistent with no change does not meet the improvement criterion. Even the unpaired fixed variant exceeded the owner's coverage limit during F24–35 (+3.98).

The two local questions to address next are where rain goes *inside* each storm area and what determines the remaining useful location signal. Teach an independent, area-normalized distribution of observed power or wet occupancy within a forecast tile. Compare the correct geography with a control that moves it out of place. Do not simply draw a larger patch, or adaptively refit to the 2025 labels. Vibe passed 550 tests with the existing NumPy import warning. The M5 passed all 10 additional tests. Full daily radar completed on 2,857 of 2,898 additional development pairs, giving 4,621 launch observations on 4,662 daily forecast rows. The historical training archive is still collecting.
