# Why FART reflectivity changes at hour four

**28 December 2026, private diagnosis.** F04 changes both the way FART forecasts echo intensity and the way it draws structure. In 12 matched radar hours, much of the visible loss was at locations that still had a weaker forecast echo. Placement also degraded when the forecasts covered equal areas. A simple extension of the early-hour setting added too many false echoes in a separate sensitivity test. Production remains unchanged.

## What changes in the model

1. The [tracking network](../pipeline/plains/storm_features.py) gets the lead hour, a gradually decaying value and a separate yes/no input that turns off after F03. Its probability thresholds and [trajectory weights](../pipeline/plains/storm_track.py) also vary with lead.
2. F01–03 use the tracked and background forecast directly. At F04 the [generator](../pipeline/plains/refl_gen.py) first uses a 3 × 3 median filter on that forecast. It then blends in a generated realization at one third weight at F04, two thirds at F05 and full weight at F06. If the filtered input is 27 dBZ and the generated value is clear, that combination gives 18 dBZ at F04 and 9 at F05 for the same inputs. The tracked forecast still informs generation through F12. F13 starts a different regime.
3. The [publisher](../pipeline/plains/publish.py) keeps the low-level echo at or below the composite maximum. A change in composite can also affect the 1 km maps. These differences exist in the archived numeric fields before the viewer applies its color palette.

## Area on six national runs

[The snapshot tool](../scripts/fart_unified/handoff_fields.py) preserved the numeric fields from 10Z–15Z on December 28. Every file was rendered before its valid time and round-tripped through the native grid format. Measure the full extended forecast domain here, including places without radar. Individual forecast hours have different valid times, so these are area changes only.

| Product and minimum intensity | F04 versus F03 | F05 versus F03 | F06 versus F03 |
|---|---:|---:|---:|
| Composite, 20 dBZ | −15.86% | −26.79% | −30.46% |
| Composite, 35 dBZ | −29.82% | −44.21% | −45.38% |
| 1 km, 20 dBZ | −12.75% | −30.68% | −44.28% |
| 1 km, 35 dBZ | −33.17% | −61.87% | −75.02% |

## Did the storms disappear or move?

[Pair the same valid times](../scripts/fart_unified/handoff_placement.py) for F03 and F04 across the measured national interior. Use nine hourly radar mosaics on December 27 at 04–12 UTC and three on December 28 at 14–16 UTC. All use the same early-hour echo logic. Count a cell as a hit when both the forecast and radar exceed or equal the threshold. Score each hour again using the **smaller** of the two forecast areas at that threshold. Select the highest intensities within observed coverage and break ties with the same fixed order for both maps. The area rule never uses the measured echo count.

| Composite score, F03 → F04 | December 27 | December 28 | Combined |
|---|---:|---:|---:|
| Detection at 20 dBZ | 47.8% → 35.2% | 89.6% → 81.0% | 59.8% → 48.3% |
| Detection at 35 dBZ | 16.5% → 3.3% | 65.0% → 48.8% | 37.7% → 23.3% |
| Equal-area detection at 20 dBZ | 39.7% → 35.2% | 84.3% → 81.0% | 52.4% → 48.3% |
| Equal-area detection at 35 dBZ | 6.3% → 3.3% | 49.5% → 48.8% | 25.2% → 23.3% |
| Equal-area 33 km FSS at 20 dBZ | .610 → .541 | .824 → .796 | .690 → .635 |
| Equal-area 33 km FSS at 35 dBZ | .245 → .133 | .564 → .521 | .466 → .402 |

At 35 dBZ, F04 lost 12,220 F03 hits and gained 2,258 different hits. Of the 12,220 losses, **11,275 still had 20 to under 35 dBZ, 839 had 5 to under 20 and only 106 fell below 5** at the same locations. This result is conditional on F03 having correctly predicted strong echo there. It says nothing about storms missed by both forecasts.

With matched coverage, F03 found more 20 dBZ hits at all 12 times. At 35 dBZ the two forecasts were close on December 28 at equal area. F03 overpredicted strong echo coverage by a factor of 2.11 on those three hours, compared with 1.45 for F04. The strong-echo false share fell from 69.2% to 66.3%. A more detailed-looking map can still be too wet.

F03 had one extra hour of observations. The 12 radar times are correlated and come from two periods. This is a diagnosis of a repeatable visual symptom. It cannot separate the effect of lead time from the effect of the forecast method or establish a long-run improvement.

## Where the intensity goes

[Compare intermediate fields](../scripts/fart_unified/handoff_diagnosis.py) for eight matched F03/F04 archives, December 27 at 07–14 UTC. Each final F04 field matched the delivered values exactly. Separate the tracked forecast entering the generator from the filtered field and the final output.

| Composite cells | F03 delivered | F04 tracked | F04 after median | F04 final |
|---|---:|---:|---:|---:|
| At least 20 dBZ | 632,306 | 617,065 | 608,247 | 499,698 |
| At least 35 dBZ | 50,299 | 25,248 | 19,799 | 15,901 |

The final combination accounted for 82% of the net 20 dBZ area loss. At 35 dBZ, 73% of the loss was already present before the filter. These are net count changes. The stage with the largest change depends on the weather.

With five measured radar times on December 27 at 18–22 UTC, F06 tracked versus final 20 dBZ detection fell from 53.4% to 36.7% and FSS fell from .593 to .538. At 35 dBZ, detection improved from 10.9% to 13.5% and FSS increased from .264 to .320. Some of the source maps are from private stage captures. The comparison isolates the calculation and does not assert that every intermediate issue reached the public site.

## Could we keep the early setting longer?

[The M1 replay](../scripts/fart_unified/handoff_flag.py) used the verified production radar network, its two sets of weights and calibration, with 715 archived site cases on 149 development dates in 2025 at F02–06. For each case hold the weather, motion, lead and smooth decay fixed. Test changing the binary indicator alone, changing the probability cutoffs alone, changing the trajectory weights alone and changing all three. The radar branch precedes the satellite blend and the generator. Contradicting the actual lead with an indicator is an artificial sensitivity check.

For the 149 F04 site cases on 30 dates there were 1,065,682 measured cells, including 50,301 measured 20 dBZ echoes. The control found 23,348 and issued 71,806. Changes relative to that control follow.

| Use F03 settings at F04 | Change in 20 dBZ area | Net hits | Net false returns | Extra false per 1,000 clear |
|---|---:|---:|---:|---:|
| Indicator only | +10.90% | +1,037 | +6,787 | +6.68 |
| Cutoffs only | +16.99% | +2,413 | +9,787 | +9.64 |
| Trajectory weights only | −0.86% | −124 | −493 | −0.49 |
| All three | +26.00% | +3,219 | +15,448 | +15.21 |

At 35 dBZ, changing only the indicator actually **lost 84 hits** while adding 578 false echoes. Do not move the switch by hand. A better experiment would train intensity and placement separately across the transition and test on new time sequences. Measure false echoes, arrival, decay, forecast area and core placement in addition to continuity.

## Reproduction

On Vibe use the FART environment, national extended geometry, and `J=data/performance/fart-moisture-20261227/analysis-20261227`. Private evidence lives in `$J/unified/qc`. The archived `issued` snapshots remain available after normal site retention. Use the saved files for historical reproduction.

- `handoff-20261228/issued/six.json` binds the six original launches, field digests and map timestamps. [The reader](../scripts/fart_unified/handoff_diagnosis.py) checks its digest. `area.json` holds lead counts, `stages.json` holds the previous day's intermediate fields and `matched-14.json` through `matched-16.json` hold verification summaries.
- Run `python -m scripts.fart_unified.handoff_placement "$J"` against those archives. `handoff-20261228/placement-16.json` SHA-256 `83d4d676d8f9887f57adf060c6e5cfdecdb7d010d500390cfabaa63049f8c315`. Rows include every observed/F03/F04 intensity-bin combination and the two forecast areas at each threshold.
- On the M1 research copy use `python -m scripts.fart_unified.handoff_flag results/analysis-20261227`. The Vibe copy of `handoff-flag/flag.json` has SHA-256 `abab6ef2e29d217f0e60dab711a5ec021eac373db81989c62996a13f0eb05838`. The initial attempt stopped on sorting NumPy rows. The completed run uses the existing calendar order.
- [Tests](../tests/test_plains_storm_handoff.py) check archived map integrity, masks, smoothing, the isolated switch, matched area, counts and protected forecast hours. This work is separate from the [F13–60 experiment](fart-reflectivity-review-20261228.md) and has no access to its reserved outcomes.

## Same-hour follow-up specified before 20Z

Keep the [next paired hours](../scripts/fart_unified/handoff_followup.py) separate from the observations used to make the new trial forecasts. After the national forecast is sealed, archive the F03 and F04 fields valid at 20, 21 and 22 UTC. Use the same cell counts, smaller-area comparison and common radar mask as in the earlier diagnosis. This extends the calendar to 18 hourly comparisons across two weather periods. These adjacent hours are correlated.

To isolate the role of the final drawing calculation, also compare three versions from the **same initialization and lead time**. Use incoming tracked echoes, median-filtered echoes, and the delivered field. Check F04–06 from 16Z and F04 from 18Z. Each final field has to match its published values exactly. Pair each set on the measured interior and report both raw and matched coverage. This avoids interpreting a benefit from an extra hour of radar as a benefit from a particular calculation. It remains a small diagnosis of one weather pattern.
