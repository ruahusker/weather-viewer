# How sensitive is FART storm placement to the drawing noise?

**28 December 2026, 04:28 UTC · Private plan before inversion.** Previous fixed matched guidance gained FSS in both 2025 development series. Placement at equal area improved on daily examples but slipped on the 24 paired dates. The replay uses correlated random fields carried by the wind. For weather this uncertain, it matters whether the location put on the map is supported even when the small-scale drawing field changes. This test uses no external model data and leaves production unchanged.

## Paired replay

Keep issue, atmosphere, previous pressure, moisture, steering flow, maps of the learned probability, spatial support, network weights, gain functions, dates and sites identical. Multiply every input noise field by −1 for both r29a and the fixed candidate. This preserves the same spatial smoothness, variance and time evolution. The perturbation is antithetic. These two fields cannot be treated as independent ensemble members or as a calibrated probability distribution. Regenerate the control with the original sign and verify it on sampled batches using the [existing proof](../scripts/fart_unified/native_draw.py). Use the original sign for all 35+ dBZ cores. Do not draw a second overlaid storm field.

First measure at 20 dBZ how many original wet cells still qualify with the reversed sign. Measure neighborhood agreement and radar confirmation separately for returns that persist and those that disappear. Count what fraction of observed rain is missed by both and how often a changed seed alone can find it. Report the original and inverted results separately. Include the 24 paired development starts in 2025 as well as the 12 calibration starts in 2024. Interpret any difference with care because the geographical mix differs by date.

## Map comparisons

Test retaining more of the proposed change if its direction is reproduced nearby. Compute a soft 20 dBZ membership with a cubic transition from 16 to 24 dBZ. Average the reverse-sign field in a 15 km Gaussian, with normalization by weather coverage. For additions, estimate agreement from that smoothed alternate revised forecast. For decreases, estimate agreement from the absence of rain in that same field. The primary version keeps 40% of the power change when the alternative has no agreement, and all of it when support reaches 30%. A 180-degree rotation in space, after generating the reverse-sign alternate forecast, is the wrong-location control. A second test retains or suppresses changes based on whether the *change* is consistent in both signs. Respect the r29a F13–15 and 35+ dBZ protections, the [release criteria](fart-echo-lifetime-20261227.md#release-criteria) and the +3 per 1,000 false-coverage limit. The diagnostic alone cannot authorize deployment.

## Decision at 04:38 UTC

**Reject the three changes.** The sign perturbation tests extreme sensitivity. Negative noise is deliberately opposed to the original texture at every pixel. This gives no estimate of agreement between independent draws. It also cannot establish the realism of a particular forecast. [Counts, paired intervals, changes by lead and digests](fart-echo-choices-20261228.json) were produced by [attribution](../scripts/fart_unified/texture_score.py) and [paired generation](../scripts/fart_unified/antithetic.py).

| F36–60, 20 dBZ | Wet cells retained with sign reversed | Measured rain missed by both | Original FSS | Reversed FSS | Between-map FSS |
|---|---:|---:|---:|---:|---:|
| 2024 r29a | 2.42% | 90.03% | .1323 | .1211 | .1581 |
| 2024 matched fixed | 2.53% | 89.14% | .1428 | .1312 | .1674 |
| 2025 r29a | .79% | 89.09% | .1376 | .1297 | .1334 |
| 2025 matched fixed | .96% | 87.64% | .1509 | .1446 | .1487 |

The 2025 matched score difference was −.00636 [−.02754, +.01245]. Only 13.53% of the rare cells above 20 dBZ in both draws were confirmed. The corresponding figures were 20.29% when only the original qualified and 19.61% when only the reversed map did. Reversing the sign recovered 6.51% of the matched original misses. The 2025 comparisons used 4,088 measured F36–60 maps on 24 launch days. The earlier sample used 2,032 such maps on 12 days. Directly trusting agreement is not justified.

Compared with r29a in 2025, trusting the reverse field locally added .00865 FSS, its rotated control .00924 and trusting common change .00974. All three fell short of .010 and all missed equal-area placement. Keep random texture as a controlled input. Evaluate independent, wind-advected seeds before generalizing any of these numbers. In the [next tests](fart-storm-formation-20261228.md) the physics comparisons use identical seeds.
