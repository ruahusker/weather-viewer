# Where rain falls within a storm area

**Private test plan · 28 December 2026 at 03:35 UTC.** Keep r29a live. The [look-alike test](fart-lookalikes-20261228.md) improved detection in areas where the map had been empty. When both forecasts produced rain in the same radar area and were compared at equal counts, it failed to improve placement. A regional probability forecast is principally rewarded for finding the right region. Give a second network a narrower question.

## Training

Suppose it rains somewhere in the area. Where is a 20 dBZ return most likely **relative to the other locations**? Train on the location distribution of the observed echoes. Within each training square, divide the predicted spatial weights by their sum across measured pixels. Use the fraction of all wet pixels at each location as the target. Increasing all weights equally does not improve this score. Missing pixels have zero weight. Completely rainless areas provide no position information. Their outcomes continue to matter in the occurrence and map tests.

- Fit on 2020–23. Stop on 2024. Retain separate 2025 development samples. The 2026 reserve is closed. Use training targets at F13–60. Include 5 and 35 dBZ as auxiliary tasks. Retain the shared FART network for occurrence. Compare a FART-weather-only spatial learner with the same network given direct GOES and station history. Both use identical observation-derived FART weather. All forecast inputs are independent of the verification observations.
- Measure how much more weight the network gives measured wet locations compared with a uniform forecast and the previous probability network. Check whether the correctly located field beats its 180-degree rotation. Compare within-site equal-area placement. Use the same intensity and timing protections and 3 per 1,000 extra false limit. Use one point of comparison for the first map, the matched network with fixed drawing, which met all requirements except equal-area improvement. The new spatial estimate must improve real maps. A better training objective is insufficient.
- Keep frozen inputs, seed, weights and predictions separate from the maps and scores. Record unsuccessful arms here. This is a research test. The same 2025 maps have already informed earlier investigations.

## Registration before scoring

Apply a change in relative density to the weak and moderate echoes of the matched fixed map. One unit of log weight becomes 10 / ln(10) dBZ in returned power. Taper at the light and strong edges and at both temporal boundaries. Compare a 45 km Gaussian local normalization weighted by existing unsaturated reflectivity, an unnormalized version, a 180-degree rotation of the learned signal, and the version learned from FART weather without the extra observation channels. The primary version uses the correct geography with normalization and observation channels. The normalization is local and approximate. It does not enforce exact conservation of the entire map. The orientation test is an intentionally wrong control, never a candidate.

Evaluate 20 dBZ within-scene log likelihood gain over spatially uniform coverage using only measured cells. Also check an equal-count diagnostic using the strongest learned locations in each 3 km radar tile. These diagnostics alone cannot justify deployment. Keep the existing guards and compare the actually rendered fields against the unchanged control on all 2025 development starts.

## M5 results at 03:42 UTC

[Fit](../scripts/fart_unified/share_fit.py) six Metal networks on 13,257 earlier forecasts and stopped on 3,608 forecasts in 2024. Receipt `a4f006103a13e1a593cc88e21ab23730a69fffe5c909ed9c9f1387188186793e`. The [spatial model](../scripts/fart_unified/share.py) uses support-normalized averages and conditional likelihoods over 96, 192 and 384 km squares. [Independent forecasts](../scripts/fart_unified/share_forecast.py) are written and hashed before scoring. Check [locations](../scripts/fart_unified/share_score.py) and [3 km intensity adjustments](../scripts/fart_unified/transfer.py) separately.

| Mean log likelihood gain per wet location F36–60 | 2025 daily | 24 paired dates in 2025 |
|---|---:|---:|
| Station and satellite context | +.0160 | −.0002 |
| FART weather without the extra channels | +.0230 | +.0040 |
| Rotated control | −.0191 | −.0284 |
| Original shared probabilities | +.0731 | +.0327 |
| Matched probabilities | +.0668 | +.0323 |

The correct orientation carried information relative to a rotated location forecast. The original probability estimates allocated the available rain more effectively. Simply taking the strongest predicted locations at the r29a area gave late FSS .1232 for the new network against r29a's .1376.

| 3 km map adjustment | Δ FSS versus r29a | Δ equal area | Extra false per 1,000 | Result |
|---|---:|---:|---:|---|
| Matched fixed parent | +.01331 | −.00072 | +1.074 | Equal area |
| Correct geography, normalized | +.01289 | −.00076 | +1.005 | Equal area |
| Rotated, normalized | +.01402 | −.00008 | +1.135 | Equal area |
| FART weather only, normalized | +.01284 | −.00042 | +.988 | Equal area |
| Correct geography, no normalization | +.01866 | −.00040 | +2.027 | Equal area and lingering |

**Retire this location model.** The correctly oriented adjustment failed to beat the original parent on map placement or the deliberately rotated response. The unnormalized case increased one-hour lingering by 1.57 percentage points. The original 2024 matched fixed control passed all point checks, and so did the three normalized variations there. It was not enough. Vibe passed 557 tests with the existing NumPy warning. Seven new spatial tests passed on the M5.

## Are individual returns too concentrated?

[Neighbor counts](../scripts/fart_unified/structure.py) use a separate matching of wet fractions. Group all scenes into common bands of observed or predicted wet coverage. Give each band the minimum number of wet centers across methods. Require at least 90% measured coverage in each window. For a wet pixel, count what fraction of **other** measured pixels in the window are wet. Subtract the probability if the same number of wet cells were assigned randomly inside that scene. Paired weekly intervals use 8,000 draws. This diagnoses the geometry of the pixel field. It does not judge whether any particular cell is in the correct place.

| Square | Measured neighbor wet fraction | r29a | Matched fixed | Matched minus measured clustering beyond chance, 95% interval |
|---|---:|---:|---:|---|
| 9 km | .7800 | .8013 | .8067 | +.0423 [.0201, .0686] |
| 15 km | .7336 | .7417 | .7466 | +.0287 [.0069, .0545] |
| 33 km | .6396 | .6244 | .6262 | +.0025 [−.0177, .0256] |
| 63 km | .5415 | .5092 | .5081 | −.0172 [−.0361, .0045] |
| 99 km | .4625 | .4218 | .4233 | −.0219 [−.0393, −.0025] |

The same directions occurred in the 12 calibration dates, with uncertainty spanning zero at 33, 63 and 99 km. Both runs of the diagnostic gave identical measurements after replacing a locally defined function with vectorized arithmetic. The next experiment transfers some rain-equivalent intensity among existing echoes with a symmetric kernel. Test the opposite direction as well. Never change the 5 dBZ footprint or a protected core.

## Exchange within existing echoes

The [transfer](../scripts/fart_unified/exchange.py) moves a bounded rain-rate proxy between pairs of nearby cells, in proportion to their contrast in local crowding. It uses symmetric Gaussian weights and tapers at the time and intensity limits. It conserves the sum of 10^((dBZ − 20)/16) to 1 part per million among eligible cells per frame. This proxy cannot establish conservation of atmospheric water. No expansion of the 5 dBZ footprint or alteration of 35+ dBZ cores is allowed.

| Direction and Gaussian width | Δ FSS | Δ equal area | Extra false per 1,000 | Failed on 2025 |
|---|---:|---:|---:|---|
| Outward 18 km | +.01473 | −.00097 | +1.279 | Placement |
| Reverse 18 km | +.01189 | −.00045 | +.888 | Placement |
| Outward 9 km | +.01447 | −.00113 | +1.240 | Placement |

The forward cases passed the 2024 point checks. Reverse missed the +.010 primary threshold on that sample. In 2025 the primary case reduced the false share by .705 percentage points but increased one-hour lingering by .751 points. **Reject all three.** See the [scores and identities](fart-spatial-share-20261228.json). The M5 and Vibe copies of the reports live under `analysis-20261227/unified/models`, in `share/{extra,fit}/transfer-*` and `pairs-matched/{extra,fit}/exchange-*`. The 560-test Vibe suite and ten new M5 checks passed. No release, reserved radar, weight or scheduler changes.

### Trace the largest placement errors

Use all 572 late pairs with measurable matched wet area in the 2025 fixed parent. For each scene subtract the r29a pooled equal-count FSS times the change in squared fractions from the change in twice the cross product. Divide by total candidate squared fractions including observed energy. The contributions sum to the pooled FSS change. Scenes with additions only contributed −.000352, removals only −.000382, and both +.000009. One issue on March 3 at 02 UTC contributed roughly −.00090. Keep every date in evaluation, including this one.

- DVN F38 retained 573 hits from 1,002 existing 20 dBZ cells. Only 26 of 585 new cells verified. The network scored the incorrect additions higher than the existing returns.
- INX F48 on the same issue lost 304 hits among 732 removals. A low unconditional probability did not mean the original area was untrustworthy.

Avoid further fixed intensity redistributions. Reconstruct the actual pre-verification r29a generator response on the daily training forecasts. Ask whether conditioning on its map can separate good changes from damage to a correctly placed storm. The two examples above are development failures and must stay out of optimization.
