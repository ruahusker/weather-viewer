# Where FART misses storms

**28 December 2026 · Diagnostic only.** Keep r29a. The biggest problem in these late forecasts is deciding when and where to generate a storm at all. Moving every forecast by the same time or distance fails on dates withheld from the adjustment. Speed affects storms we already have, but our simple speed change lost too many continuing echoes.

[Plan before scoring](fart-placement-protocol-20261228.md) · [Full numbers and source fingerprints](fart-storm-placement-20261228.json) · [Stopped physics pilot](fart-storm-network-20261228.md) · [Next experiment](fart-unified-20261228.md)

## Matched observations

We used 24 launch dates across 2025, 106 US radars, 7,888 usable Level II volume comparisons across F13–60 and an observation-driven replay of the public r29a generator. No outside forecast, analysis, held 2026 outcome or tuning to HRRR. This is a retrospective development comparison. We cannot reproduce every transient online adjustment or observation delivery delay. Different lead bands sample different weather. A radar return aloft does not guarantee surface rain.

Each 384 km square uses the same 3 km grid for the forecast and radar. FSS is fractions skill score at 20 dBZ in 33 km squares. One is a perfect match. The detection, blocked and empty columns use all measured pixels of at least 20 dBZ as the denominator. Blocked means the r29a generation mask forbids an echo at that location. Empty means there is no 20 dBZ forecast echo anywhere in the square at that time. The columns can overlap. Missing radar has zero scoring weight. The distance search includes forecast echoes beyond the measured part of the square.

| Lead | Scans | FSS | Exact detection | Blocked | Empty forecast square |
|---|---:|---:|---:|---:|---:|
| 13–23 | 1,850 | 0.2399 | 10.0% | 57.9% | 43.4% |
| 24–35 | 1,950 | 0.1926 | 8.0% | 61.8% | 47.6% |
| 36–47 | 2,066 | 0.1511 | 6.2% | 62.3% | 53.5% |
| 48–60 | 2,022 | 0.1247 | 4.9% | 66.7% | 54.4% |

The primary F36–60 sample had 4,088 scans with 29,237,952 measured cells, 1,653,137 above threshold. Of these, 91,887 were exact hits (5.56%), another 296,244 had an echo within 33 km and 892,099 (53.96%) had **none anywhere in the square**. Resampling the 24 launches as blocks 8,000 times gave a 95% interval of 43.11–66.25% for empty squares, weighted by observed echo area. A few big events can move the result substantially. Repeated views of a system are counted in the observed area. This is not a count of unique storms.

## Which stage loses the storms?

- The hard support mask blocked 64.61% of observed 20 dBZ area. The edge attenuation prevented another 2.98% from reaching 20 dBZ, even at maximum generator intensity. About 41.7% lay in squares skipped entirely by the active network. A skipped forecast gives no evidence of what the network might have produced if called.
- Comparing active outputs before attenuation and cleanup gained only about 1.38 points of detection for **5.00 additional false echoes per 1,000 clear cells**. The owner allows three. The final filter for isolated cells removed eight false cells and zero hits. Disabling cleanup would achieve very little.
- In the 1,028 scenes with a contiguous radar feature of at least 121 pixels, 51.55% had an empty forecast square. Larger echoes also drove most of the improvement in the earlier 12-date pilot. Defining the favorable cases using future radar would leak the answer.
- A second check used 20,152 qualifying station-hours at late leads. Among 592 cases at 222 stations with at least .01 inch in the hour and 20 dBZ overhead, 306 were hard-blocked and 326 were below the attainable threshold. FART hit 51 exactly and 207 within 33 km. There was no forecast echo anywhere in the square in 229 cases. The closest eligible radar was used to remove duplicate station-hours. Accumulations and instantaneous scans cover different intervals.
- Simply ranking the original probability of precipitation, rate, prior, direct echo forecast, unattenuated generator and available 6 km rain at equal coverage did not provide a consistent cure. The matched-random comparison conditions on measured area and the issued wet-cell count. It tests placement within the same scene, not absolute forecast skill.

## Can a clock or position correction fix it?

Of 3,103 late scans with a full ±6 hour forecast window, the pooled time score was best at the issued hour (.15176). It fell to .12944 six hours before and .12004 six hours after. Even choosing **any** of those hours after seeing radar, 60.83% of observed area had no forecast echo within 33 km, and 37.29% had none anywhere on the map. Those are optimistic diagnostic bounds. Replayed triplets are independently seeded, so do not follow an apparent cell through a join as a continuous track.

For position we required common complete neighborhoods for each of 49 signed displacements through 60 km. This stricter sample produced .14019 unshifted and .14031 at the best pooled offset, 15 km west. The offset learned on the first 12 dates (45 km west, 30 km north) reduced the other dates' score from .16054 to .14699. Reversing the groups gained only .00003. Choosing the shift while excluding each date in turn dropped the overall score to .13849. Signs describe where the forecast is relative to radar.

Of 1,460 observed and 687 forecast contiguous features at least 121 pixels in size, 179 could be paired uniquely within 90 km. Their mean separation was 52.88 km. Mean signed errors were 2.87 km west and .45 km south. Both signed intervals included zero. Only five of these pairs avoided a coverage edge. Many objects were clipped. The result is weak evidence for a common shift.

## Can changing texture motion help?

For 92 one-hour movement pairs large enough to track in both radar and the forecast, 61 forecasts moved more slowly. Their median speed was 40.1 km/h versus 48.3 on radar. The mean paired difference was −10.36 km/h (95% interval −15.58 to −5.56). We required an identifiable overlap peak, excluded search-edge motion and required coincident placement skill at both ends. This subset cannot explain the empty cases.

Relaxing the per-axis texture speed limit from 36 to 90 km/h raised FSS by .00451 on the two affected frames in each triplet. Four fresh seeded draws gave a pooled improvement of .00396 (95% interval .00028 to .00744). Lingering after observed dissipation at one hour improved from 36.46% to 33.09%, but retention of continuing echoes dropped from 41.93% to 39.49%. The loss exceeded the allowed one point. Rotating winds alone reduced skill. A four-draw vote at the original coverage lowered FSS from .13764 to .13613. Only about 24.2% of originally forecast 20 dBZ cells were repeated in an average new draw. **Do not deploy any of these changes.**

## Reproduction

Use the [research roots and environment](fart-storm-network-20261228.md#evidence-and-locations). On the M5 the 2025 input files and frozen pilot must be present. Run from the project root. Modules check their own inputs, clocks and receipts. Do not reuse a directory if changing a pinned method.

```bash
R="$J/storm/fit/displacement"
python -m scripts.fart_storm.probe "$J"
python -m scripts.fart_storm.placement_run "$J"
python -m scripts.fart_storm.clock_replay "$J"
python -m scripts.fart_storm.phase "$J" --clock 4ce093b1f428e53301a4943e62c94949c7d3651b63a6ea34298ac46167878d05
python -m scripts.fart_storm.motion_check "$J"
python -m scripts.fart_storm.gauge_check "$J"
python -m scripts.fart_storm.upstream "$J"
python -m scripts.fart_storm.steering "$J"
python -m scripts.fart_storm.steering_score "$J" --steering 90ff00358fd55440a35ed229a627f11a03d116aba168449ac4e3e8807758727f
python -m scripts.fart_storm.textures "$J"
python -m scripts.fart_storm.texture_score "$J" --textures 7fec6d30d3a9d7bbed8cab61fa87c685d2c8365e1e3cb3ed609528b7f64918de
python -m scripts.fart_storm.placement_report "$J" --output docs/fart-storm-placement-20261228.json
python -m scripts.fart_storm.placement_view "$J" --output "$R/review.html"
```

Vibe holds the small scored files and the six illustrative launch records. The last two commands are reproducible on Vibe using `data/plains/env/bin/python`, the complete viewer checkout and `J=data/performance/fart-moisture-20261227/analysis-20261227`. The offline [viewer builder](../scripts/fart_storm/placement_view.py) checks every example against our original time and position scores. Each example is the upper median by observed area within its error category (forecast area for false alarms). The displayed maps have half-dBZ precision for visualization, with the 20 dBZ decision preserved. All 372 case/offset choices were exercised in a browser. The 1,140 and 390 pixel layouts had no horizontal overflow.

| Artifact | SHA-256 |
|---|---|
| Recomputed report | `36247b5e0c61b69b70d7199b60e8ff5f08c27011b65842d685dd8ee67e37fe35` |
| Offline `$R/review.html` on Vibe | `51403c3ff6f0c5e0a1e7da1c195c2061618495549cae4a15d56ae169bb3aeef4` |

Focused tests passed on both Vibe and M5. On Vibe, 516 research regressions passed with the existing NumPy binary-size import warning. Re-running the report on Vibe reproduced its exact digest. No public changes, training weights or scheduled jobs came from the diagnostic.
