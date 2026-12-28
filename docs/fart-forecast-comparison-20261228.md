# Where long-range reflectivity falls short

**External comparison only · December 28, 2026.** On 1,956 measured radar scenes at F36–48 from 19 independent 2026 launches, FART matched 174 of 5,771 strong radar peaks within 24 km. HRRR matched 1,231. Even perfect positioning of FART's existing peaks within each measured scene would allow at most **381** matches. Improving steering alone cannot close that gap.

The [FART-only decision](fart-independent-20261228/README.md) was already recorded. HRRR never supplied an input, label, decision or training signal. Each forecast was compared separately with the same measured NEXRAD cells. The ongoing four-hour test of [agent decisions](fart-llm-national-20261228.md) is separate.

## Where the misses occurred

The test counts distinct local maxima in measured composite radar at or above 35 dBZ. The [peak detector](../scripts/fart_analysis/cell_metrics.py) requires local support, separates peaks by at least 12 km and uses one-to-one matching. These can be several peaks in one weather system. Each scene is one projected radar cutout at one valid hour, limited to measured coverage. A model may forecast a storm in an adjacent hour or beyond that footprint.

| F36–48 in 2026 | r29a | Challenger | HRRR |
|---|---:|---:|---:|
| Observed peaks | 5,771 | 5,771 | 5,771 |
| Forecast peaks | 787 | 787 | 4,824 |
| Matched within 12 km | 89 | 89 | 591 |
| Matched within 24 km | 174 | 174 | 1,231 |
| Matched within 48 km | 261 | 261 | 1,892 |
| Maximum possible matches with the same count in each scene | 381 | 381 | 2,698 |
| Observed peaks in scenes with zero forecast peaks | 4,440 | 4,440 | 961 |
| Additional count shortfall in scenes with at least one forecast peak | 950 | 950 | 2,112 |
| Remaining unmatched within 24 km | 207 | 207 | 1,467 |

For each scene the most matches possible is the smaller of the forecast and observed counts. Summing these minima gives the upper bound. Each observed peak goes into exactly one of four buckets. For r29a, 174 were matched, 4,440 had no forecast peak anywhere in their measured scene, 950 exceeded the number available in nonempty scenes, and 207 remained unmatched despite available counts. The last number includes displacement, splitting and merging. A shortage may reflect intensity, detection limits, missing development or timing. An absent 35 dBZ maximum does not imply a completely dry map.

This three-way comparison also counted 795,386 observed cell-hours at 20 dBZ. In the same scenes, with forecast area fixed and perfect within-scene placement, the candidate could reach at most 206,767 hits. HRRR actually reached 240,654. That confirms an area and timing problem at the moderate threshold too. Forecasting extra cells indiscriminately would still incur false alarms.

## How well did the forecasts cover the right neighborhoods?

The 20 dBZ Fractions Skill Score uses 33 km squares. Higher is better. These are paired comparisons on the subset of launches and leads for which HRRR issues forecasts. Different lead bands include different weather. In particular the 2026 F36–48 score cannot be substituted for the F36–60 FART-only decision.

| Calendar | Hours | Measured scenes | r29a | Challenger | HRRR |
|---|---|---:|---:|---:|---:|
| 2026 independent | F13–18 | 946 | .3011 | .3043 | .5281 |
| | F19–35 | 1,934 | .3130 | .3172 | .5451 |
| | F36–48 | 1,956 | .2701 | .2908 | .5019 |
| 2026 reduced | F36–48 | 1,871 | .2713 | .2923 | .4986 |
| 2025 development | F13–18 | 449 | .4612 | .4648 | .6177 |
| | F19–35 | 1,104 | .2301 | .2608 | .5447 |
| | F36–48 | 902 | .1470 | .1561 | .4114 |

In 2026, HRRR's F36–48 advantage over the challenger was .21112 [.13485, .28233] at 20 dBZ and .20249 [.08713, .29885] at 35 dBZ. In 2025 the 20 dBZ gap was .25536 [.16442, .33914]. These are paired 95% intervals with 8,000 draws by launch in 2026 and by week in 2025.

| Additional F36–48 measures in 2026 | r29a | Challenger | HRRR |
|---|---:|---:|---:|
| Detection at 20 dBZ | 11.93% | 13.46% | 30.26% |
| False share of 20 dBZ forecasts | 67.84% | 69.53% | 61.78% |
| False 20 dBZ calls per 1,000 measured clear | 15.16 | 18.51 | 29.49 |
| Critical success index at 20 dBZ | .0953 | .1030 | .2032 |
| 33 km score at 35 dBZ | .0616 | .0616 | .2641 |
| Detection at 35 dBZ | 1.84% | 1.84% | 11.52% |

HRRR issued more rain forecasts and more total false calls. A larger fraction of its rain forecasts verified. The challenger added 3.35 false calls per thousand over r29a on this subset, compared with 2.21 on the entire independent F36–60 test. The method did not change between the two samples.

## Evidence and boundaries

The [independent calendar](../scripts/fart_scorecard/held_schedule.py) was fixed before scoring. Across 28 launches, 311 issue and lead combinations yielded 4,836 measured exposures out of 4,976 scheduled. The three bands lost 30, 50 and 60 measurements respectively. All available measurements were retained. In the late subset, 13,989,624 cells were matched, with an average grid-center separation of 1.13 km. There is no F49–60 HRRR comparison. The 2025 comparison used 508 issue and lead combinations and 2,455 exposures, including some repeated radar times. It is development evidence only.

The comparison reads just the indexed HRRR composite reflectivity byte range for the same start and lead. It checks the decoded time, field and grid before pairing it to radar. The [comparison workspace](../scripts/fart_scorecard/offline.py) stores scores and provenance separately from FART. The [miss accounting](../scripts/fart_scorecard/misses.py) uses the already saved counts. The three-way scores were verified against the exported two-way totals.

- **2026** [Protocol](fart-independent-20261228/comparison/2026/protocol.json) · [Hashes](fart-independent-20261228/comparison/2026/results.json) · [Scores](fart-independent-20261228/comparison/2026/summary.json) · [Miss counts](fart-independent-20261228/comparison/2026/misses.json)
- **2025** [Protocol](fart-independent-20261228/comparison/2025/protocol.json) · [Hashes](fart-independent-20261228/comparison/2025/results.json) · [Scores](fart-independent-20261228/comparison/2025/summary.json) · [Miss counts](fart-independent-20261228/comparison/2025/misses.json)
