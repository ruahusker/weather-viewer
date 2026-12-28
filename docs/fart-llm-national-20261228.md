# Can the storm calculation cover the national map?

**A timing and spatial consistency test.** This check uses only the archived inputs from the [Northeast trial](fart-llm-northeast-20261228.md). Do not replace the already sealed forecasts with these experiments. The timings do not include a language model call, training or drawing a national map.

## Sixty independent windows

The [packer](../scripts/fart_agent/footprint.py) restored the three full radar mosaics behind the 17Z input receipt, the same airports, balloon reports and terrain. A replay on the M5 reproduced all 13 numerical fields of the original four-hour physical control. The [cost test](../scripts/fart_agent/cost.py) placed sixty 192 × 192 windows on a six by ten layout within the national grid, each with its own 144-cell halo. Documented in [the tests](../tests/test_plains_storm_agent_scale.py).

All sixty physics-only solves passed their numerical checks with six M5 workers. They covered 1,867,520 active 3 km cells through F04 in **26.52 seconds**, including process startup, input preparation inside each worker and return of diagnostic arrays. Total worker CPU time was 154.11 seconds. The largest worker process peak was 644 MiB. The control replay, initial observations, final overlap tally, packaging and network time are separate.

**The maps cannot just be joined.** In each of 245,629 overlapping cells count a disagreement once if the minimum and maximum estimates fall on opposite sides of 20 dBZ. An active cell can have two or four estimates. The wet denominator includes cells where at least one window predicted 20 dBZ or more.

| Hour | Wet in at least one window | Conflicting 20 dBZ calls | Share of wet | Accumulations at least 1 mm apart |
|---|---:|---:|---:|---:|
| F01 | 16,620 | 1,477 | 8.9% | 2,883 |
| F02 | 15,863 | 1,784 | 11.2% | 5,097 |
| F03 | 15,182 | 2,788 | 18.4% | 6,519 |
| F04 | 14,302 | 4,172 | 29.2% | 7,366 |

At F04 the windows disagreed about 840 of 969 overlap locations with a predicted 35 dBZ echo in at least one window. With initial radar support of at least half in every contributing estimate, the F04 20 dBZ disagreement was still 2,211 of 7,358 wet locations. Missing observations alone cannot explain this. The calculation estimates motion, translation, moisture and rain conversion locally. Forty-six windows had too few matched rain and radar samples for their own gauge adjustment. These are consistency counts. Radar at the valid time is necessary to measure accuracy.

On Vibe and M5, the private trial directory contains `national-cost/packet.json` and `national-cost/timing-6.json`. Timing receipt `dc68fa8d76e97121b88714f1c96028e41755b68c371e2323930874387d4ad125`. No maps from the tile test were published.
