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

## One continuous forecast

The [analysis](../scripts/fart_agent/continental.py) builds one field of storm motion and a separate transport wind for water vapor. Instead of letting each tile infer a different bias in the same storm, a continuous surface adjusts the conversion from radar to rain using earlier gauges. The Gaussian scale is 150 km, with fewer samples pulling the factor toward one. Where radar data are missing the code uses increasingly broad neighborhoods with a distance penalty. Each forecast carries an independent measure of its original radar coverage.

The [calculation](../scripts/fart_agent/national_water.py) runs on 2,093 × 1,365 cells including the 432 km buffer on each side. The nominal map has 1,805 columns and 1,077 rows, of which 1,867,520 cells are active. Pattern velocity is projected to limit artificial compression. Each agent correction uses a stream function, so the correction by itself turns the storm pattern without concentrating water by squeezing the grid. The vapor, upper and lower water stores, precipitation and boundary flux must balance. Condensation is limited by available vapor. Both branches share prescribed wind information, surface temperature and humidity trends. The system does not independently solve the development of pressure, wind, temperature and cloud structure over 84 hours.

Using the original 17Z observations, the M5 completed the continuous calculation through F04 in 29.84 s with 639 matched radar and gauge intervals. An extreme correction test exposed a discrepancy in the discrete divergence check. After switching to differences of the stream function, all 38 agent tests passed. The repeat at the permitted limits took **29.52 s** including setup, with a 3,202 MiB peak, no empty target cells and a maximum hourly domain water imbalance below 2 × 10⁻¹⁵ mm per computational cell. The time excludes graphics, input retrieval, packaging, decisions and verification. These checks test arithmetic and coverage. They cannot establish accuracy.

## National trial registered at 17:47 UTC

[Read the locked plan](fart-llm-national-plan-20261228.json) and the [issue checks](../scripts/fart_agent/national_issue.py). The plan and all 15 program hashes were verified on Vibe and M5 before 18Z. Plan SHA-256 `cc66865ad81e5dc774781b6875e91504478e12e26d95fde6937faba76bf0e73d`.

- Use the 16, 17 and 18 UTC measured NEXRAD mosaics, ASOS through 18Z available by 18:25, 12Z upper-air observations and geography. Exclude all model products. Do not view any verification scores from the 17Z trial before sealing the second trial. The two cases overlap in time and weather.
- Make one list of up to ten observed storm regions. Use grid coordinates starting at the upper left, x increasing right, y increasing down. For each center require at least 12 observed 20 dBZ cells within the surrounding 25 × 25 square. Give a reason, width from 65 to 260 km and four hourly adjustments to x and y motion in km/h and condensation efficiency. Corrections cannot exceed 15 km/h in total speed or go outside half to 1.5 times the original efficiency.
- Calculate the control without changes and the agent forecast with the changes. Freeze both on Vibe before 18:50 UTC. Forecast valid times are 19–22 UTC. Record actual lead time to each. Only then read r29a as a separate comparator.
- Primary result at F04 is the difference in 20 dBZ composite Fractions Skill Score in 33 km squares. The center and at least 109 of 121 cells must be sampled by radar. Direct counts use all measured cells. Apply the owner's limit of three extra false cells per 1,000 clear, with no increase in the share of false forecasts.
- Also check all hours, both radar levels, 5 and 35 dBZ, placement at the same forecast area, hourly and accumulated ASOS precipitation, temperature and dew point. Neither this trial nor the earlier Northeast case can authorize a live replacement.

The private directory on each host under the analysis folder is `unified/qc/national-18`. The two-hour input history and earliest verification observation for the regional trial share a timestamp. The national decisions must use only the [approved input packet](../scripts/fart_agent/national_packet.py). No scheduled LLM or extra inference service is involved.

### How to inspect the weather and judge the decisions

The [observation summary](../scripts/fart_agent/national_brief.py) lists existing radar clusters with their coordinates, winds, saturation, pressure change and trend. Three fixed-box counts show what crossed that area. Tracking backward from only the current wet pixels helps interpret the change, but excludes dissipated pixels and can revisit the same source cell. This history alone cannot estimate an unbiased growth rate. In the 17Z rehearsal, 33 squares included 53,959 of the 54,495 cells measuring at least 20 dBZ. The agent may select up to ten centers, including outside the list if directly supported by the observations.

The [scorer](../scripts/fart_agent/national_evaluate.py) first verifies the frozen forecast and checks the geometry. It records r29a only in the interval between the seal and first valid time. It checks the original wet counts, then reduces the more extensive forecast to the wet area of the smaller one in each pair. The procedure keeps the strongest forecast values and uses a shared order seeded by the UTC valid hour for exact ties. Report both the original and equal-area scores. A reduced false count from shrinking the entire storm is different from finding its position more accurately.

The comparison uses identical measured cells for all three methods. Unknown radar stays missing. A station can contribute to hourly errors even when it lacks the four consecutive measurements needed for a storm total. The temperature and dew point calculations are shared, so any improvement in those fields over r29a cannot be credited to agent decisions. A separate gauge comparison tests total water reaching the ground. Snow totals remain unverified without fresh independent snowfall observations.

The [map code](../scripts/fart_agent/national_maps.py) saves full 3 km indexed rasters and four-panel previews. It reads the same numerical products and local geographic reference files. An unsampled radar cell, a measured clear cell and the outside of the domain have different colors. The image pixels are never read as verification data.

## Offline comparison and replay

The [offline comparison](../scripts/fart_agent/national_gallery.py) embeds the 88 full-resolution color rasters, local boundary lines and a city list. For each forecast panel it verifies both the saved palette and every grid code against the issued numbers. The left and right menus, forecast hours, regional zoom and swipe use the same coordinates. Numerical scores use the original unrounded forecast values available from each system. The displayed raster colors have much coarser increments.

The forecast version accepts only the two private branches. The verified version requires the final observation receipt, adds r29a as a comparator for the available fields and adds measured radar at each hour. Both are [tested without a network](../tests/fart-national-gallery.browser.cjs). The geographic selector is for viewing. Reported scores always use the entire national sample. A [second-host replay](../scripts/fart_agent/national_replay.py) checks the M5 output with the branches reversed and records changed cells, threshold crossings, memory and timing. It cannot rewrite the forecasts.

## Forecast sealed at 18:25:43 UTC

[Forecast gallery and receipts](fart-national-2026122818/README.md) · [Download the offline comparison](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-national-2026122818/forecast.html) · [Ten decisions](fart-national-2026122818/bands.json) · [Radar and environmental summary](fart-national-2026122818/brief.json)

The latest volume ended at 18:09:58 UTC. For the 18Z input, 104 NEXRAD sites provided 786,046 measured national composite cells. Of those, 55,305 reached 20 dBZ. There were 637 current ASOS temperatures, 611 gauge reports and 68 upper-air reports with 500 hPa temperatures. The input packet was saved at 18:22:35. The agent made 40 decisions covering ten regions at 18:23:53, using one observation history. The decisions favored sustained growth in southern New England, slower inland motion along northern California and decay in western Washington. The remaining domain advances under the same general equations. The adjustments taper with distance.

The M5 started at 18:23:56. Both branches finished and passed their internal checks by 18:25:03, in 67.06 seconds including setup, solving and saving. Peak process memory was 3,205 MiB. Vibe received 377,522,387 bytes and verified the two forecasts at 18:25:43. The four valid times were **34, 94, 154 and 214 minutes** in the future at that point. The first r29a reference capture was completed separately at 18:26:07. The maps were checked by 18:26:08. Both forecasts and decisions are frozen for this test. No separate paid inference call was made.

| Unverified property over all 1,867,520 cells | Physics alone | With agent decisions |
|---|---:|---:|
| Solve time | 26.61 s | 26.66 s |
| Mean accumulated precipitation through F04 | .257 mm | .265 mm |
| F01 at least 20 dBZ | 93,121 | 94,377 |
| F04 at least 20 dBZ | 79,482 | 78,822 |
| F01 at least 35 dBZ | 21,586 | 22,905 |
| F04 at least 35 dBZ | 4,794 | 4,323 |
| F04 with less than half initial radar support | 1,082,176 | 1,081,954 |

**Important weaknesses.** Strong echoes diminish rapidly, and [the composite maps](fart-national-2026122818/agent-reflectivity.png) show artificial arcs near the limits of initial radar coverage on both coasts. A cell can have a valid numerical value without good upstream data. Use the [coverage panels](fart-national-2026122818/agent-coverage.png) to interpret those estimates. Do not promote either branch from a visually convincing region or exclude cells with weak initial support from the main score.

The [Vibe seal](fart-national-2026122818/sealed.json) is `5f58e0bb5360690f42af91520ac9b44f4a89e3559941986658c0cb15ab55f7f8`. The offline file contains all 88 native weather rasters. Chromium tests passed without network access at eight widths from 320 to 1,210 px. No website changes.

## Checking the coastal arcs

On the 18Z input, the multiscale average can bring a strong offshore echo across intervening radar cells measuring clear air. On row 344, column 76, the estimate of the radar rain marker was 0.377 mm/h in an unsampled area. Columns 96–101 include measured zeros between this position and the band farther east. This is an initialization problem. Altering the map palette cannot repair it.

The M1 independently [replayed the original M5 forecasts](fart-national-2026122818/repeat-m1.json). Reading branches in reverse order, it reproduced all 13 fields for both arms over four hours with zero changed samples. M1 setup was 3.48 seconds and each solve took about 46.8 seconds. Peak process memory was 3,390 MiB. Its SSH session ended early with exit 143, but the computation survived and the completed receipt matched when downloaded.

**Supplementary test only.** The [additional plan](fart-national-2026122818/edge/plan.json) was locked at 18:32:08 UTC, after seeing the artifact and the earlier Northeast F01 result, and before the 19Z verifying weather. No external forecast inputs. The two original forecasts and their primary comparison stay fixed. This is a diagnostic of a specific calculation and cannot be used to pick a winning forecast after the fact.

The [additional estimator](../scripts/fart_agent/edge_field.py) holds every radar measurement fixed. Each missing value must equal the sum of its four immediate neighbors divided by `4 + 1/35²`. The weak decay preserves the previous nominal 105 km length in a uniform one-dimensional field. It is a smoothness assumption. It provides no new offshore observations. A continuous measured barrier of zeros blocks diffusion. Each estimated patch above a threshold should connect by four-neighbor steps to a measured source at that level. A [direct linear solve on a small irregular field](../tests/test_plains_storm_agent_edge.py) checked the iterative algorithm independently.

| Initial estimates on the full working grid | Original | Local extension |
|---|---:|---:|
| 5 dBZ or above | 68,198 | 71,349 |
| 20 dBZ or above | 19,757 | 6,311 |
| 35 dBZ or above | 641 | 8 |
| Disconnected 20 dBZ cells | 2,203 | 0 |
| Disconnected 35 dBZ cells | 616 | 0 |

These values count estimates at missing input points only. They are neither hits nor false alarms. Over the same grid the observed counts at 20 and 35 dBZ stayed exactly 55,305 and 19,865. Both branches use the previous winds, gauges, measured water state, decision list and solver. Verify the delivered forecasts with the original radar mask, including the possibility that some real echoes will be lost.

### Independent check of the extra forecasts at 18:36 UTC

The M1 finished [both forecasts](fart-national-2026122818/edge/issued.json) at 18:34:08 UTC, 117.29 seconds including saving, with a peak of 3,321 MiB. Vibe verified the forecasts at [18:36:11 UTC](fart-national-2026122818/edge/sealed.json). The same six supporting fields matched exactly for each branch, including temperature, dew point, wet bulb, snow ratio, particle density and initial radar coverage. The [side-by-side maps](fart-national-2026122818/edge/comparison.png) show the hollow offshore West Coast arc is reduced. The smooth, round halo east of New England persists. Local extrapolation alone cannot tell us what is happening offshore.

| Agent composite ≥20 dBZ | Original cells | New cells | Added | Removed | Removed with less than half initial radar support |
|---|---:|---:|---:|---:|---:|
| F01 | 94,377 | 86,292 | 415 | 8,500 | 8,357 |
| F02 | 90,631 | 82,461 | 199 | 8,369 | 8,164 |
| F03 | 85,058 | 77,544 | 307 | 7,821 | 7,662 |
| F04 | 78,822 | 72,460 | 315 | 6,677 | 6,582 |

These [changes to forecasts](fart-national-2026122818/edge/preview.json) include areas where actual weather may remain unmeasured. The [scorer](../scripts/fart_agent/edge_evaluate.py) separates changes in measured rain, measured clear air and unknowns, and makes a second comparison at equal wet area. It checks physics against physics and agent against agent and keeps the original operational forecast, radar and gauge files identical in both tests.

### How much came from storm placement?

The agent made two types of decisions. It changed the direction and speed of the echoes, and it changed how quickly vapor could condense. The main comparison answers whether the decisions helped taken together. Additional [diagnostic replays](../scripts/fart_agent/action_replay.py) can show whether one type helped and the other hurt. The original 40 hourly decisions, starting observations, physics and verification masks stay fixed. No score can change the selected forecasts.

The [attribution plan](fart-national-2026122818/attribution/plan.json) was locked at 18:40:30 UTC, after inspecting the maps and the earlier Northeast F01 score. It requires two diagnostic calculations before 18:50 UTC. Switch the multipliers to one for the first and the velocity corrections to zero for the second. For each score measure the effect of motion twice, once with the condensation changes enabled and once with them disabled. Average the two differences. Do the same for condensation. This divides any interaction equally and reconstructs the overall change in score exactly. Keep both individual differences visible because the two mechanisms can interact. These are case-specific explanations, with no selection or promotion.

The M1 [finished both replays](fart-national-2026122818/attribution/replayed.json) at 18:42:17 UTC. [Vibe confirmed them](fart-national-2026122818/attribution/checked.json) at 18:42:24. At F04 the original physical calculation produced 4,794 grid cells at 35 dBZ or higher across the active domain. Only enabling motion gave 4,837 and only enabling the condensation change gave 4,331. Both together gave 4,323. This identifies which part of the agent's instructions cut forecast area. Accuracy requires comparing to radar using the [paired attribution code](../scripts/fart_agent/attribute.py).

### Did individual storms arrive at the right time and place?

The [additional descriptive check](fart-national-2026122818/storm-check/plan.json) was locked at 18:44:56 UTC, after the issue and before the first verification hour. Only the original national trial and its operational reference are included. See [code](../scripts/fart_agent/storm_check.py) and [tests](../tests/test_plains_storm_agent_placement.py).

- At 20 and 35 dBZ find groups of at least nine radar-sampled cells connected by faces or corners. Match their centers one-to-one within 33 km on the 3 km projected grid. Maximize matches, then minimize distance. Keep missed groups in the denominator. Repeat excluding groups that touch gaps and repeat taking only the same number of largest forecast groups from all three forecasts. A group can include several physical cells.
- At places with all five radar measurements from 18 through 22 UTC, compare the first arrival above each threshold if below it initially. When wet at 18 UTC compare first clearing. Include the number that never change, false changes, reversals and exact-hour successes. Compare timing errors only for changes detected by all three forecasts on the same cells. Positive bias means late. These are threshold crossings at fixed locations. They cannot establish the path of an individual thunderstorm.
- Neither check changes the primary question. Conditional distance and timing errors by themselves reward forecasting fewer, easier storms. Use hit and miss counts alongside them.
