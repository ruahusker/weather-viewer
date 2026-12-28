# One agent-directed precipitation forecast

**Private feasibility check for December 28, 2026.** This is a prospective four-hour demonstration of [the hourly idea](fart-llm-forecast-trial.md) using decisions made in the active coding session. No separate Astra call, schedule, access to other forecasts during prediction, or public output. A single event can show whether the mechanism works. It cannot establish year-round skill or replace the full national forecast.

## Forecast made before verification

[Open all 22 four-hour strips](fart-northeast-2026122817/README.md) or inspect [the four storm decisions](fart-northeast-2026122817/bands-2026122817.json).

![Composite reflectivity for four hours with the agent’s decisions](fart-northeast-2026122817/graphics/agent-reflectivity.png)

The newest measured radar volume ended at 17:09:51 UTC. The packet included 105 reporting radars nationally, 639 current airport temperature observations and 68 measured 500 hPa temperatures. It was saved at 17:23:06. The agent identified four bands and recorded 16 hourly adjustments at 17:24:26. The decisions favored continued development in southern New England, slowed the westward push in Pennsylvania and allowed the Delaware Valley band to weaken behind the low.

The [M5 result](fart-northeast-2026122817/issued.json) arrived and was [sealed on Vibe](fart-northeast-2026122817/sealed-2026122817.json) at 17:24:45 UTC. Real leads to the four nominal verification hours were **35, 95, 155 and 215 minutes**. The [r29a comparison fields](fart-northeast-2026122817/reference.json) were first accessed separately after the seal. Neither comparison scores nor the visual appearance of these forecasts have been used to change the decisions.

| Four-hour result before scoring | Physics alone | Agent decisions + physics |
|---|---:|---:|
| Mean forecast liquid equivalent over the square | 8.17 mm | 8.57 mm |
| F04 cells at or above 20 dBZ, out of 36,864 | 30,059 | 30,244 |
| F04 cells at or above 35 dBZ | 5,072 | 4,518 |
| F04 cells with less than half measured initial radar support | 31.2% | 27.9% |

**Important weakness.** [The initial coverage map](fart-northeast-2026122817/graphics/agent-coverage.png) shows unmeasured Atlantic source areas reaching land by F04. Long, curved streaks on the simulated map follow those gaps. Conserving water and filling the grid do not establish that the water was in the right place. See also [accumulated QPF](fart-northeast-2026122817/graphics/agent-total_mm.png), [10 to 1](fart-northeast-2026122817/graphics/agent-snow10_mm.png) and [Kuchera](fart-northeast-2026122817/graphics/agent-kuchera_mm.png).

### Runtime and replay

The M5 took 4.16 seconds to prepare, solve, validate and save both four-hour branches, after the data and decisions were available. Vibe drew and checked all 88 panels in 1.35 seconds. The approximately 99 seconds from packet to seal include transfer, inspection and the agent’s decisions in the interactive session. None of these numbers includes the wait for the raw observations, earlier code development or a separate Astra request.

A [read-only replay](../scripts/fart_agent/replay.py) ran each branch three more times per Mac. All 13 fields per branch matched the issued arrays at every grid cell in every repeat. The median time for the agent-directed solve and numerical checks was **1.79 s on M5 and 2.96 s on M1**. Single-threaded numerical libraries, 480 × 480 working array, no GPU. These are paired regional timings. The M5 had a 338.5 MiB process peak and the M1 410.5 MiB. On Vibe the offline file `northeast-2026122817.zip` in the private trial directory includes the maps, both sets of grids, receipts and coordinates. SHA-256 `68bcd66e848025c7459ace552380d5152c718ec7a2fa73dcb9f734b8fb0d2939`.

A [national timing check](fart-llm-national-20261228.md) found a large disagreement at the edges of independent forecast windows. No additional output from that check enters this test.

## Locked comparison

- Case selected only from the 16Z observed composite. Examine 192 × 192 windows on a 32-cell stride with a 144-cell halo, require at least 82% sampled, choose the most observed cells at 35 dBZ followed by 20 dBZ. This picks row 368, column 1552 near New York, on the 3 km extended Albers grid. The 576 km square had 13,586 cells at 35 dBZ and a large ongoing storm. It favors ongoing-echo tests over initiation.
- Nominal 17Z initialization, forecasts valid 18–21 UTC. The [registration](fart-llm-northeast-plan-20261228.json) locked code and rules at 16:55 UTC. SHA-256 `681766b54719d00ba0cb9027e53cd792fd9c8a56558d45727475dad9f1bec97c`. Keep both forecast sets on Vibe before 17:50 UTC. Record actual availability. The first forecast is a shortened real-time lead.
- **Physics** is the numerical control. **Agent** is the same solver with one list of explicit decisions for all four hours based on the observations. The coding agent also wrote the shared solver. The paired ablation measures the incremental value of the weather-specific decisions. It does not measure the accuracy of the base LLM in isolation.
- Use only ASOS, balloon observations, observed NEXRAD radar volumes and geography. Preserve any missing observations. The local radar mosaic permits volumes ending by ten minutes past the hour. Station reports end at the nominal hour and the eligible upper-air release is 12Z. Exclude other forecasts, r29a and existing LLM products from all forecast inputs. Access r29a only after the agent forecast and control are both sealed. Scores are descriptive and cannot promote a change.

### Primary question

At F04, does the agent improve 20 dBZ 33 km neighborhood skill over the same solver without its decisions? Also compare both to r29a. Compute the Fractions Skill Score using 11 × 11 squares centered on measured cells with at least 109 measured neighbors including the center. All measured points count for direct detection and false alarms. Report the share of forecast echoes that were false and the increment of false echoes per 1,000 measured clear cells. Keep the limit of three and require no increase in the false share.

Show each hour and the F01–04 total. Include 5 and 35 dBZ and the 1 km radar slice. Compare hourly precipitation with ASOS gauges, four-hour totals where all four reports exist and surface temperature and dew point against measured stations. A snow ratio can be checked for numerical consistency even when measured snow depth or new snowfall is unavailable. No credit for reproducing the look of another model.

### What explains any difference

Before 17Z observations are packaged, specify [three descriptive checks](../scripts/fart_agent/contrast.py). For each hour count hits and false echoes both added and removed by the decisions, report changed cells without radar separately, and reconcile those totals to the main table. Repeat the comparison using the smaller of the two forecast areas at each threshold, ranking intensity within the measured grid with a shared tie order. This checks placement with identical coverage. Also show direct detection and false alarms where **both** forecasts trace at least half their pattern back to observed radar and where either falls short. These diagnostics leave all fields and the primary score unchanged.

## What computes each field

1. [The input packer](../scripts/fart_agent/packet.py) checks scan times, station files and the 16Z geography choice. It converts the station winds to grid-relative components. Terrain outside the slanted national boundary in 258 peripheral halo cells receives nearest-edge elevation. These cells are beyond the permitted travel distance into the target square.
2. [The environmental calculation](../scripts/fart_agent/environment.py) combines ASOS and sounding levels, excludes below-terrain values and integrates specific humidity through 500 hPa. It estimates steering wind, convergence, terrain lift, wet bulb and a bounded surface trend. It does not solve a national pressure or energy budget.
3. [Motion estimation](../scripts/fart_agent/motion.py) uses three measured radar times. Match local patterns using only shared observed pixels. Balloons supply a fallback wind. The [NWS training reference on radar and rain rate](https://training.weather.gov/nwstc/NEXRAD/RADAR/3-1.htm) gives the empirical relation used here, Z = 300 R^1.4. It is a bulk marker. The solver limits extreme initial values, estimates the relation between the lower and composite returns, and scales falling water from the two prior gauge intervals. The relation is especially uncertain in mixed precipitation, bright bands, hail and snow.
4. [The decision instructions](fart-llm-storm-instructions.md) use [a fixed contract](../scripts/fart_agent/choices.py) that permits one to five broad regions with observed support. For each hour it accepts a correction to movement of at most 25 km/h and a condensation multiplier from 0.5 through 1.5. Spatial influence decreases smoothly on a 65–210 km scale. It cannot set individual pixels or introduce arbitrary amounts of water.
5. [The transport calculation](../scripts/fart_agent/transport.py) separates radar pattern displacement from the flow of low-level vapor. It projects pattern motion to suppress artificial particle pileups. A finite-volume transport equation moves vapor independently with the measured low-level flow. Condensation draws from the available vapor shared among competing particles. [The two-reservoir calculation](../scripts/fart_agent/water.py) transfers water aloft to lower levels, allows evaporation and accumulates what reaches the ground. It counts imports and exports in its water check. Both echo estimates, QPF, snow water, 10:1 snow, Kuchera snow, temperature and dew point come from the same run. Report coverage separately, including when an advected parcel started in a radar gap.
6. [The issue tool](../scripts/fart_agent/issue.py) checks source and data signatures, physically ordered diagnostics, totals, finite coverage and the water budget. The M5 solves both arms. Vibe independently checks the saved arrays and timestamps before accepting the receipt. [Tests](../tests/test_plains_storm_agent.py) cover projection, transport, mass conservation, limits and missing measurements.

## Review and verification tools

[The renderer](../scripts/fart_agent/atlas.py) reads sealed grids, uses the viewer’s dBZ bins and adds state lines, coastlines and cities. Its 11 products × four times × two branches make 88 panels. [The offline packager](../scripts/fart_agent/bundle.py) exports those panels, the decision file, receipts and georeferenced numerical fields. The [separate evaluator](../scripts/fart_agent/evaluate.py) requires a valid prospective receipt for both forecasts before it can capture the viewer’s r29a fields. It uses the published 1-hour precipitation amounts for the gauge comparison. Forecast and radar values share an identical set of observed cells, and all forecasts are sampled at the same reporting stations. The verification outputs stay outside the forecast package.

[Regression tests](../tests/test_plains_storm_agent_score.py) cover the timing lock, measured masks, neighborhood calculations, false alarms and map boundaries, including exact inch thresholds in millimeters. The rehearsal export also checked every map and detected a deliberately altered image in a temporary test directory.

## Rehearsal and limitations

The first private 16Z rehearsal moved water with the echo pattern. By F04 it left 109 empty cells and concentrated the mass of up to 17.7 original cells into one output location. Reject that implementation. The separated transport left zero empty cells in the control. The M5 solved each four-hour branch in about 1.8 seconds excluding common setup, transfer, human or agent decisions and map production. This estimate uses a 192 × 192 target and 480 × 480 working array. It is unsuitable for extrapolating national cost without measuring that workload. No 16Z outcome was used for calibration.

This design extrapolates some upstream conditions where coverage is sparse. It closes an approximate water budget and prescribes winds, pressure structure, forcing, effective fallout times and thermal trends. It lacks many processes involved in developing convection and melting snow. A useful result would warrant independent, preregistered trials in different regimes.

On Vibe, private working files are in `data/performance/fart-moisture-20261227/analysis-20261227/unified/qc/agent-17`. The M5 equivalent starts at `results/analysis-20261227/unified/qc/agent-17` under the research checkout. Keep the experimental files out of station training, release selection and the live weather site.

## First Northeast observation at 18 UTC

The initial [four-way radar comparison](fart-northeast-2026122817/first-hour.png) uses 34,260 measured cells. At 20 dBZ, 27,684 of these were wet. The regional 33 km score was .9270 for r29a, .9373 for the physics control and .9372 for the agent decisions. Against physics, the decisions added 14 net hits and 18 net false echoes, or 2.74 per 1,000 clear. False share rose slightly, so this hour missed the combined limit. Almost the entire square was forecast wet. All three branches were too expansive. Mean absolute error of hourly water against the initial 40 gauges was 1.54, 2.39 and 2.58 mm respectively. Recheck after ASOS revisions. The preregistered primary comparison is F04.

A check rejected the first attempt to read the sorted receipt because its keys were alphabetical. The verifier now binds the forecasts by name in the declared order. The forecast arrays, comparison inputs, thresholds and scoring formulas did not change. A regression check passes distinct values through that exact reader.

## Four-hour decision at 22:17 UTC

**Reject the weather-specific changes on this case.** They reduced the primary 20 dBZ score at F04 from .8123 to .8035. They added 162 hits and removed 345, added 626 false echoes and removed 249. The net cost was 377 extra false cells among 13,709 measured clear cells, or **27.50 per thousand** compared with the numerical control. The false share grew from 34.62% to 35.66%. With forecast area held equal at 29,539 cells, the control still led .8123 to .8039. Over the 25,359 cells where both forecasts had at least half their source supported by radar, the changes also lost hits and added false echoes.

| Lead | 33 km FSS for r29a | Physics | Agent with physics | Hourly liquid MAE in mm, same order |
|---|---:|---:|---:|---:|
| F01 | .9270 | .9373 | .9372 | 1.54 / 2.39 / 2.58 |
| F02 | .8761 | .8924 | .8925 | 1.83 / 1.73 / 1.77 |
| F03 | .8333 | .8640 | .8618 | 1.84 / 1.77 / 1.73 |
| F04 | .7718 | .8123 | .8035 | 1.71 / 1.43 / 1.49 |
| Combined | .8556 | .8805 | .8780 | 1.73 / 1.83 / 1.89 |

The [F04 image](fart-northeast-2026122817/verified/reflectivity-f04.png) explains why the 20 dBZ result is incomplete. Both experiments cleared more of the New York coast than r29a, but the heavier band west of Scranton was too weak. At 35 dBZ and F04, r29a detected 58.9% of observed echoes, the control 15.1% and the agent 13.8%. Placement scores were .5073, .2836 and .2685. At 1 km the agent picked up only 0.62% of the 35 dBZ echoes. All three approaches had substantial problems. The physics control is a useful diagnostic for broad coverage on this case.

Across the 38 gauges with complete four-hour records the measured mean was 11.74 mm. Total absolute errors averaged 5.20, 5.17 and 5.16 mm. Nearly eliminating the mean total bias with the decisions did little to improve individual totals. With 167 temperature reports, hourly temperature errors averaged 0.44 °C for r29a and 0.63 °C for both experiments. Dew point errors averaged 0.47 °C and 0.57 °C. Snow was not verified.

[All eight comparisons](fart-northeast-2026122817/README.md#four-hour-radar-check) · [Radar and station measurements](fart-northeast-2026122817/verified/report.json) · [Attribution](fart-northeast-2026122817/verified/contrast.json). Two station files changed after the initial score. The radar input fingerprints and scores were identical. The original preselected question concerns a single short run. Keep it separate from the national and independent direct Astra trials.
