# Can Astra forecast the weather on its own?

## Design recorded on December 28 at 19:18 UTC

The owner asked to hand the whole forecast to Astra, using Vibe's observations, and compare it with r29. This is a private retrospective experiment. The 18Z forecast starts from observations collected before the request. There is no public forecast change. Treat all measures here as research.

**Division of work.** The [instructions](fart-astra-run-instructions.md) give GPT‑6.3 Astra at medium effort the input and output formats and control of the weather calculations. It can inspect the measurements, choose the weather method, write and run its own code, design its maps and perform quality checks. This experiment uses a dedicated Codex invocation on Vibe. An earlier [four-hour experiment](fart-llm-national-20261228.md) used a fixed numerical solver with limited agent decisions. It is separate.

**Separation.** A fresh working directory contains no prior code. The tools can read the observation directory, a Python environment and minimal runtime files. The input is read-only and tool networking, search, plugins, other agents and memory are disabled. Before launch a sandbox test verified that the forecast grids, data directories and source repository files were inaccessible to the tools. Write operations are limited to the scratch workspace. Do not hand the comparison or scores back to the forecasting process.

**Observation input.** The [18Z packer](../scripts/fart_astra/observations.py) accepts ASOS, radiosonde pressure levels above local ground, raw CWOP station variables, NEXRAD Level II, GOES‑19 ABI C13/C09 brightness temperatures, GLM lightning and static geography. Inputs are quality screened, decoded and mapped. There are no model outputs in this packet. The nominal radar volume window extends to 18:10 UTC. The surface and satellite observations end no later than 18Z. The existing reports were checked against the 18:25 receipt cutoff. The archive receipt is `00df7666137942925c33c9a416bc2bb39deba9a4ce6943b7d24f5453e52de8f0`.

**Reference.** The site currently runs r29a. The [r29 to r29a change](fart-echo-lifetime-20261227.md#runtime-only) overlaps one independent gust calculation with other work. Only `conditions.py` and `publish.py` differ in the two releases' forecast modules. The echo calculation is identical. The original r29 manifest hashes to `2ecbcfc25f034b7bd19e6a85e87bc00ba45e9f10f98fcc39732505cbf10ea742`, r29a to `9ef280c7bd81b3769af742d161588aace04a8dd779cb82436a0be9dd7b8f2af2`. Name the actual reference in every result.

### Planned comparisons

1. Run all 85 national hours on the 18Z case. Hash the delivered program, run notes and numeric grids. Audit all outputs before drawing conclusions. Compare to the same initialization and valid times, with identical observation support for both forecasts. Use measured composite reflectivity through F60, 1 km through F12 and ASOS temperature, dew point, wind, pressure and hourly precipitation through available hours. Compare accumulated amounts on complete gauge sequences. Snowfall products need a consistency check even if reliable measured totals are unavailable. Mark hours with no observation unverified. Do not score the initial analysis as forecast skill.
2. Replay the resulting program on the [entire existing 30-start 2026 calendar](../scripts/fart_astra/archive.py). Use the issue hours in chronological order, all 106 antennas, three hours of pre-issue N0B low elevation reflectivity and ABI observations and archived radiosondes and ASOS. These archival files can contain reporting revisions. Their nominal clocks must be causal. No outcomes or forecast fields are permitted as inputs. Preserve requested and actual counts. These replays test the program's generalization. If the first run contains issue-specific storm choices, separate those from the numerical core before replay. Document the distinction between decisions made by code and decisions Astra made individually. Distinguish any computational adaptations for storage and any data differences from the 18Z case. Keep only essential results after checking each replay.
3. Use the previously issued [paired r29a control](fart-independent-20261228/receipt.json) and matched NEXRAD labels. The weather sample has already been examined. No fitting, choosing a favorable period, selection, or deployment from it. Report all leads F13–60, including breakdowns for F13–35 and F36–60. Primary metric is neighborhood agreement (33 km Fractions Skill Score at 20 dBZ). Also compare detection, critical success, false share, false calls per thousand clear cells, strong returns, and timing where the radar hours are consecutive. Use the [existing thresholds](fart-echo-lifetime-20261227.md#release-criteria), including at most three extra false calls per thousand clear cells with no increase in false share. State missingness and uncertainty. Use only measured observations as truth.
4. Preserve a reproducible separation between the forecast, graphics and scoring. This run does not use HRRR. An isolated historical scoreboard for the previous study is [available separately](fart-forecast-comparison-20261228.md).

### Issue-specific decisions observed at 19:19 UTC

The first program contains explicit storm tracks chosen for the 18Z weather. Transplanting those locations onto different dates would be invalid. Keep the first forecast intact. Before any archival scoring, give Astra responsibility for a portable archive program in a separate workspace where the only weather it can see is pre-issue observations. Require its weather choices to be regenerated from the measurements for every issue. No weather, track coordinates or estimates from December 28 will be supplied. Report this as a separate experiment. The first version remains a direct test of a single issue handed to Astra. These decisions precede forecast scoring.

## First complete forecast at 19:21 UTC

[Open the nine forecast sheets](fart-astra-2026122818/README.md). The dedicated Codex request specified `gpt-6.3-astra`, medium effort. Launched 19:14:34 UTC, final report 19:21:47. The actual numerical pass with file output took 42.75 seconds. With nine eight-panel sheets and self-checks it took 70.35 seconds. Preparation, language-model work, verification against weather and publication are separate. The [summary](fart-astra-2026122818/sealed.json) includes the CLI usage counters. The request used 920,614 input tokens summed across steps, including 873,469 cached, and 14,818 output tokens. These counts apply only to this invocation.

Astra interpreted a deepening Mid-Atlantic low, a narrow band over Iowa and Missouri, and an incoming Pacific front. It prescribed time-varying features and storm tracks for this situation, interpolated surface and upper-air observations, estimated motion from radar, then calculated the hourly evolution in Python on Vibe. The delivered fields use 3 km output spacing. The predicted circulation is coarser and lacks a conserved atmospheric water budget. This is a scenario, with uncertain late storm initiation, mountain enhancement and snow transitions. The code used ABI, ASOS, radiosondes and radar. It did not use the available CWOP and GLM arrays in its calculations.

The delivered hashes were recorded before retrieving the matching numerical reference for this study. [Independent audit](../scripts/fart_astra/audit.py) passed all 85 files, 13 grids per hour, all 1,867,520 active cells, all nine sheets and the accumulation checks. The receipt hash is `0acd194ada855d05068857a0a00c99423e507f01a7b66d0e07e240dd960f7d8d`. The pressure and snow fields still need meteorological verification.

## First matched hour at 19Z

The [frozen r29a fields](../scripts/fart_astra/reference.py) cover the same 18Z launch as Astra. The [scorer](../scripts/fart_astra/score.py) uses the intersection of observed coverage for both. The reference receipt is `fc0b80bf6b0f0bdd13087f8a92a057f88026f4b1ff53111a088aecd7052dbf6d`. [Initial scores](fart-astra-2026122818/provisional-1.json) include 782,803 measured composite cells. Surface reports are preliminary.

| Observed field | r29a | Astra |
|---|---:|---:|
| Composite 20 dBZ neighborhood score, 33 km | .8335 | .8730 |
| Critical success at 20 dBZ | .5750 | .6166 |
| Detection at 20 dBZ | 87.15% | 87.03% |
| False echo fraction at 20 dBZ | 37.18% | 32.10% |
| False calls per thousand clear cells at 20 dBZ | 37.78 | 30.13 |
| Composite 35 dBZ neighborhood score | .7053 | .8096 |
| Detection at 35 dBZ | 84.79% | 61.21% |
| Composite 5 dBZ neighborhood score | .8882 | .7912 |
| 1 km 35 dBZ neighborhood score | .7342 | .6574 |
| Temperature mean absolute error, °C | .528 | .989 |
| Dew point mean absolute error, °C | .567 | .717 |
| Speed / gust mean absolute error, m/s | 1.033 / 1.534 | 1.250 / 1.792 |
| Pressure mean absolute error, hPa | .347 | .854 |
| Hourly liquid mean absolute error, mm | .150 | .200 |

At F01 Astra gained at the main threshold largely by reducing false alarms. It missed more strong echoes, forecast too much very weak echo and lost all six basic station comparisons. One hour is especially favorable to extrapolation. Astra's forecast was made after the nominal issue and weather at F01 had already occurred. Its isolated workspace excluded verifying data. Treat it as a replay.

## Portable replay plan recorded before scoring

[Experiment, exact code and sampling details](fart-astra-archive-20261228/README.md). The [separate prompt](fart-astra-archive-instructions.md) gave Astra one June 2024 practice launch. It made two complete 85-hour simulations, including graphics and checks. A further isolated decision and two practice runs on M5 tested the whole path. Both 2026 variants are fixed before looking at their performance. The one-off December 28 program is a separate experiment.

## Archive results at 20:00 UTC

[Results and maps](fart-astra-archive-20261228/README.md). FART r29a beat the fresh Astra operator at 20 dBZ neighborhood agreement on 25 of the 30 launch dates. F13–60 score .22292 for FART, .05116 for the autonomous Astra program and .05581 with one fresh decision per launch. The latter improved its own program, but detection stayed very low, and the share of predicted echoes that were false rose from 73.58% for FART to 87.14% for Astra. Do not promote. The two Astra approaches here share a weather engine. They are distinct from the original 18Z direct forecast, for which Astra coded everything within a single session.

## Prospective check registered at 20:05 UTC

Make a second direct run with the [20Z observation instructions](fart-astra-prospective-instructions.md). Require the delivery to be fixed before its first verification. Use all 85 hours, the same output keys, nine map sheets, the current primary-data packet and an isolated Codex session. Exclude all other weather, previously written code, scores and outcomes. Compare against the same-issue r29a numerical products and measured radar and stations as they arrive. Label separately if any valid hour passes before delivery. The two starts are highly correlated. This tests whether end-to-end delivery can precede the first valid time. It is not an independent set of weather systems.

### Scoring plan before the second direct run

The [prospective checker](../scripts/fart_astra/prospective.py) accepts only the 20 UTC launch, its observation receipt and the fixed instructions (`1fa13d9fecd865338548b64e36cc02ce8ad829c817f0a5594cc6fcd30401db78`). It commits to the source, all 85 grids, run record and nine sheets before opening the corresponding control. Check the issue clocks, all active and inactive cells, accumulation increments, snow ratios, dew point, gust and vertical ordering. The first prospective hour is determined from the time the hash manifest was completed. Record a failure without editing any issued field.

The comparison repeats the 18 UTC method. Compare the paired 20 dBZ fractions skill score (33 km square) first. Check weak and strong echoes, 1 km reflectivity through F12, detection, critical success, the fraction of predicted echoes that were false and excess false calls per 1,000 clear cells. Use the owner's maximum increase of three at 20 dBZ and require no increase in false share. Report the early hours separately from F13 onward. Verify surface errors and gauge totals for the same reporting stations, with a new cumulative pair whenever every intervening observation exists. Give the station files an additional revision interval before final reporting. A few neighboring morning or afternoon hours cannot qualify a model for release. No extrapolation of partial-day scores to F60 or F84.

### Supplementary question about the sharp loss after three hours

A high early placement score can result from echoes that barely move. For the two direct forecasts, group the usable hours into F01–03, F04–06, F07–12, F13–35 and F36–60. Stop each band at the last matched observation. Include per-hour scores. Keep the original pairwise scores on every valid measured cell. For a separate persistence comparison, use the common measured area at launch and verification. Hold the measured launch composite fixed as a third forecast, score all three on exactly that area, and count the 20 dBZ transitions. Look separately at echoes which remain at the same location, cells which clear, newly occupied cells, and locations remaining clear. An echo entering a previously clear grid cell can be an existing storm moving. Do not equate that count to storm initiation.

This diagnostic is specified after seeing the 18Z F01 result and before issuing the 20Z forecast. Report it as exploratory. It cannot change the release decision or the primary archive score.

### One-hour cross-check at 20:20 UTC

[Independent recount](../scripts/fart_astra/direct.py). On 775,233 composite cells measured at both 18Z and 19Z, the stationary image scored .9061 at 20 dBZ. Astra scored .8731 and r29a .8335 on exactly those cells. Of the 11,831 newly occupied locations, r29a detected 59.3% and Astra 58.3%. Both detected about 95% of echoes that remained at the same location. Of the 13,705 locations which cleared, r29a still predicted an echo at 69.9% and Astra at 71.9%. The main advantage of Astra at this hour was forecasting fewer echoes in the large area that remained clear. The stationary forecast had no ability to identify the new or clearing cells. Its high aggregate score shows how strongly continuing echoes can affect the first hour.

### Archived liquid and snow verification plan at 20:27 UTC

The [24-hour study](fart-astra-archive-20261228/precipitation.md) will use dated CoCoRaHS totals on Vibe. The archived station samples alone contain very few snowy co-locations. Re-extract the fields at all eligible reporting cells and verify the full numerical hashes against the original delivery. The 18Z and 20Z forecast programs are separate from the 30-launch archive engine and will not enter these scores.

### Daily amount check at 20:38 UTC

The [raw observer audit and results](fart-astra-archive-20261228/precipitation.md) support keeping r29a. For 29 archive launches the fresh-decision Astra variant detected just 11.3% of reports of measurable liquid and 7.0% of reports of measurable snow using Kuchera. FART's reconstruction detected 71.3% and 53.7%. Both forecasts need better heavy-snow detection. A zero forecast has lower all-report absolute snow error than either model.

## Second direct delivery at 20:39 UTC

[20Z forecast sheets](fart-astra-2026122820/README.md). GPT‑6.3 Astra medium received only the new primary-data packet, static geography, an empty work area and its instructions. The observation receipt was `cf0d2b7dd872327c11e827294c79c2719d4a13d470272d45b398142027858623`. The last included Level II sweep ended at 20:09:47 UTC. The analysis cutoff was 20:25 UTC.

The forecast session ran from 20:25:18.753 to 20:39:35.395 UTC. The immutable [delivery inventory](fart-astra-2026122820/manifest.json) was recorded at 20:39:43.355 UTC, 1,216.645 seconds before the first valid hour. The [independent checker](../scripts/fart_astra/prospective.py) opened the observations, matched the digests, reopened the 85 hourly files, checked active and inactive cells and decoded the nine forecast sheets. The first check stopped with code 143 after logging F72. A fresh pass on the exact same locked files completed through F84. No forecast was repeated or edited.

Each national forecast contains 2,063,609,600 active numerical values. The agent designed the method and issued commands. Its Python programs on Vibe performed the grid calculations and map drawing. The CLI counted 3,342,543 input tokens of which 3,262,138 were cached, and 25,358 output tokens. This records a single issue's interaction, including repeated context. It is not a billing estimate. Prescribed storm paths and fronts are part of this issue-specific forecast. The method can be coded and run within an hour, but this demonstration does not show that unattended hourly regeneration is reliable or that the forecast beats r29a.

## Additional checks selected before the first 20Z verification

The operational reference is also fixed for this window. At 20:58:52 UTC the site had already published all the 20Z comparison hours through F24. I recorded checksums for 276 numerical field and hour combinations before F01, plus the original timestamps and file hashes for four F01 maps. This [early inventory](fart-astra-2026122820/prevalid.json) has SHA-256 `4cb1b31c5f9f29cc7af6ad669f6515bf3cb9663be8e08f175e1da01f28694646`. The later F84 capture must match these original rows. The reference F01 reflectivity image was written at 20:22:25 UTC. The two forecasts used their own operational data cutoffs. Their input sets are not identical.

For both direct forecasts compare 20 dBZ echo placement with keeping the measured launch radar stationary, restricted to cells measured twice. Also check how often a forecast is active over cells that clear, newly exceed the threshold, stay active or stay clear. Treat these as changes at fixed locations. They cannot distinguish a storm moving from a storm forming or dying. Score the main two-way comparison over all measured valid-hour cells. This supplementary check was introduced after the first 18Z results.

Add checks on reporting stations. Compare temperature, humidity as dew point, pressure, wind and hourly liquid against keeping the launch measurements unchanged at that site. Evaluate vector wind where both components are known and report calm treatment. Compare hourly liquid at 0.01 and 0.10 inches, include misses and false calls, and compare errors at wet gauges as well as all reporting gauges. Use common reports, explicitly distinguish complete accumulation sequences, and give the always-dry error for context. These diagnostics do not change the release test.

### Control and first station checks at 21:15 UTC

All 276 numerical rows in the [pre-valid inventory](fart-astra-2026122820/prevalid.json) matched the [full reference](fart-astra-2026122820/reference.json) captured at 21:06:31 UTC, including every 20Z composite and surface lead through F24 and 1 km reflectivity through F12. [Verification receipt](fart-astra-2026122820/prevalid-check.json) · [Reader](../scripts/fart_astra/prevalid.py).

For the 18Z replay through F02, the main 20 dBZ placement score went from .8335 for FART to .8730 for Astra at F01, then .7810 to .7623 at F02. At F02 the extra false coverage exceeded nine cells per 1,000 clear. On identical launch and outcome coverage, stationary radar scored .9061 and .8420, above both programs at both leads. Early real-world weather checks remain provisional. The [additional station comparison](../scripts/fart_astra/direct_surface.py) reproduces the original basic station scores first. It treats winds below 1 mph as calm for all methods, excludes missing directions at greater speeds, and checks angles only with at least 5 mph observed and all three forecasts non-calm. The vector comparison uses the site's speed and meteorological bearing.

A separate [wet-window check](fart-precipitation-windows-20261228.md) on the same archive examines how useful FART's existing station probabilities are even when exact radar echoes are hard to place. It does not feed later observations into any forecast.

### Direct precipitation amounts at 21:58 UTC

For the prospective 20Z run, add [a wet-period comparison](fart-precipitation-windows-20261228.md#forward-check-planned-at-2158-utc) against the same station observations. Keep probability and amount scores separate. Several adjacent wet hours count as one wet period. This cannot affect either forecast.

## Pause at 22:22 UTC

The two direct forecasts are complete through F84. The last available verification at the pause was 22Z on December 28. Its radar archive included 104 sites. Each row below compares the forecasts over measured cells using 33 km fractions skill. Larger values indicate better neighborhood placement. Both last rows use the same 22Z observation.

| Start and valid time | Lead | r29a 20 dBZ | Astra 20 dBZ | r29a 35 dBZ | Astra 35 dBZ |
|---|---|---:|---:|---:|---:|
| 18Z to 19Z | F01 | .8335 | .8730 | .7053 | .8096 |
| 18Z to 20Z | F02 | .7810 | .7623 | .5764 | .5896 |
| 18Z to 21Z | F03 | .7251 | .6533 | .4910 | .5060 |
| 18Z to 22Z | F04 | .6762 | .5715 | .4001 | .4880 |
| 20Z to 21Z | F01 | .7641 | .8488 | .5968 | .7218 |
| 20Z to 22Z | F02 | .6757 | .7178 | .5106 | .6184 |

The prospective 20Z run led on this placement measure in the first two hours. At F01, leaving the launch radar stationary scored .9096 on cells measured twice, above both forecasts on that common coverage. The short comparison cannot establish long-range performance. No selection or training should use these results.

* [18Z provisional radar and station report](fart-astra-2026122818/provisional-4.json) and [r29a reference](fart-astra-2026122818/reference.json).
* [20Z provisional radar and station report](fart-astra-2026122820/provisional-2.json) and [r29a reference](fart-astra-2026122820/reference.json).

The secondary comparison with stationary radar and the extended surface checks stopped at F03 and F01 respectively for the 18Z and 20Z runs. The last station reports can still be revised. See the [pause notes](fart-storm-formation-20261228.md#pause-and-restart-notes-at-2222-utc) for local inputs. No further live collection is scheduled for this experiment.
