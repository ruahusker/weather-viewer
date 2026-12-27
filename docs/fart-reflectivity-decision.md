# How we will judge FART reflectivity, hours 13–60

**27 December decision · Keep r29 live.** The [reserved radar comparison](#decision-on-reserved-radar) showed better placement around hour 48 and acceptable false coverage. The trial removed too many continuing echoes and lost skill at hours 13–15. [Score chart](fart-reflectivity-skill-20261227.png) · [Radar examples](fart-reflectivity-examples-20261227.png) · [Numerical results](fart-following-results-20261227.json)

**Decision to make.** Should one change to FART’s simulated composite radar replace the version currently on the site? Keep the existing version if the evidence is weak or the change leaves false echoes behind moving storms. Work on hours 0–12, new sensors, wind and other products stays parked.

## What counts as a better forecast

Use [NEXRAD Level II](https://www.ncei.noaa.gov/products/radar/next-generation-weather-radar) reflectivity measured at the forecast's valid time. Construct the composite from the measured elevations. Compare the current FART algorithm and one challenger on exactly the same launch, lead, observation coverage and 3 km grid. Use the same forecast weather, initialization, and random texture in both. No other model supplies inputs or targets. Keep verification observations out of both forecasts.

The first number to read is **Fractions Skill Score (FSS) at 20 dBZ in 33 km squares**. In each 11 × 11 square, compare the share of cells with an echo at or above the threshold. A small displacement can still earn partial credit. A score of 1 is a perfect agreement of fractions. It is not a percent correct. [MET verification guide](https://dtcenter.org/sites/default/files/community-code/met/docs/user-guide/MET_Users_Guide_v8.0.pdf#page=414)

| Question | Measure | What could fool it |
| --- | --- | --- |
| Did FART put the rain band in the right area? | FSS at 33 km, with a 99 km check for broad patterns | A larger rain shield can raise FSS. Repeat with the same forecast area in both versions. |
| Did it identify actual echoes? | Hits divided by observed echoes, and critical success index (hits divided by hits + misses + false alarms) | Predicting an echo everywhere increases detection. Include dry locations and completely missed events. |
| How much extra weather did it invent? | False cells per 1,000 observed below the threshold, false fraction of predicted echoes, and total forecast versus observed area | One ratio can improve even as more clear locations receive a false echo. |
| Did echoes form and clear on time? | Onset and exit skill over one and two hours. Count stale echoes when radar clears and retained echoes where radar stays active. | Simply erasing echoes reduces trails. Compare on the same earlier hits for both methods and check the continuing storms. |
| Did the improvement survive beyond large systems? | Separate weak returns (5 dBZ), the main 20 dBZ test and stronger cores at 35 and 45 dBZ. Split dry, small and organized cases. | A few widespread storms can dominate the pooled result. |

**Why both false-alarm measures matter.** In an [earlier, separate replay](fart-moisture-results-20261227.md#where-the-gains-come-from), 20 dBZ FSS at hours 36–60 rose from .1215 to .1716. But false forecasts rose from about 10 to 16 per 1,000 locations below 20 dBZ. When both forecasts were limited to the same area, FSS was .2633 versus .2645, with no clear placement advantage. That change stayed off the site.

### Fair comparison

- Use the [reserved calendar](fart-following-dates-20261227.json). It spans 120 dates, ten radar sites per date, 106 distinct sites and three consecutive valid hours. Test F13–15, F24–26, F36–38, F48–50 and F58–60. Report each window. The last three test the hardest long-range problem. The first two check the earlier forecast and the transition after F12. These are samples across the range. They do not verify all 48 hours individually.
- Historical replays use the r27e reflectivity algorithm that remains in r29. They cannot exactly reconstruct all live adjustments. Report actual issued forecasts separately. The forecast grids are based only on FART's own observation-driven pipeline.
- Use real [scan times and coverage](../scripts/fart_moisture/samples.py). The scan midpoint must be within seven minutes of the target and the scan must start after the launch. Use finite radar returns between 15.1 and 143.9 km from the radar. The [neighborhood score](../scripts/fart_moisture/metrics.py) requires a measured center with at least 90% coverage. Missing data never count as dry. This test cannot certify the open ocean, radar shadows, or rainfall reaching the surface.
- For [equal-area placement](../scripts/fart_moisture/placement.py), keep as many strongest cells in each map as the smaller prediction has above threshold. Rank using only forecasts. The comparison applies where both maps forecast some echo. An empty map still counts in the main scores.
- Keep a storm's sites and forecast leads together. Estimate uncertainty with 8,000 paired resamples of seven-day blocks. Multiple launches verifying against one scan are not independent storms. Reserve the 2026 outcomes for a single check after selecting one method on 2025 development dates. Record the code, weights, tolerances and forecast checksums before that comparison.

### Decision rule

On December 27 at 13:18 UTC, the owner chose a limit of **three additional false echoes per 1,000 observed cells below 20 dBZ**. This replaces the provisional one-cell allowance. The other limits are project recommendations for this experiment. Use one existing candidate, the `narrow` rule from the previously opened 2025 pilot with the `point` fit. That pilot already informed selection. A successful replay on those dates only qualifies a method for independent testing.

| Check on the late group | Requirement |
| --- | --- |
| Main score | Improve FSS at 20 dBZ and 33 km by at least .010 on the 0–1 scale. On reserved dates require the paired 95% interval for the gain to be above zero. |
| Placement | With the same forecast area, 20 dBZ FSS must improve. Keep the uncertainty interval and the number of comparable cases visible. |
| Detection | Increase both detection and critical success index at 20 dBZ. |
| False alarms | Allow up to 3 additional false cells per 1,000 measured below 20 dBZ (an increase of at most 0.3 percentage points). The fraction of forecast 20 dBZ echoes that are false must stay flat or fall. Report actual counts. |
| Trails and missed clearing | Among common prior hits where radar cleared, allow no more than one percentage point more lingering echoes. Among common prior hits where radar stayed active, allow no more than one point less retention. Report onset and exit scores too. |
| Other strengths | Do not lower 5 dBZ FSS. Preserve all pixels at 35 dBZ and above, including their intensity. |
| Other forecast hours | Check earlier sample windows separately. Do not trade away their skill to win at F36–60. |

The preliminary screen uses the [2025 paired development archive](../scripts/fart_moisture/late_replay.py). Each pair is one hour apart and ends at F24, F36, F48 or F60. The primary group uses the last three endpoints. Use F24 as an earlier check. If the candidate fails a requirement on the development set, record a hold and leave the independent radar sample available for a future improvement.

### Publication decision

Report a clear **hold** or **eligible for a national trial**. A positive test is followed by a separate national check of the F12–13 handoff, motion and false boundaries, unchanged stronger cores, runtime, memory, disk rotation and the ability to finish the normal 84-hour release on schedule. Never deploy on an attractive example map or on a single score alone.

## Development result · 27 December 13:19 UTC

**Eligible for an independent check only.** These 2025 dates informed the choice, including the pilot and the earlier development work. The new pass matched all 940 pilot comparisons. The reference score components on all 6,576 pairs also matched the previous FART replay. The r27e and r29 snapshots and the research copy of `refl_gen.py` shared SHA-256 `ca94dad85ab42577a550962c8dd10e12487fa94c7b11b7f4a642aab938938287`. Both snapshots used the same `fart-refl-gen-v1` weights.

The late group has 4,932 site and forecast pairs from 339 valid times, 106 radar sites and 49 weekly blocks. This is a composite reflectivity test at 20 dBZ. Equal area is a separate comparison restricted to the 490 pairs with some forecast echo in both maps. All 4,932 pairs count toward the main score, including dry periods. Values in the final column compare forecasts on the same earlier hits where radar then cleared. Negative values mean fewer lingering echoes.

| End hour | Current FSS | Trial FSS | Change | Equal-area FSS change | Extra false per 1,000 | Lingering change, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F24 | .2341 | .2599 | +.0258 | +.0194 | −.322 | −4.09 |
| F36 | .1865 | .2100 | +.0235 | +.0208 | +.565 | −.62 |
| F48 | .1315 | .1667 | +.0352 | +.0143 | +.713 | −2.39 |
| F60 | .0594 | .0676 | +.0081 | +.0135 | −.450 | −3.07 |
| F36, F48, F60 pooled | .1297 | .1526 | +.0229 | +.0171 | +.276 | −1.41 |

The trial gained 11,145 hits (72,583 to 83,728) and added 9,324 false cells (311,854 to 321,178). It still missed 1,387,352 of 1,471,080 observed echo cells. The false alarm ratio decreased from 81.12% to 79.32%. The share retained when the radar stayed active decreased from 52.47% to 51.91%. The weak 5 dBZ threshold had 149,396 more false cells and 369,680 more hits. The owner’s false coverage limit applies to 20 dBZ. The 35 and 45 dBZ values were unchanged. The development check shows no improvement in those strong echoes.

The descriptive paired interval for the primary change was +.0034 to +.0439. Equal-area change was +.0107 to +.0227. The F60 interval crossed zero. Selection on this same sample prevents treating these as independent confirmation.

### Reproduction

Use the project root on Vibe, the national Python environment and single-thread scientific libraries. The development score table has SHA-256 `959891f3fd576b4415b3c6ef666ec672d3e44ba5d5cdcdc14605dc8a6bba076f`. Its [scorecard](../scripts/fart_moisture/late_decision.py) has SHA-256 `94064ad4dd7b4b710f7ebfe7cfb076b6b564ceef3244fc4b8139a335388a513d` for the JSON output.

```sh
D=data/performance/fart-moisture-20261227
P=data/plains/env/bin/python
export WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$P" -m scripts.fart_moisture.late_decision "$D/episodes/decision-2025.npz" "$D/episodes/decision-check.json" --allowance 3
cmp "$D/episodes/decision-2025-card.json" "$D/episodes/decision-check.json"
```

The [independent comparison](fart-following-lock-20261227.json) was registered on GitHub at `b4a8081` before generating forecasts for verification. Its single eligible upgrade is `point-narrow`. The archived earlier approaches are included as diagnostics only. Both the one-hour and two-hour clearing comparisons use the stated one-point tolerance.

### Reading the map examples

For the [map examples](../scripts/fart_moisture/following_examples.py), use the 10th, 50th and 90th percentile of the change in 33 km FSS measured on a single radar site, valid time and lead. Fix this selection before scoring. Show organized late cases with at least 112 connected radar cells at 20 dBZ or more and at least 100 cells at that threshold in each forecast. Each cell spans 3 km on a side. The example selection favors cases with something to see in both forecasts. It has no role in the overall decision. A site may contribute more than once to the comparison. Gray areas in each panel are outside the usable measurements, including the center near the radar.

## Reserved radar comparison · 27 December

**One change.** The [trial](../scripts/fart_moisture/echo_extent.py) uses FART’s own forecast of the changing air column to adjust where weaker returns form, persist and fade. It trims weak fringes where the forecast environment is losing support. It preserves every existing echo of 35 dBZ and higher and cannot introduce a new one. Any measured gain will apply to lighter echoes.

**Calendar check before scoring.** On the M1 the [dates and radar sites](../scripts/fart_moisture/following_dates.py) reproduced exactly from the earlier calendars and seed. The 360 target hours share no hours with the 1,682 earlier ones. The closest separation is four hours. The 120 windows include all twelve months, with just two December windows. Each of the 106 sites appears 11 or 12 times. The closest two radars in a window are 351.6 km apart. Dates can still share a storm. Uncertainty is grouped by week.

This is a historical comparison controlled for forecast inputs. It tests the change to the reflectivity generator. Some of the same areas and seasons occur in training. A win here cannot establish the performance of the entire hourly national system, and counts of cells, forecast fields and radar scans are different denominators.

**Radar processing.** The [composite calculation](../pipeline/plains/storm_archive.py) takes the strongest return across valid elevations above terrain. It requires two or more measured levels with the lowest no higher than 4.5 km above ground. A small speckle filter rejects isolated hits with fewer than three active cells in a 3 × 3 square. The coverage and timing checks above then apply. Proportions of false alarms refer to locations below 20 dBZ, which can include light echoes.

**Forecast receipt.** At 13:32:41 UTC all 18,000 site and forecast hours had been generated, before the radar outcomes were copied to the verification directory on Vibe. The 1,500 forecast files are listed in `$D/following/issued/complete.json` with receipt SHA-256 `05d527e438684ec4b6df94c7d08db94d5cf5a503907e6151ea97810e64888cfe`. The [comparison rules](fart-following-lock-20261227.json) have SHA-256 `1631a7a85b422136e14be78409d5fe448441f4524def3082af9608bcfff4f6ce`. The site selection and map ranks were recorded in `d1abf80` or earlier.

## Decision on reserved radar

**Hold the change.** The trial improved echo placement near hour 48 and met the owner's limit on extra false coverage. It lost too many real echoes earlier in the forecast. Leave r29 unchanged. The new approach did not earn a national trial.

Each of 3,512 distinct radar scans from 106 sites appears in five forecast comparisons on the same weather. The 88 missing scans were excluded without replacement. The 17,560 paired forecasts cover all 360 valid hours and all 120 three-hour windows. The median time from the scan midpoint to the target was 139 seconds and the maximum was 358.25 seconds. There are 47 seven-day blocks with data.

### Where the score changed

A higher 33 km fractions skill score at 20 dBZ means better agreement on the fraction of each neighborhood with echoes. The interval shows uncertainty in the change, trial minus current FART. Repeated forecasts of one radar scan stay together in every resample. The three windows from hour 36 onward form the primary comparison. The windows were fixed in advance. We are reporting the individual windows to explain the result. They do not qualify separate changes for release.

| Hours from launch | Current | Trial | Change | Paired 95% interval | Extra false cells per 1,000 below 20 dBZ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 13–15 | .2857 | .2688 | −.0169 | −.0282 to −.0060 | −2.399 |
| 24–26 | .2186 | .2188 | +.0002 | −.0200 to +.0235 | +.029 |
| 36–38 | .1701 | .1918 | +.0217 | −.0001 to +.0495 | +.944 |
| 48–50 | .0927 | .1233 | +.0306 | +.0101 to +.0565 | +1.156 |
| 58–60 | .0552 | .0533 | −.0019 | −.0145 to +.0086 | −.083 |
| **Late windows** | **.1094** | **.1265** | **+.0172** | **+.0020 to +.0366** | **+.673** |
| Earlier windows | .2537 | .2448 | −.0089 | −.0216 to +.0060 | −1.185 |

Each lead window contains 3,512 forecast and radar pairs. Pooled scores come from the combined counts in the applicable windows. The final window showed no reliable improvement. The strongest evidence of improvement was around F48. F13–15 showed a clear loss. The early group failed both safeguards for placement and critical success.

### Did the forecast catch more echoes?

At 20 dBZ in the late group, radar showed echoes in 3,519,015 grid cell comparisons and values below 20 dBZ in 71,836,134. The 3 km cells repeat across launch times. One storm can contribute many comparisons. These numbers measure simulated reflectivity, which cannot tell us the amount of rain reaching the ground.

| Late 20 dBZ measure | Current | Trial | Change |
| --- | ---: | ---: | ---: |
| Correct echo cells | 135,673 | 156,045 | +20,372 |
| Missed echo cells | 3,383,342 | 3,362,970 | −20,372 |
| Detection | 3.86% | 4.43% | +0.58 points |
| Critical success index | .0338 | .0384 | +.0046 |
| False echo cells | 493,944 | 542,265 | +48,321 |
| False per 1,000 observed below threshold | 6.876 | 7.549 | +.673 |
| False share of predicted echo cells | 78.45% | 77.65% | −0.80 points |

The additional false coverage was below 3 per 1,000, with a paired 95% interval of −0.39 to +1.81. The share of forecasts that were false improved slightly in this sample. Its change interval spans zero. Detection is still very low on the exact 3 km cells. Both versions missed over 95% of observed 20 dBZ cells in the late group.

The earlier windows lost 20,944 correct echoes and eliminated 56,763 false ones. In the sample as a whole, the loss of correct echoes early slightly exceeded the gain later. The early critical success index fell from .0854 to .0800. This is a specific reason to protect hours 13–15.

### Placement versus excess area

At equal forecast area the late 33 km score rose from .2263 to .2416. The paired interval for the change was +.0091 to +.0223. That comparison covers 879 of 10,536 late pairs, with 473,822 predicted cells per method. Only those 879 had some forecast echo at 20 dBZ or more in both versions. The main score includes every pair. The 99 km score rose from .1516 to .1700, with a change interval from −.0013 to +.0429.

The largest weakness was missing whole systems. There were 2,481 late comparisons with an observed feature of at least 112 connected cells. In 1,973 of those, current FART predicted no 20 dBZ echo anywhere in the measured area. The trial reduced that count to 1,809. Where observed features were smaller, the number of correct cells slipped from 2,412 to 2,337. In the 1,380 comparisons with no observed echo of that strength, false cells fell from 23,429 to 20,636.

The first three hours of this test explain most of the earlier loss. At F13–15, the trial added 4,573 correct 20 dBZ cells and removed 21,378 that current FART had right. It also removed a net 57,450 false cells. More selective clearing would help. This sample starts at F13 and cannot measure the change from F12 directly.

### Did echoes clear too soon?

For each starting cell, both methods first had to agree with radar that an echo was present. At the next time, we separated cells where radar still had an echo from those that cleared. The late comparison included 6,969 one-hour pairs and 3,489 two-hour pairs.

| What radar did | Gap | Eligible cell comparisons | Current still active | Trial still active | Change in points | Limit |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Cleared | 1 h | 21,383 | 42.13% | 39.64% | −2.49 | Pass |
| Cleared | 2 h | 15,242 | 29.46% | 30.11% | +0.64 | Pass |
| Stayed active | 1 h | 44,946 | 48.53% | 46.47% | −2.06 | **Fail** |
| Stayed active | 2 h | 18,381 | 38.83% | 37.46% | −1.37 | **Fail** |

Fewer stale returns after one hour came with fewer correct continuing returns. The two continuing-echo changes had 95% intervals of −5.09 to +0.61 and −4.48 to +2.03 percentage points. These measurements do not establish a universal loss. The preselected release rule limits the measured decline to one point at either gap. Both exceeded that limit.

Across **all** measured cells, one-hour onset critical success rose from .0141 to .0174 and one-hour exit critical success rose from .0137 to .0167. The corresponding two-hour scores rose from .0191 to .0215 and from .0185 to .0206. These measures include previously missed events.

At the weak 5 dBZ threshold, late 33 km FSS increased from .1286 to .2675. That gain included 1,134,435 more hits and 538,067 more false cells, or 9.43 additional false cells per 1,000 measured below 5 dBZ. The owner's three-cell limit applies at 20 dBZ. The strong returns remained identical, including their intensity. Scores at 35 and 45 dBZ remained low at .0167 and .0005 respectively.

### What to take forward

The comparison failed four checks. Both earlier placement and critical success declined, and the trial removed too many continuing late echoes at both intervals. No alternate control, subset of leads or new threshold is eligible from this sample. The dates are now used. The main lesson for a future design is to distinguish the conditions that support continuing echoes from those that favor clearing. A change selected using these results would need new independent weather dates.

[View the five lead windows and uncertainty intervals](fart-reflectivity-skill-20261227.png)

![Change in 33 km neighborhood score and additional false echoes in the five sampled forecast windows](fart-reflectivity-skill-20261227.png)

The fixed map rule selected three cases from 332 eligible comparisons. DIX at F49 shows lost coverage. FFC at F37 gained some coverage in the east and still missed much of the observed storm. LGX at F36 improved placement without capturing the stronger observed band. These examples show one part of the sample. The summary above includes empty forecasts and dry cases too.

![Three side-by-side comparisons of current FART, the trial and NEXRAD at the same places and times](fart-reflectivity-examples-20261227.png)

### Verification and files

The forecast receipt was recorded at commit `6bdfb5e`. The scorer checked the file hashes, sites, valid hours, lead times, observation locations and scan hashes. The direct check on Vibe reconstructed the radar footprint and recomputed the 11 × 11 boxes with integer summed-area tables and double precision. Forecast and observed echo counts, hits and eligible neighborhood counts agreed exactly for all 17,560 pairs. The pooled FSS agreed within 0.000000002 in both groups. All 688 independent spot checks agreed on counts of echoes forming, clearing, continuing or staying absent. We also confirmed that all 18,000 forecast comparisons retained the same locations and intensities at 35 dBZ and above.

The first verification process exited with signal 15 after logging 4,204 sequences, without saving a score file. No cause was established. All sequences were recomputed in batches of 100 from the same frozen forecasts and radar inputs. The one-time runner in `$D/following/measure_batches.py` used the registered [observation load and scoring functions](../scripts/fart_moisture/following_verify.py) unchanged, kept the original case order and saved the additional execution details in the file metadata. Its SHA-256 is `c3e164ab4916edbbb597ec24d077b21af309952e7db928235005a5ca019afec4`. The verification file has SHA-256 `23cf4533c4d8401359324d5f50bfd45949a52dc42d71e6171fc5bbaf5774d320`. The report has SHA-256 `798bea5d5ade0f528c36bc629c631e0b05ba971634fcb6006d81ec3b7f0e04e2`. A repeat report was identical. The [decision program](../scripts/fart_moisture/following_report.py) checks the source files against the original registration. The separate arithmetic checks are in `direct_check.py` and `check_transitions.py` in the same directory on Vibe.

The 30 tests for the following comparison, examples, decision logic, echo extent, sequences, cells, edges and ranking passed. For a repeat check on Vibe, use the environment from the development section and a fresh output directory. The original single-process verification command below takes several minutes. The score arrays should agree even though the metadata from the restartable execution and its file digest differ. The full [numerical result](fart-following-results-20261227.json) includes the paired intervals and decisions. Older controls in that file were excluded from consideration.

```sh
F="$D/following"
L=docs/fart-following-lock-20261227.json
K=1631a7a85b422136e14be78409d5fe448441f4524def3082af9608bcfff4f6ce
I=05d527e438684ec4b6df94c7d08db94d5cf5a503907e6151ea97810e64888cfe
OUT=$(mktemp -d "$D/recheck.XXXXXXXX")
"$P" -m scripts.fart_moisture.following_report "$D" "$F/verified.npz" "$L" "$K" "$I" "$OUT/summary.json"
cmp "$OUT/summary.json" docs/fart-following-results-20261227.json
"$P" -m scripts.fart_moisture.following_examples "$F" "$OUT/examples.png"
"$P" "$F/plot_skill.py" "$OUT/summary.json" "$OUT/skill.png"

# Optional full rebuild from the frozen forecasts and radar
"$P" -m scripts.fart_moisture.following_verify "$D" "$L" "$K" "$I" "$OUT/check.npz"
"$P" -m scripts.fart_moisture.following_report "$D" "$OUT/check.npz" "$L" "$K" "$I" "$OUT/rebuilt.json"
"$P" - "$OUT/summary.json" "$OUT/rebuilt.json" <<'PY'
import json, pathlib, sys
a, b = (json.loads(pathlib.Path(p).read_bytes()) for p in sys.argv[1:])
assert a["decision_card"] == b["decision_card"]
PY
```

### Operational check

The public 12Z issue passed the inventory comparison across all 85 forecast times, 154 products and 11,283 maps. The two endpoints of each tested three-hour window were also fetched from the public site. All ten reflectivity files matched the published copies byte for byte. Public composite reflectivity runs through F60. The full forecast runs through F84. Experimental maps and verification observations remain outside the publishing tree. Routine learning continues on its existing schedule.

The 13Z issue that ran alongside the verification published at 14:11:12 UTC. The pipeline took 3,291.9 seconds. The publisher used 3,297.6 of its 3,443 seconds including overhead. The same inventory checks passed and the ten public reflectivity downloads made during publication matched the final files. The 07Z retirement and verification of the saved research files are recorded in the [disk audit](fart-storage-20261227.md#remaining-private-copies--1354-utc).
