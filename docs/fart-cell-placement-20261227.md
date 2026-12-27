# FART storm placement and the independent benchmark

27 December 2026. Use composite Level II NEXRAD reflectivity as the outcome throughout. All experiments described here are private. The national viewer continues to serve the r29 forecast on the r29a runtime.

## What happens around hour six

The transition in [ReflGen](../pipeline/plains/refl_gen.py) begins at F04. The sharpener supplies one third of the blend at F04, two thirds at F05 and the full output at F06. The tracked field still conditions generation through F12. Thereafter initiation and dissipation depend on the atmospheric forecast and generated echo structure. An apparent break between hours can reflect a changing mix of two algorithms as well as changes in weather.

[Matched national hours](fart-matched-hours-20261227.json) from [handoff_score.py](../scripts/fart_analysis/handoff_score.py) use the same nine verifying times at each lead. Six scans span 07–12 UTC and three span 18–20 UTC on Dec 27. The later scans cover 104, 104 and 105 sites. They use recorded, forecast-time components from the national runs, including some runs whose full publication failed. Reported fields match the saved grids where a final grid was retained. The 15Z and 16Z forecasts in this record are private components. The 20 dBZ fractions skill score (FSS, 33 km) compares how much of each neighborhood contains echoes. Higher is better. Each lead includes 5,964,873 measured pixel-times.

| Same radar times | F04 | F05 | F06 | F07 |
|---|---:|---:|---:|---:|
| Earlier six, final | .5645 | .4906 | .4835 | .4463 |
| Later three, final | .6257 | .5616 | .5017 | .4667 |
| Later three, tracked | .6168 | .5855 | .5514 | .5165 |
| All nine, final | .5930 | .5221 | .4914 | .4553 |

Later F06 detection fell from about 46% before sharpening to 31.9% after. This is a one-day diagnosis. A smooth tracker can score better on coverage while placing fewer intense cores. Use the two criteria together.

## One-to-one core matching

[Cell metrics](../scripts/fart_analysis/cell_metrics.py) find local 35 dBZ peaks supported by three active 3 km cells in a 3 by 3 box. Require the common measurement mask around the center. Suppress closely spaced duplicate peaks within 12 km. Use optimal one-to-one assignments to maximize matches within 24 km, then minimize distance. The critical success index (CSI) is hits divided by hits plus misses plus unmatched forecast cores. Check 12 km and 48 km and two other intensities. Distance between matched centers alone can be misleading when one prediction misses many cores. Count a missed and a spurious storm as a full matching radius in the additional distance score.

The short reconstructions use the frozen FART station, radar, sky and generator releases, the native seed 2574 and individual radar footprints. Only the interior with measured support is scored. Surrounding radars, national noise history and live adaptation can differ. Dates and cases have appeared in other studies. This is model development evidence. It does not certify national performance.

## Rain-cooled outflow

[Recreate the atmosphere](../scripts/fart_analysis/cell_data.py) using the same station issue and check pointwise rain probability and rate. Interpolate eight pressure anchors onto FART's parcel levels before lifting. The first attempted direct call used the wrong vertical dimension and failed before issue. M5 receipts under `early/columns/{development,v2a,v2b}` begin with `abccc6f1`, `5fa3f637` and `25812ac8`. Omit underground levels. [Evolve a 550 m slab](../scripts/fart_analysis/outflow.py) every minute for 30 minutes in a frame moving with the steering flow. Limit cooling by available rain and the wet-bulb deficit. Acceleration, drag, dilution and convergent ascent allow growth near an edge. A fixed storm-relative rain source makes this a response test. For context see the research on [cold pools](https://journals.ametsoc.org/view/journals/mwre/152/3/MWR-D-23-0154.1.xml).

[Forecast](../scripts/fart_analysis/cell_issue.py) and [scoring](../scripts/fart_analysis/cell_score.py) are separate. Forecasting 3,080 patches took about 10 seconds after preparation. Under `early/outflow`, the forecast receipt SHA-256 is `e571f99cae5f375892ddfe4f4c64e6b53024b577ec7855abcd6ab38544460912`. Report `b33281c3b9d9bbb75d370946c3dfe1d2746fd712054a27ecf481160e5743598c` and score arrays `d987efec49e5f20d457eb5ec28d49c2a4cb374fcec71ba1c1fa5f7c9771c5e92` are retained privately.

| F04–09 | Observed | Issued | Matched | CSI |
|---|---:|---:|---:|---:|
| 2025 development, control | 1,089 | 931 | 274 | .15693 |
| 2025 slab | 1,089 | 895 | 260 | .15081 |
| 2026 v2a and v2b, control | 2,781 | 1,651 | 525 | .13437 |
| 2026 slab | 2,781 | 1,584 | 498 | .12878 |
| 2026 tracker alone | 2,781 | 679 | 321 | .10226 |

**Reject this adjustment.** The 2026 CSI change was −.00559 with a paired weather-week interval of [−.00995, −.00169]. FSS20 fell .50513 → .50312. In just six of 1,979 later patches did the peak disturbance exceed the 1.92 m/s needed to move a center half a pixel in 780 seconds. Most changes were weakening. The light tracked recovery increased FSS20 to .52656 without improving the 35 dBZ match count. The tracker alone gave .52590 FSS20. Preserve this simple control.

## Independent scorecard

[Full aggregate results](fart-radar-benchmark-20261227.json) SHA-256 `4ee64f1db0dd3e1498b25ee5cde4df5f86927419afbf365badcfa840d33968a0`. FART forecast and decision hashes are mandatory before [exporting](../scripts/fart_scorecard/cases.py) into a sibling verification directory on the M5, `~/plains-m5/research/fart-scorecard-20261227`. Only that workflow reads HRRR. [Archive comparison](../scripts/fart_scorecard/offline.py) reads just the composite REF field by range, verifies GRIB time, field and geometry and samples the nearest HRRR cell at each common FART center. [Paired totals](../scripts/fart_scorecard/summary.py) use 8,000 weather-week draws. Retain aggregate results for benchmarking. No HRRR forecast, feature, error map, label or weight enters FART. Both models are scored against measured radar. No condition or threshold was selected from HRRR output.

All 1,090 scheduled issue/lead combinations were scored. The 517 short combinations supplied 1,979 pairs. The 573 longer combinations supplied 4,472 of the 13,500 late pairs. There were 9,028 unscheduled matches, consistent with the [HRRR product schedule](https://www.nco.ncep.noaa.gov/pmb/products/hrrr/). Other than that schedule filter, all measured cells matched. The early and late reconstructions differ. Rows cover different weather and some share valid times. The individual F06 row is included in F04–09.

| Hours | Matched maps | Observed cores | FART hits | HRRR hits | FART FSS20 | HRRR FSS20 | 95% interval for HRRR minus FART FSS20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F04–09 | 1,324 | 2,781 | 525 | 841 | .5051 | .6104 | [.0503, .1560] |
| F06 | 217 | 457 | 93 | 133 | .4718 | .6143 | [−.0131, .2927] |
| F10–12 | 655 | 1,228 | 245 | 315 | .4666 | .5529 | [−.0337, .1855] |
| F13–18 | 1,606 | 3,409 | 282 | 985 | .3583 | .5348 | [.1196, .2265] |
| F19–35 | 1,661 | 4,224 | 159 | 1,202 | .2439 | .4795 | [.1442, .3296] |
| F36–48 | 1,205 | 2,573 | 42 | 599 | .1165 | .3978 | [.1728, .3582] |

The FART late replay generated only 241 cores at F36–48, which sets a low ceiling even under perfect motion. Improving the supply and location of new cells is essential. The F06 confidence interval for coverage is broad. Do not infer a universal forecast-hour breakpoint. There is no corresponding F49–60 benchmark here. [NOAA's description](https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/hrrr.php) and [radar initialization notes](https://rapidrefresh.noaa.gov/hrrr/) give background on why this comparison is demanding.

## Forecast locked for an additional placement check

[Method and forecast fingerprint](fart-cell-plan-20261227.json). The M1 exported 27 issue-time radar, motion, IR and water-vapor quantities from the archived predictors. The M5 projected FART atmospheric columns and calculated convergence, moisture flux and the outflow response. Three-by-three pooling of 3 km grid cells yields 9 km context. The small convolutional networks predict 20 and 35 dBZ coverage and the chance of a 35 dBZ core within 21 km. Four 2025 month groups, with a 48-hour buffer, and two seeds per group. Never use verification coverage as a predictor. The 2025 data contained 1,101 patches. Masks apply to the loss and scores.

| Inputs | Validation MSE for 20 dBZ | 35 dBZ | Nearby core |
|---|---:|---:|---:|
| Forecast images | .025090 | .004976 | .023850 |
| Plus FART environment | .024284 | .004787 | .022576 |
| Plus launch history | .024396 | .004764 | .022591 |
| Plus explicit outflow | .024379 | .004792 | .022690 |

The first 13 policies and second 16 policies were screened on 2025 predictions withheld by month. M5 `patches/fit` receipt `5c4a446062e8660a9f891bc5370c1f153d91f9d22eedad20aa9cbd2e1c9d24f5`. Development reports `b339aeffd078a64b3e158c39e690f59c5d352fc2b368adf6fd4e5b09392fbb45` and `3cd720b32559fc457a7fea9390dac98b632035af0732be77071c6f58d9ef0dce`. Aggressive growth raised the fraction of false cores. The selected `history-soft` gave 283 hits versus 274, core CSI .1615 versus .1569, false-core share .7008 versus .7057. FSS20 improved .5055 → .5296. FSS35 fell .3048 → .3013. The core CSI change interval [−.0139,.0234] includes losses. This is a tentative candidate. Give it one further check. Its intensity changes cannot create new echoes outside the existing light-recovery footprint.

The M5 sealed 1,476 v1 and 1,740 check forecasts before a separate radar join. One duplicated valid radar time is omitted, retaining 3,215. No identical site/valid time from the earlier v2a/v2b exercise or the long-lead reserved schedule occurs here. Other research has used 2026 weather, including these archives. This is a retrospective cross-check. All three alternative feature combinations are explanatory only. Criteria in the registration apply even if an alternative looks better. No release without movement, runtime and national checks.

The commands in order are modules under `scripts.fart_analysis`. Use `cell_data`, `cell_issue`, `cell_score` on the initial cases. On M1 run `cell_history` on development, v1 and check. Recreate the extra archived sharpener and weather inputs using the same seed 2574, then run `cell_extra` and `cell_inputs` with each verified archive. Use `cell_net`, `cell_screen` and `cell_balance` on development. `cell_freeze` seals the extra forecasts. Only after sealing use `scripts.fart_moisture.tracked_labels` on M1 with each archived forecast receipt. Transfer only the label directories to `cell-test/early`. `cell_review` consumes the fixed forecast hash and label hashes. The initial synthetic assertion around 20 dBZ used a value just below 20 that rounded to 20. Re-run it with the archived hundredth-dBZ precision. Forecast code was unchanged.

## Additional storm placement check

[Selected results from the locked test](fart-cell-result-20261227.json) include the archived method, label hashes and decision. Registration was committed in `acb1178`. The full M5 and Vibe report at `analysis-20261227/cell-test/early/placement/report.json` hashes to `94dc8def7f2f042f4e007cb3b4ec904c2963b1e5d31314908e486c2e1a4bc7b0`. Retain the paired totals in `scores.npz`. Count one-to-one matches of local maxima of at least 35 dBZ within 24 km, unless the row specifies a tighter radius.

| Sample | Maps | Observed cores | Issued, public → selected | Matches, public → selected | CSI, public → selected |
|---|---:|---:|---:|---:|---:|
| F04–09, v1 | 987 | 2,197 | 1,154 → 1,145 | 438 → 478 | .15036 → .16690 |
| F04–09, check | 1,173 | 2,231 | 1,271 → 1,271 | 372 → 415 | .11885 → .13443 |
| F04–09, combined | 2,160 | 4,428 | 2,425 → 2,416 | 810 → 893 | .13404 → .15006 |
| Same, 12 km match | 2,160 | 4,428 | 2,425 → 2,416 | 394 → 457 | .06100 → .07155 |
| F06 alone | 360 | 879 | 611 → 588 | 238 → 270 | .19010 → .22556 |
| F10–12 | 1,055 | 2,176 | 1,495 → 1,316 | 360 → 341 | .10873 → .10822 |

For the combined F04–09 sample the 95% paired weather-week interval on the CSI change was [.00664, .02533]. The share of false cores fell by 3.56 percentage points. For 20 dBZ the 33 km FSS increased .45498 → .47947, change +.02449 [.01358,.03579]. Detection increased 2.59 points. The fraction of forecast cells that were false dropped 4.66 points and there were 5.226 fewer false echoes per 1,000 clear cells. FSS35 gained .07212. All registered checks for **further testing** passed.

The light-recovery control alone achieved .47467 FSS20. The extra increase from the learned method was .00480 [−.00025,.01047]. The simpler environment network had more matching cores than the history network in the same comparison. The test provides no grounds to select it retrospectively. The explicit gust response also failed to add convincing value. No method was substituted after inspection. This test uses different cases from the HRRR comparison above.

**Hold the public release.** F10–12 lost matches. The sample does not establish national motion, clean decay across consecutive scans, or treatment of the F09/F10 and F12/F13 transitions. Capture complete issue-time inputs and hourly consecutive site sequences for a new evaluation. Do not use the F10–12 outcomes to choose a new transition and then call those same outcomes independent. The 13–60 hour [upstream physics experiment](fart-moist-precursor-20261227.md) is separate.

## Three-way comparison on the additional storm sample

**27 December, after locking the FART decision.** Compare the public replay, the preselected history-soft candidate and HRRR on the **same** 3,215 site and valid-time pairs, 515 issue/lead combinations, 106 sites and 50 verification weeks. All original measured cells were retained. Use the nearest HRRR grid center, matching initialization and valid time, and Level II as the verification target. Each peak at 35 dBZ can match one other peak within 24 km. Higher 33 km fractions skill at 20 dBZ is better. [Full scores with paired intervals](fart-placement-benchmark-20261227.json).

| Hours | Maps | Observed cores | Matches, public / history / HRRR | FSS20, public / history / HRRR |
|---|---:|---:|---|---|
| F04–09 | 2,160 | 4,428 | 810 / 893 / 1,319 | .4550 / .4795 / .5879 |
| F06 alone | 360 | 879 | 238 / 270 / 254 | .5042 / .5483 / .5977 |
| F10–12 | 1,055 | 2,176 | 360 / 341 / 618 | .4202 / .4350 / .6264 |
| F04–12 | 3,215 | 6,604 | 1,170 / 1,234 / 1,937 | .4435 / .4653 / .6014 |

The F06 subset is already included in F04–09. On F04–09 HRRR issued 3,224 cores compared with 2,416 for history-soft. Its advantage in core critical success index was .0582 with a 95% paired week interval [.0240, .0902]. Its 20 dBZ FSS advantage was .1085 [.0653, .1476]. The single-hour reversal in core hits is inconclusive. At F06 the CSI difference interval [−.0821, .0515] includes both outcomes. Do not claim parity or extrapolate to F13–60. Only additional verification of history-soft was authorized by its original criteria.

The [isolated comparison](../scripts/fart_scorecard/placement.py) exports fixed FART and radar cases after the decision. Run on the M5 from the same research environment. Set `B` to the sibling directory `~/plains-m5/research/fart-scorecard-20261227/placement-v2` and `J` to the FART analysis root.

```bash
"$P" -m scripts.fart_scorecard.placement "$B" --export "$J"
"$P" -m scripts.fart_scorecard.placement "$B" --compare a39653b792aad0115ae2a63c68f7c375627c61344bc69c7ce14c8fec01427ee3
```

The initial comparison stopped because switching the reference forecast changed the recovery counts. Version 2 computes all three scores using the same r29 reference and measured mask. The completed report SHA-256 is `479664bc960bd594a00a024044ed40df2553b18bb9f240763c7bf63f4ef32121`. The only data returned to the project are aggregate scores and audit identifiers. HRRR has no role in feature generation, fitting, weights, selection or verification truth.
