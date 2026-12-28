# Initiation, regional coverage, timing and terrain

**28 December 2026 · Private plan registered before the new comparisons.** Continue from [storm look-alikes](fart-lookalikes-20261228.md) and [forecast choices](fart-storm-decisions-20261228.md). Preserve r29a and the matched fixed three-head candidate as separate references. Use only primary measurements, geography and calculations from the same FART issue. Keep outside forecast products away from fitting, calibration and selection. No public change from registering or running these experiments.

## Acceptance

Use the [release gates](fart-echo-lifetime-20261227.md#release-criteria), including +.010 F36–60 FSS at 20 dBZ on 33 km neighborhoods with the lower paired 95% bound above zero, higher equal-count FSS, detection and CSI, false share flat or lower, and at most 3 extra false cells per 1,000 radar-clear. Report 99 km too. A wet-cell count constrains coverage. It cannot guarantee the observed false count, especially when the location is wrong. Check both at common times and places. Keep F13–15, protect earlier scores and intense returns, check 5 dBZ and one- and two-hour clearing and retention. Compare all results with the geography and volume mask fixed between competing forecasts. For repeated radar volumes, resample by valid week. No live use from calibration, a handpicked example, an early subset, or a 2025 development result. Keep the independent 2026 reserve closed until a single tested forecast is fixed. National replay and delivery checks are also required.

## Four experiments in order

1. **6 km columns before the drawing step.** Finish the 12 launches for 2024 and remaining 12 of 24 for 2025 with the existing national physics and clocks. Compare the original [15 km center interpolation](../scripts/fart_analysis/moist_delivery.py) with the full 6 km footprints contributing to each 15 km box, including peak, area-weighted 90th percentile and fraction over a fixed threshold. Include moisture convergence, lifting, instability and saturation. Retain the original point arm and an arm with no added physics. Keep model size, parent guidance, wind, generator and innovations fixed. Test a dedicated head for newly supported rain where r29a would have suppressed initiation. Train with *both* observed rain and clear examples in these regions. Report above- and below-envelope results separately. The 69.9% figure comes from an earlier sample and must be remeasured here. Twelve launch dates are a small training set even if many pixels are available.
2. **Amounts and placement.** Fit regional coverage and calibrate on a different year. A ranking head should know both within-region and larger patterns. Optimize masked neighborhood agreement at 33 and 99 km alongside a same-hour within-region ranking loss. Allocate a restricted amount at high rankings. Quantify location independently by fixing the total wet area. Check finite-grid boundaries and false coverage by lead as well as pooled. Never use measured masks, radar availability or observed storm area to allocate forecast cells.
3. **Transition targets.** Use wind from the same forecast to transport earlier forecast echoes. Condition on lead to distinguish F04–12 from F36–60. Supervise persistence, clearing and new growth with previous and current radar as *targets only*. Compare with no transport and with weather-only guidance. The ongoing 2,835 three-hour sequences are 2025 development, so use separate [training scans](../scripts/fart_unified/transition_archive.py). The calendar fixes 24,513 forecast sequences ending at F04–60 in 2020–24 with 19,588 additional site-hours, 3,008 / 4,116 / 4,129 / 4,139 / 4,196 by year. Freeze the missing-measurement inventory explicitly. Do not infer clear air from missing returns.
4. **Terrain and broader context.** The shared network already has mean local solar sine and cosine and three spatial scales. Ablate flow projected onto the terrain gradient, gradient magnitude, and their interaction with time. Compare aligned and spatially displaced forcing with the same physics and weather. Test wider context where the fine-scale placement decision actually occurs. Hold lead, confidence, seed, denominator and data volume fixed.

## Assignment and evidence

Use the private `$J` on each host from the [storm study](fart-storm-network-20261228.md#evidence-and-locations). On the M5, the full 2024 calendar uses `scripts.fart_storm.physics extra` and 2025 positions 21–24 use `scripts.fart_storm.portion` under tag `m5-native-fit`. The M1 uses the original `physics fit --limit 20` command with existing files revalidated. The needed positions are 7–10 and 17–20. Positions 11–16 were already complete, following a seeded permutation. The first call on M1 lacked two import dependencies for the optional portion runner. The standard solver supports the required range and resumed with checks of the earlier files. Do not count previously completed launches twice.

- 2024 national schedule `37cccd0aa9040e532a9dee7f3864bd8fec10d3e0f2bb8f6ac47b5f68dffd4280`.
- 2025 national schedule `571529bfbbb4899fe9cfc303d056b303b63f72ff802884ec194b4f9d1b710bb3`.
- 2020–24 radar plan `e5789fbdd035797a057e38b9da8473d50c902e014a17cdddacb705fbc504b948` under `$J/unified/transition-training`. Weather inputs and post-issue training labels are stored separately.

## Initiation design and checks at 04:53 UTC

On the 24-launch 2025 calendar, the 4,088 measured late frames contain 1,653,137 observed 20 dBZ cells. Of 1,561,250 missed by r29a, 1,068,130 (68.4%) are in the area where r29a gave no support. There are also 24,486,765 clear cells in that area. A blanket relaxation would face roughly 23 clear examples for every wet one. The ratio differs from the 69.9% on the earlier calendar. The [numeric report](fart-echo-choices-20261228.json) includes the measured totals under `fit.adjustments.maps.late.weather_support`.

The [sampler](../scripts/fart_unified/patches.py) computes exact intersections of 6 km source columns with the original 15 km boxes, anchored at national 3 km indices 2, 7, 12 and so on. Both interpolation and area sampling return to the 12 km matched network grid. Inputs are low-level moisture convergence, hourly peak lift, plume energy, the lesser of low and mid-layer mean relative humidity, and decreasing vertical potential-temperature contrast. Each has mean, peak, area-weighted 90th percentile and fraction above threshold. Thresholds are .20 g/kg per hour, .05 m/s, 100 J/kg, .75 and −14 K respectively. The last variable is the negative of the temperature contrast, so this corresponds to a contrast below 14 K. The last two are proxies for depth of saturation and weak stability. The network also sees the change over two hours. There is no extrapolated underground layer.

The point arm repeats its interpolated value across the first three statistics and supplies a binary exceedance. The mean arm does the same with the overlap mean. Both match the width of the tail statistics. In 12 existing development launches, 1,940,736 of 5,505,024 local column positions contribute directly to a point evaluation, compared with all 5,505,024 for the overlap version. These counts repeat nearby places and times. They are geometry checks only. A synthetic tracer test initially included an outside neighbor sampling a shared boundary point. The corrected test includes all sampling sites and independently reproduces OpenCV’s original kernel.

The [new support head](../scripts/fart_unified/formation.py) is a small residual network with a 36 km local receptive field. The [fit](../scripts/fart_unified/formation_fit.py) has 12 monthly 2024 launches, split by month into four folds. For each of three seeds and four inputs (no new physics, center, mean, tails), train on nine months and select the checkpoint on three. Use the latter fold for 2024 calibration. Selection includes epoch zero and stops after three epochs without improvement. Even the original parent has seen 2024 in model selection. Do not call these clean test results. Use the full ensemble of each arm on the [2025 map comparison](../scripts/fart_unified/formation_maps.py). Rotate the complete native history in a fifth arm. In the training loss use 60% for dry-envelope occurrence, 25% for initiation after a measured clear hour and 15% for overall occurrence. No later radar goes into the model input. No onset is recorded across triplet boundaries or missing observations.

For drawing, accept half the change in 20 dBZ chance weighted by the fraction of forecast area with zero support in the corresponding 12 km cell. Keep the probability between the original 5 and 35 dBZ probabilities. Use that new probability before sampling. Keep the same wind, moving noise, generator, protection of F13–15 and intense cores, and fixed posterior policy across all arms. Require the reference masks and matched control to agree exactly on the first launch before the comparison proceeds. On the first 336-map preflight at issue 486166, the M5 reproduced the parent exactly. The untrained neural path preserved the prior within 4.5e−8 on all five arms. [Dry-area scoring](../scripts/fart_unified/formation_score.py) is a separate post-forecast step. No 2025 labels enter training.

At 04:53 the first 611 relevant Vibe tests passed with the pre-existing NumPy import warning and all eight new M5 tests passed. The training radar reader encountered a missing MSG5 fixed-angle metadata warning. The column reconstruction uses the measured elevation angles on individual rays, validates the time, position and measured footprint and requires multiple tilts. Retain missing coverage as missing. The M5's secondary 2025 portion was paused at 04:49:19 and resumed at 04:52:26 for a throughput check. Running a single solver shortened the 6-hour interval from 274 to 154 s with other work active. Two together still delivered higher aggregate throughput in this brief comparison. M1 completed position 7 in 1,003.5 s while the M5 was training. No release changes.

## Recent radar and the regional comparison at 05:05 UTC

We gave the parent network recent radar observations at all leads. [The paired contest](../scripts/fart_unified/contest.py) uses the same locations and valid times for each challenger. Lower probability error is better. In $J/unified/contests/fullvs the order is preliminary, full and matched. Read the late rows in `scores.36-60.p20`. The 2024 sample improved, but the 2025 changes relative to preliminary were small and neither interval excluded zero.

| F36–60 Brier error at 20 dBZ | Preliminary | Full radar | Matched |
|---|---:|---:|---:|
| 12 calibration starts in 2024 | .041830 | .041641 | .041754 |
| 24 development starts in 2025 | .050568 | .050617 | .050414 |
| Daily development endpoints in 2025 | .035380 | .035465 | .035483 |

On the 24 starts, **hold full radar**. Before the final coverage rule the FSS gain was .03402 with 6.485 extra false cells per 1,000. With the same fixed rule, 33 km FSS rose from .13764 to .15868, change +.02105 [+.0107, +.0338]. The change in equal-area skill was +.000132 [−.001472, +.001684]. The false rate went from 13.71403 to 16.73316 per 1,000 clear, **+3.01912** [1.62383, 4.57851]. It failed the cap even though 15 other checks passed. The share of forecast cells that were false fell just .013 percentage points. One-hour lingering rose .968 points and two-hour lingering rose .880. Use the 2,835 three-hour cases to see whether these margins transfer. Leave the cap as specified.

On both M5 and Vibe the full forecast reports are in `$J/unified/models/full/fit/{tendency-observed-3-trend,allocation-observed-3-fixed}/report.json`. Training receipt `4e75ddd847c7ccdf9b8a01176e130a403c96c476b20db16516522d636280fc89`, fixed map receipt `31443889a7295d86726fe6c1499f01f4f9d7aac6b31df4414182491076303bd6`, fixed comparison `640a15c33bbb0cffabf517c004ad16efe924015730aacb152928855c94b09b63`. Full timing forecasts were frozen as `e2741a7b785e1e2a25b287ac392e3070f799ffafe7c8b71f550d7f8d05da77f4` before scoring.

### Regional coverage protocol

The [two heads](../scripts/fart_unified/region_model.py) start with the matched 20 dBZ probability and its area-weighted mean over 96 km squares. Predict a location score per 12 km cell and the wet fraction per 96 km square. Fit on 13,257 excluded-year forecasts from 2020–23. Choose the checkpoint on 1,819 forecasts valid in January–June 2024, then skip through 3 July and calibrate logits on 1,753 later forecasts with a separate temperature and offset by lead band and output. This year has contributed to parent selection. All 2024 results count as calibration.

[Training](../scripts/fart_unified/region_fit.py) uses three seeds and the same 12-epoch ceiling. Epoch zero is eligible. Stop after three epochs without improvement. Validation weights F36–60 at 70%, and F13–35 at 30%. The ordinary binary loss and adding only same-hour within-square pairs both picked the unchanged forecast in all three fits. Adding differentiable fractions scores at 33 and 99 km picked epochs 8, 7 and 4. For efficiency, training samples every fourth center on the actual 3 km grid. Verification uses all eligible centers. M5 and CPU agreed on objective values and output gradients on the same synthetic inputs. The first training receipt is `0f7a2eed025546ca3a601e00237ddaece1a4b08d197c38777bf553f8f93c685d`.

[Terrain](../scripts/fart_unified/orography.py) uses continental elevations averaged to the same grid, a one-cell halo, local east and north derivatives, and local solar phase. Use mph for 10 m wind, knots aloft and convert each to m/s. Where 850 hPa is below ground, use the valid surface wind. The rotated control reverses valid gradient locations before using the same winds and solar time. The wider network uses dilations 1, 2 and 3 for a 156 km span, compared with 84 km in the local network.

On 2024 forecasts, cells with calibrated area chances under 4% accounted for 120,927 of 672,778 observed wet cells and had almost no echoes. In the small highest bin, above 40%, matched drew 612 wet cells per 1,000 against 159 measured across 20,734 cells. Avoid issuing a full area quota based on the raw chance. Test a gated, shrunken fraction and placement with the same 96 km cell count. Keep the 5 dBZ footprint and all intense cores from the matched parent. The separate 6 km support experiment can open the dry area. Assess the location and amount effects separately and test any discontinuity along the quota boundaries.

## First full timing comparison at 05:08 UTC

The [timing score](../scripts/fart_unified/trio_score.py) covers 357 starts, 2,835 three-hour sequences and 8,487 usable maps of 8,505 forecast frames. It recovered 3,421 of 3,430 required additional site-hours. Keep absent measurements missing. In the late band the study has 4,840 measured maps across 106 sites and 51 weeks. Repeated frames and starts are correlated. Intervals use paired weeks. A sensitivity check excludes valid weather near the 24 established starts, leaving 2,334 late frames across 43 weeks.

| F36–60 comparison with replayed r29a | Change in FSS | Change at equal area | Extra false per 1,000 clear | Increase in lingering 1 h / 2 h in percentage points |
|---|---:|---:|---:|---:|
| Matched fixed, all | +.02515 | +.00398 | +.769 | +.055 / +.331 |
| Matched fixed, separated | +.03501 | +.00543 | +1.118 | +1.007 / +2.942 |
| Full radar, all | +.03612 | +.00572 | +1.868 | +.573 / +1.018 |
| Full radar, separated | +.04558 | +.00615 | +2.086 | +1.373 / +3.126 |

Matched fixed passed the 16 automated checks on all sequences. The paired intervals were [+.01147, +.04240] on neighborhood skill and [+.00206, +.00652] at equal area. Exact late detection rose from 4.37% to 5.45%. Full radar scored higher in this set, including 6.05% detection, though it missed the two-hour gate. Both left excessive echoes behind in the separated sample. The previous 24 starts also showed conflicting placement or false coverage. **Hold both.** Keep these forecasts as controls for the transition work. The first decision is to improve clearing without eliminating continuing rain.

- Additional [radar retrieval](../scripts/fart_unified/trio.py) receipt `2c089a50a16f8518a29a5eba915b8a34b693f193c7808c30e1206327541d701c`.
- Matched [maps](../scripts/fart_unified/trio_maps.py) `cd06b1ac0149363a977832b2f7f78e9e37d71d53d3be01b296d820b7ca9082df`, timing report `a889db9b7251e6e3994822632091092afbb0d9ae80bc21afd2090d136e44bce0`.
- Full timing report `0312b746da9eaff9b569719734b430b9aac2a5e088d202f38c8d47142498b09e`. Both Vibe and M5 retain `$J/unified/models/{pairs-matched,full}/triplets/timing/report.json`.

### Regional implementation checks

The [regional forecaster](../scripts/fart_unified/region_preds.py) uses the true three-member identity ensemble for both unchanged arms. It verifies zero output weights and the same calibration. A first preflight stopped because the raw logits and a probability-to-logit round trip changed fitted calibration coefficients by up to .00000052. Keeping the actual ensemble path resolved the mismatch. A unit test initially encoded −15 knots without subtracting the eight-knot training offset. After correcting that fixture, all 11 [new tests](../tests/test_plains_storm_region.py) passed on the M5 and all 622 related tests passed on Vibe with the prior NumPy warning. The wider/terrain training receipt is `cd55e300d810a9a60903d6166914719fc6413e2c9136f76554dde29708afa8ed`.

The [allocator](../scripts/fart_unified/regional.py) sorts the 3 km values from 5 up to 35 dBZ in each 96 km square by local dBZ plus a log odds contribution of up to four dBZ per unit. The equal-count arm preserves the entire distribution exactly. In the amount arms, the expected fraction ramps smoothly from zero at 5.5% probability to the full forecast fraction at 15%. Accept 40% of its difference from matched, or 80% in the broad stress test. Limit net growth to 1.5 per 1,000 geographic cells above matched across each 384 km tile. Count intense cores first. A 6 h ramp protects F13–15. The [map writer](../scripts/fart_unified/region_maps.py) stores each issued field before measurement.

Calibrated count adjustment added 2.287 and 2.746 wet/dry changes per 1,000 adjacent cells at 96 km square edges above the rates one pixel inside and outside, in late 2024 calibration and late 2025 development respectively. The corresponding discrepancies for the unchanged parent were −.002 and −.020. Broad adjustment raised them to 4.835 and 5.907. The equal-count ranking arm gave .079 and .073. Avoid straight regional cutoffs. Test overlapping support and smooth adjustments.

## Decision on regional counts and terrain at 05:18 UTC

The table uses the 24 launch comparison. Equal-count ranking keeps the wet count and intensity distribution of the **matched** forecast in every 96 km square. The equal-area score in the table independently compares each issued field with r29a at a common wet count over the measured footprint. A higher FSS is better. Clearance and retention changes are in percentage points.

| F36–60 | Δ FSS 33 km | Δ equal-area FSS | Extra false per 1,000 clear | Δ lingering 1 h | Δ retained 1 h |
|---|---:|---:|---:|---:|---:|
| Calibrated identity with counts | +.00848 | +.00585 | −.140 | −4.94 | −4.19 |
| Same counts, rank only | +.01336 | −.00060 | +1.083 | +.23 | +.65 |
| Adjust counts alone | +.00816 | +.00532 | −.176 | −5.02 | −4.51 |
| Counts and 33 / 99 km ranking | +.00834 | +.00559 | −.170 | −4.98 | −4.31 |
| Double the count change | −.00193 | +.00788 | −1.749 | −7.21 | −7.56 |
| Wider network | +.00844 | +.00562 | −.151 | −4.95 | −4.28 |
| Upslope | +.00798 | +.00546 | −.185 | −5.01 | −4.33 |
| Upslope displaced | +.00800 | +.00551 | −.184 | −5.05 | −4.33 |
| Wider and upslope | +.00843 | +.00574 | −.162 | −5.02 | −4.25 |
| Wider and displaced | +.00844 | +.00580 | −.159 | −4.98 | −4.25 |

**Reject the hard count adjustment.** It raised equal-area FSS, but it clears supported rain and leaves square boundaries. The aligned terrain did not beat displaced terrain in the 24 starts. Increasing context had small effects. On the 12 calibration starts rank-only cleared all checks, then missed the equal-area test on the 24 starts. On the 2,835 daily triplets it improved FSS by .02587 with .768 extra false cells per 1,000 and improved equal area by .00446. When cases near the 24 launches were excluded it still increased two-hour lingering by 3.10 points. Counts plus ranking improved .02280 on the same daily triplets, with .162 extra false and .01331 higher equal-area FSS, but lost 3.14 points of retention. Neither can ship.

- The reduced reports live on Vibe and M5 under `$J/unified/models/regional/{extra,fit}/quota-*/report.json` and `$J/unified/models/pairs-matched/triplets/quota-{equal,scale}/timing/report.json`. M5 retains the corresponding probability and map files. For the two triplet results the hashes are `8e20fafb9bb2c6bb2d93201a802b459e3adc5a7a63d9a9587bf6e47be3a1fe8b` and `f443aa9d30c0f2637321cc2c70c720c19ec9f0b77bed98f359c6b763abe01d2d`.
- M5 map inputs, in calibration, 24-start and triplet order, have receipts `d747d90b535422c6c8200fe49000f547e1c21f8c65cb8c4ebfe3ab3835cf2b2f`, `6fde3ba9e94cc7fda9519c8bb9edd99c07881d1624e344cc2dd6d0bea4102c71` and `f4d8aa2e1538b22853c110e5a16bfb20122b02eb6bced69db25752d191a00414`.
- At 05:13, removed 212 duplicate M5 research cache files totaling 7,634,445,839 bytes after matching every SHA-256 and file size on the M1 and rechecking M5 content. To restore the old context experiments, copy only the listed `context/dev/*.npz` and `context/train/*.npz` from the M1 research `results` directory to the equivalent M5 directory. Both machines and Vibe have the original lists under `$J/unified/cache-check/context-{dev,train}.json`. The V1 station caches differed and were left intact. Mac free space was still 31 GiB immediately after removing duplicates. There were 19 purgeable OS snapshots. Leave those alone and use measured free space. No public retention changes.

## Overlapping regions at 05:33 UTC

Use [moving 99 km neighborhoods](../scripts/fart_unified/overlap.py) and four iterations to smoothly vary the strength of existing echoes within 5–35 dBZ. Start from either the matched network or the all-lead launch radar network. The amount target is a fraction of the distance from the original wet count to the calibrated coverage forecast. The placement term uses local departures in forecast log odds. A zero amount target discourages count changes but **does not guarantee an unchanged count**. In the 12 calibration starts the excess rate of wet/dry transitions at the old grid edges fell below .04 per 1,000 cells. Two of ten arms cleared the 2024 checks, both using placement alone. Retain one weak count adjustment as a negative control.

| 2025 F36–60, change from r29a | 33 km FSS | Equal-area FSS | False per 1,000 clear | Lingering 1 / 2 h, pp | Retained 1 / 2 h, pp |
|---|---:|---:|---:|---:|---:|
| 24 starts, matched, placement | +.01324 | −.00040 | +1.039 | +.01 / +.04 | +.34 / +.33 |
| 24 starts, full, placement | +.02103 | +.00041 | +2.980 | +.97 / +.88 | +1.11 / +1.03 |
| 24 starts, full, 12% amount | +.01870 | +.00330 | +2.242 | −1.55 / −.29 | −1.37 / +.04 |
| Daily triplets, matched, placement | +.02510 | +.00431 | +.754 | +.02 / +.29 | +1.39 / +.81 |
| Daily triplets, full, placement | +.03611 | +.00599 | +1.853 | +.49 / +.96 | +2.37 / +1.72 |
| Daily triplets, full, 12% amount | +.03442 | +.01064 | +1.488 | −2.21 / −1.38 | −.39 / +.81 |
| Separated triplets, full, placement | +.04571 | +.00657 | +2.073 | +1.36 / +3.03 | +3.93 / +3.21 |
| Separated triplets, full, 12% amount | +.04419 | +.00953 | +1.799 | −1.11 / +1.41 | +1.26 / +2.50 |

**First placement result to clear both main 2025 reports in this series.** The full-radar placement version passed 16 checks on each. Its late 24-start FSS gain has a paired 95% interval of +.0107 to +.0338. Its equal-area improvement and headroom for false alarms are small. On the daily triplets over three days away from the 24 starts, the two-hour lingering problem persists. This additional sensitivity check matters for the trailing rain the owner reported. The separated sample overlaps the triplet total. These remain development comparisons. Preserve both starts and all triplets, including weaker outcomes.

The three [issued full-radar placement sets](../scripts/fart_unified/overlap_maps.py) have hashes `b61228fe7c1eb981758e42b1dee3251dd1c9e8e4abebe132343cbf4d1cc1e8f7`, `ca3236f19d58de83f826c69e504d0325cc37c1baf8b17d4545676395b25b3bef`, `92ae2fdfe6737b9ccf652c62707ea102d49dd4c3778a8f99053a2cac0302c284` in 2024, 24-start and triplet order. The [reader](../scripts/fart_unified/window_maps.py) checks the full-radar 12% controls too. Reports follow the earlier paths, with `moving-*` in place of `quota-*`.

**Next comparison.** A fixed control uses two-thirds full placement and one-third 12% adjustment in linear reflectivity. This was chosen because the 2024 retention changes were +1.00 and −1.87 points, respectively, after seeing the two 2025 endpoints too. It is exploratory. Keep this as a comparison for explicit transition learning. Avoid a sweep over intermediate weights.

## Forecast history and transition inputs

- [Long leads](../scripts/fart_unified/lagged.py) reconstruct the preceding two r29a forecasts from the matched launch and its own noise spinup, retaining the issued generator and valid-hour sequence. Before accepting the earlier forecasts compare the current weather and noise bit for bit against the archived inputs. Changing GPU batch composition produced small numerical differences on a pilot redraw, with the same 5, 20 and 35 dBZ classifications. Use the original saved r29a current map for scoring.
- [Early leads](../scripts/fart_unified/lagged_short.py) project two pre-issue radar scans forward to the earlier two leads and current endpoint. The simple motion projection is a diagnostic control. The operational F04–12 blend is more complex. Three of 7,648 training endpoints lacked eligible pairs and keep unknown codes. All 1,371 development endpoints had launch scans. Short training receipt `cc112c4a210b7f354ddcdf46ce7d647179933b9739ebd0b023aadcd488613542`, development `9b05481a3f6f7dba650b5c6ed4d28a6f102b9fc0b4038dd18066125574745d21`.
- [Forecast reader](../scripts/fart_unified/transition_inputs.py) and [motion](../scripts/fart_unified/transport.py) preserve unknown areas and distinguish static from transported echoes. Use terrain-screened east/north 700 and 500 hPa wind in knots and FART's local projection. Trace backward in 15-minute steps for one and two hours, holding the endpoint vector field fixed. Keep the native 3 km classifications with nearest-neighbor transport. Include the valid fraction in the 12 km summary. Do not borrow radar masks from verification. Training radar collection remains distinct from the forecasts.
- The first transport test expected nine combined counts. Seven exposures and three positive outcomes are correct. After separating those assertions, 11 tests passed on the M5 and 633 on Vibe with the existing NumPy binary compatibility warning. The [tests](../tests/test_plains_storm_transport.py) cover scan timing, forecast ordering, unknown radar, movement and map protections.

## Gentle coverage control at 05:45 UTC

The [fixed one-third correction](../scripts/fart_unified/window_maps.py) passed all main checks for the 12 calibration starts, 24 development starts and daily triplets. On the 24 starts, late 33 km FSS rose from .13764 to .15812. Equal-area skill improved .00134, detection by 1.15 percentage points, and false coverage by +2.779 per 1,000 clear. One-hour lingering and retention increased .35 / .28 points. Two-hour changes were +.56 / +.66 points. On the daily triplets, late FSS rose from .11756 to .15337. Equal-area skill improved .00741. False coverage increased 1.754 per 1,000. The separated subset still had **+2.68 points two-hour lingering**. This is the reference correction for comparison with the transition network. Keep testing before any promotion.

| Calendar | Sealed maps | Report |
|---|---|---|
| extra | `acc614a82baab704226e6037c59753aabaacbf9ee824d2516b1d897289908236` | `0ca77a1268b38a897a7d81494c9046c9ba6963e7c3c93ce22cfd1b19eee1dc66` |
| fit | `28f7992ccf41e3fb7dd38ea249cee631dca377ce658085cfca69a830d9947785` | `7787ded9ac287864a57781f2b11d6124459770d54ef4399ec3363fb5648410f4` |
| triplets | `5ca517e5473ffd862318738462c9266e5ff9a18665a274355748ac51d07b589d` | `9a4a760299e9b827c6393a53de42deb633c784d028fe808aa832d94eec2b8ae8` |

## Conditional echo forecast protocol at 05:52 UTC

- The [transition network](../scripts/fart_unified/transition_model.py) starts every arm as the same marginal estimate from the excluded-year three-part network. It estimates onset when a prior forecast is dry and survival when wet. One minus survival gives clearing. A 12 km cell has separate one- and two-hour estimates for fixed and wind-transported states. The 3 km product takes the branch for the actual **forecast** cell at its departure point. An unavailable prior keeps the marginal estimate. Use 25% marginal and 75% conditional, with two-thirds of the latter weight on one hour. With two flows split their weight equally. An ensemble averages three seeds.
- Compare weather alone, static, wind, both with no added lead embedding, both with the learned clock, and an ablation with winds reversed or prior states hidden. Continuous lead embeddings interpolate F04, 07, 10, 12, 15, 18, 24, 36, 48 and 60. Every arm retains the original lead feature. [Weather and forecast features](../scripts/fart_unified/transition_inputs.py) include 87 columns. The [additional training pass](../scripts/fart_unified/transition_data.py) adds label-only supervision of onset, survival and clearing at observed fixed and transported points and on previously confirmed r29a echoes. Those ten output channels have no direct path to [issued probabilities](../scripts/fart_unified/transition_forecast.py).
- [Fit](../scripts/fart_unified/transition_fit.py) on 19,280 endpoint examples in 2020–23, select a checkpoint including epoch zero on 2,601 early 2024 examples, and fit temperature and bias on another 2,584 from later 2024. Exclude 48 cases in the time buffer. Count repeated volumes once for coverage reporting. Within-run epoch selection emphasizes late hours. Its conditional loss is arm-specific. Do not rank arms by that loss. Use actual paired forecast reports.
- For [private maps](../scripts/fart_unified/transition_maps.py), begin with the gentle control. The main correction uses the calibrated change in log odds, 60% relative to the 99 km neighborhood and 40% absolute. Also test purely relative placement and the isolated conditional change. Bound corrections with a six-hour ramp after F15. Preserve all pixels at or above 35 dBZ, the full parent’s 5 dBZ footprint, and F13–15. Compare all on 2024, then use direct comparisons on the same 2025 calendars. Retain the one- and two-hour tests. Keep the 2026 reserve closed.
- At 05:50 Vibe verified all 240 r29a files and 15 companions again. The 644 related Vibe tests passed with the existing NumPy warning. The M1 passed all 11 [new checks](../tests/test_plains_storm_transition.py). A first synthetic test used one-third missing radar and left no windows meeting 90% coverage. Moving the missing region to one six-row band preserved that missing-data test and allowed optimization checks. With GPU fallback disabled, the M1 applied one synthetic update in all six arms. The initial CPU / MPS loss difference was below .00000002. This tests execution only.

### Recovery if the M5 sleeps

The M5 became unreachable at about 05:35 UTC, returned briefly at 05:44 and saved the full gentle-control triplet score. Check current processes and the last line of each log before retrying a large job. No Mac power setting was changed. During the interruption the M1 reproduced the training plan byte for byte and the full endpoint inventory `a63b107c2471bf3e0986def9898a9023864c12e962c40ac83d7e811c0e1fd974` of 27,003 cases on 9,795 distinct radar volumes. Only 24,513 at F04–60 enter this study. The M1 uses Py-ART 2.2.1 in the private `$J/unified/deps` directory. Its decoder SHA-256 matches Vibe. The vendor Python environment was left intact.

The M1 [reader](../scripts/fart_unified/transition_part.py) is collecting the zero-based half-open range [11000, 19588) of the ordered, frozen scan list in reverse. A low-priority single reader on Vibe is collecting [4500, 11000) in reverse with the same collector, under `$J/unified/transition-training/vibe_portion.py`. Only measured Level II outcomes are read. Import completed scans without overwriting other files, check file digests and site, time, scan and grid metadata, and use the original program to seal the final inventory. Missing scans remain missing. The M5 had reached 4,400 requested scans before its next interruption. New storage on Vibe for this reader was about 24 MiB at 05:52. The public service had six complete cycles and one in progress. Retention settings are unchanged.

## Local versus regional signal at 06:05 UTC

The [matched test](../scripts/fart_unified/patch_discrimination.py) first used positions 4, 10, 12 and 13, the four 2025 launches available with all required files on Vibe. That is an availability sample. Repeat on **all 24** when ready. Area under the ROC curve (AUC) here is the probability that a wet pixel gets a higher score than a clear one, with ties split evenly. Match within issue and hour, then repeat using only pairs from the same radar site. Count only pixels with both measured reflectivity and physical coverage. No fitted map or operational score comes from this diagnostic.

- Of 242,283 late observed ≥20 dBZ pixels, 175,297 (72.4%) had no r29a support in these four starts. In that dry area the region-wide AUC of point, mean, maximum and 90th-percentile moisture convergence was .5722, .5759, .5953 and .5865. At the same radar site the point and maximum both scored .4649. For measured onset after a clear hour in that area, the maximum scored .5845 vs .5598 across the region and .4864 vs .4784 within a site. These values describe the ordering of single variables. A difference from chance may also reflect season or forecast bias.
- The lesser of the low and middle humidity averages ranked the dry area best among the individual variables tested (.6979 by hour, .5840 within site). Its .75 exceedance indicator had AUC .5000 here. The humidity scale was checked in 16 available 2025 launches. In the 17,817,600 local late column samples across three endpoints, 142,339 exceeded .75 (0.80%). Both layer means are fractions. Retain the registered threshold and the continuous measures. These are overlapping samples.
- Four-launch report `$J/unified/forcing/fit/diagnostics/subset-4-10-12-13.json` has SHA-256 `cb0ec4a4d4d75c86af138b295b3cbac0a145061f738658cdd03babb1cb158674`. Check the new [short lead evaluation](../scripts/fart_unified/transition_short.py) separately. It scores all measured endpoints for probability and restricts the matched-area calculation to projected, observed cells. An unknown projection costs no wet budget.
- The centered forecast deserves extra caution despite its aggregate gains. In the 24 starts F24–35 and F48–60 had +3.606 and +3.444 false per 1,000 clear, respectively. F48–60 had +1.61 percentage points of two-hour lingering, and F36–47 had +.0016 false share. On separated daily triplets, two-hour lingering rose 2.68 points among 2,575 commonly predicted prior hits that cleared, about 69 cases. Paired week interval −.36 to +9.86 points. Using the same 2,676 prior r29a hits for both models gives +2.50 points, about 67 cases. Use both denominators and inspect lead bands. The interval includes zero.
- At 06:01 UTC the M5 briefly reconnected on AC with its lid closed. Its sleep log confirms clamshell sleep. No settings were changed. The first three M5 2025 launches and four of the new M1 launches had finished by then. The M1 and Vibe continued collecting disjoint records. Vibe passed 650 related tests with the prior NumPy warning, and all 17 [transition checks](../tests/test_plains_storm_transition.py) passed on the M1. A synthetic test first attempted to broadcast a length-three vector on the wrong axis. Explicit input axes resolved it.

## Training inventory and sensitivity at 06:15 UTC

The [training audit](../scripts/fart_unified/transition_audit.py) independently replayed the endpoint measurements on Vibe from the M1 copies. All 24,513 issue, lead and site examples had consistent measured states, including repeated appearances of the same target. There were 9,795 distinct site-hours. The 2020, 2021, 2022, 2023 and 2024 counts were 1,504, 2,058, 2,065, 2,070 and 2,098. The endpoint report `$J/unified/transition-training/audit/endpoints.json` has digest `35316936f773d18f7f31bfc4dd00aef487065b07ad805e61a30ca5da686467d6`. This checks current targets. The two earlier volume sets are still being collected. Validate each imported section with `python -m scripts.fart_unified.transition_audit "$J" --receipt "$section_digest" --section "$start" "$stop"`. Use the final full receipt without a section for checks of actual radar times, coordinates, fingerprints and unique three-volume transitions.

Before training, a review caught a flaw in the missing-history control. Suppressing wind transport still left the fixed-location forecast visible. The [reader](../scripts/fart_unified/transition_inputs.py) now masks both for the off control. Reversing winds still leaves the fixed state intact by design. No previous accuracy results were computed with that control. Vibe passed 655 related tests with its existing NumPy warning and the M1 passed the 22 targeted tests.

The [week sensitivity check](../scripts/fart_unified/timing_stability.py) rechecked the centered counts against all three signed reports. Among the separated late cases, 23 of 43 weeks had a common hit that actually cleared after two hours. Seven had more lingering pixels, six had fewer and ten tied. Leaving out **any one week** gives a change between +1.30 and +4.24 percentage points. This is a sensitivity range. Use the paired week interval reported above for uncertainty. On the original 24 launches the deletion range was +.36 to +.79 points, on all triplets −.07 to +.58 and on 2024 −1.05 to −.76. The original totals and all unfavorable weeks stay in the comparison.

| 2025 case with largest two-hour increases on separated dates | Common hits that cleared | Still forecast wet by r29a → centered | Correctly kept during observed rain, r29a → centered |
|---|---:|---:|---:|
| KLNX Sep 23 11 UTC, F39 | 37 | 0 → 36 | 0 → 2 of 2 |
| KTWX Aug 10 10 UTC, F38 | 148 | 20 → 48 | 30 → 55 of 192 |
| KAKQ Dec 19 08 UTC, F36 | 121 | 17 → 30 | 63 → 110 of 481 |

Check these examples to understand failure modes, never to set a location or date rule. The 77 extra late stale classifications across the three sequences were partly offset by other dates. Pooled across the separated dates the count went from 783 to 852 of 2,575. The compact [reproducible count report](fart-centered-timing-20261228.json) is a copy of `$J/unified/timing-stability/centered.json`, SHA-256 `f7fe096e12d7a7ffaa4290eb31797e821f5be27ec4a6e7cb0fe96f99ad4ab396`.

## Echoes returning after a gap at 06:26 UTC

**A two-hour error can hide a one-hour dip below 20 dBZ.** This is a retrospective diagnosis of the centered candidate. It uses the [original late scores](#gentle-coverage-control-at-0545-utc), fixed positions and thresholds. The [new reader](../scripts/fart_unified/timing_paths.py) reproduces the original eligible totals and net changes. It then checks whether both forecasts still reached 20 dBZ in the middle hour. It excludes missing middle observations from the path counts and reports them separately. Every qualifying late common hit here had a measured middle hour.

| Late outcomes on prior common hits | False, wet all three hours | False, wet after one-hour gap | Correct, wet all three hours | Correct, wet after one-hour gap |
|---|---:|---:|---:|---:|
| [12 calibration starts](fart-echo-timing-20261228/extra.json) | 1,695 → 1,645 | 614 → 617 | 1,257 → 1,254 | 452 → 456 |
| [24 development starts](fart-echo-timing-20261228/fit.json) | 1,978 → 1,978 | 1,373 → 1,457 | 2,220 → 2,194 | 1,422 → 1,546 |
| [All daily triplets](fart-echo-timing-20261228/triplets.json) | 1,614 → 1,611 | 886 → 920 | 1,134 → 1,174 | 1,264 → 1,347 |
| [Separated daily triplets](fart-echo-timing-20261228/triplets.json) | 448 → 469 | 335 → 383 | 222 → 267 | 571 → 619 |

Each arrow goes from r29a to centered. False and correct refer to the **last** hour. These are cell counts within the common-hit transitions. The dip refers to the forecast and can also occur when real rain continues. Net changes can conceal different pixels crossing the threshold. On the 24 starts the after-gap category accounted for all 84 net extra stale pixels. On the separated dates it accounted for 48 of 69. Those same dates also gained 48 net retained pixels after a gap and 45 during continuous forecasts. Suppressing every return after a gap would also punish correct detections. Check both effects in the transition comparison. Do not assume a two-hour stale classification proves a storm physically stalled.

**Inspect the three largest increases.** The [plotting code](../scripts/fart_unified/timing_examples.py) reopens the signed 2025 forecasts and radar, recomputes the two-hour counts and outlines the identical set of affected pixels in each panel. These were selected by the size of the error. They illustrate the problem and do not measure typical performance. Gray denotes unavailable radar. Apply the same measurement footprint to all rows.

- [North Platte, Nebraska · KLNX](fart-echo-timing-20261228/lnx.png). Of the 36 additional false cells, radar had 36 → 33 → 0 at or above 20 dBZ. The live method replay had 36 → 0 → 0 and centered had 36 → 15 → 36. The final median of the candidate was 29.6 dBZ. The matched parent already produced all 36 late returns.
- [Topeka, Kansas · KTWX](fart-echo-timing-20261228/twx.png). Among the 28 additional false cells, radar had 28 → 26 → 0, r29a had 28 → 8 → 0 and centered had 28 → 12 → 28. The final measured median was 17 dBZ.
- [Virginia · KAKQ](fart-echo-timing-20261228/akq.png). Centered brought back 12 of 13 after a gap. Its final median in the extra false cells was only 21.1 dBZ.

**Correction to the preliminary native result.** With positions 1–17 now available, the apparent regional advantage of peak convergence has disappeared. F36–60 dry-area point / maximum AUC is .5211 / .5192 by hour and .4865 / .4891 by site. Humidity remains the strongest single signal (.6241 / .5451 for its point value). The overlapping four-start sample stays documented. The broader report has digest `88f7a718f7807c181687f5df8fbaa87cf7ee41b1cead8cc1524bab108b7ab778`. Still run all 24 launches and compare the trained alternatives before deciding on native inputs.

At 06:21 UTC the M5 lid reopened and its previous jobs resumed. The 12 calibration launches now have 1,248 prior forecast pairs, receipt `c089a84a1556eabaeec7a9ce1e2fb42b6b052a8734f927c43712b8e7de7b5c40`. The M1 continues physics and earlier scans. Vibe passed all 659 related checks. No release or service change.

## Paired-hour protocol at 06:33 UTC

The gap examples motivate an additional test within the transition experiment. Register it before training. Keep the six independent-lag controls above. At each 3 km point encode the previous two **forecast** states in chronological order as dry/dry, dry/wet, wet/dry or wet/wet, separately at fixed points and along FART wind trajectories. Use both forecasts together to identify a possible one-hour gap. Keep unavailable pairs marginal.

Compare the same network with two choices of training supervision. The direct control learns the endpoint from the forecast pair. The second model learns the distribution of the four **measured** histories conditional on weather and that forecast pair, and the endpoint probability in each possible history. At issue time sum across the four possibilities. No future observation selects a history. Give missing measured histories a separate bin, keeping their valid endpoints in the direct loss. Exclude unmeasured endpoints. Use the prior training calendars, seeds, stopping rule and later calibration window. Compare conditional scores within this experiment only.

Use the same 25% marginal and 75% conditional blend, split evenly between the two flows. Retain the same protected pixels and maps, opposite-wind and hidden-history controls, verification calendars and gates. Check two-hour stale and retained counts separately for forecasts that recur after a gap and those that stay wet. A rule that simply bans redevelopment is excluded. No fresh 2026 radar will be opened to develop these choices.


The [paired model](../scripts/fart_unified/path_model.py) uses 95 inputs, including eight fractions by forecast history. `transition_fit --radar <pin> --paired` fits `transition-path`, with `path` and `latent` sharing all model parameters at initialization. Measured counts are grouped by mode, forecast pair, radar pair or unavailable, and endpoint. The direct loss sums over the radar bins before training. The latent arm adds balanced earlier-history log loss with weight .10 and conditional endpoint log loss with weight .14. Neither its checkpoint assessment nor the issued path receives the measured histories. [Tests](../tests/test_plains_storm_history_mix.py) permute earlier radar bins and check both the invariants and the intended sensitivity of latent training. All nine new checks passed on the M5. The first run on Vibe omitted the four [original path counters](../tests/test_plains_storm_paths.py) because of a test filename collision. Restored that file verbatim, gave the new checks a separate name, and confirmed all 668 Vibe checks together at 06:40 with the existing NumPy import warning. Both paired arms completed a synthetic optimizer step on the M5 GPU with fallback disabled. The initial CPU and GPU scores differed by about 1.6e−9. Skill remains unmeasured.

**Research storage at 06:37 UTC.** M5 free space fell to 25.6 GiB with concurrent physics and radar. Vibe and M5 independently matched 1,646 older `$D/episodes/dev/b*.npz` files, 3,563,333,572 bytes. Both inventories are `$J/unified/cache-check/episodes-dev.json`, SHA-256 `e247f8d8fe9c9f9661b6355551700974eb43e09353c5145f1c99e891c7bf6724`. Rechecked every M5 file before removing those duplicates only. Vibe retains the originals. Copy the listed files from Vibe to the same paths under M5 `results` to rerun that older experiment. No immediate free-space credit. No OS snapshot or public files changed. The M5 completed its four assigned 2025 starts at 06:35. All 22 finished 2025 start files have been checked, including the last M5 one on Vibe. Two M1 starts remain.


## Diagnosing clearing at fixed coverage

Before scoring the new transition models, measure whether the final within-site ranking alone separates continuing rain from cells that clear two hours later. Restrict this **diagnostic only** to cells where r29a and the fixed gentle control initially agreed on a real 20 dBZ echo, both radar endpoints are measured, and the final hour belongs to the stated lead band. This keeps exactly the same cells for every challenger. Split by a dry or wet intervening **forecast** from the gentle control. For the sensitive subset, also require a final gentle-control echo within 2.5 dBZ of the threshold at F16 or later. This is an upper bound on which decisions can move.

Compare within-scene AUC (a tie earns half a win) and expected retained hits when taking exactly the number of final wet predictions that r29a issued on the same cells of each scene. Use fractional credit at a tied cutoff. At fixed counts, every extra retained hit corresponds to one fewer false remainder. Include all scenes for the count score. AUC averages only scenes with both outcomes and gives each scene equal weight. Group weekly resamples by the same clocks as the main comparison. Compare raw r29a and gentle-control intensities first, then check the calibrated wet probabilities separately to distinguish ranking issues from the drawing step. Never apply a radar-defined support mask at issue. The primary release rule stays the same.


**First comparison at 06:46 UTC.** The [ranking check](../scripts/fart_unified/timing_skill.py) reproduced the eligible clearing and retention counts from each signed scorecard. The F36–60 results below use 8,000 weekly resamples. AUC of .5 means a tied or chance ordering when comparing one continuing cell and one clearing cell from the same scene.

| Calendar | Confirmed cells | Scenes with both outcomes | r29a AUC | Gentle AUC | r29a retained hits | Change at fixed count and 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| 24 starts | 29,882 | 80 | .5347 | .5371 | 3,642 | −15 [−70, +21] |
| Daily | 15,741 | 68 | .5010 | .5020 | 2,398 | −7 [−23, +6] |
| Separated daily | 5,552 | 25 | .5127 | .5119 | 793 | −12 [−26, −1] |

In the separated sample 3,808 cells had a forecast gap. Of these 2,197 were wet in the verifying final radar. The gentle forecast lost 10 expected retained hits [−23, −1] at r29a's fixed count within this subgroup. Only 16 separated scenes had both outcomes in the sensitive band. Interpret these small-sample diagnostics cautiously. They explain why higher 33 km skill and weak cell-level clearing can coexist. They do not estimate forecast accuracy over the whole country.

The [probability check](../scripts/fart_unified/transition_probe.py) signs each launch's float32 probabilities, clock, sites and r29a contents before a separate verifying pass. Reproduce every hash before accepting a result. The launch files are reconstructed from checked inputs to avoid storing another dense archive. [Six checks](../tests/test_plains_storm_separation.py) cover ties, time order, priors, exact matched counts and missing radar. All 674 Vibe tests passed with the existing NumPy warning. Results in `$J/unified/timing-skill/{extra,fit,triplets}/centered.json` in that order.

```text
extra     aab33a9f8af5385bfc0adebd1e9d50229f16953271349982801b678a7795f555
fit       0a4d5cfdeb8b4163717a23dcf46f8f4cb9f90469a65075408df5a33b42937511
triplets  fe844f747f415b170041d5c4bc8ce07207d5d7378dd77ece5e1d34063c3df9ea
```


## Joint initiation and survival design at 06:51 UTC

Register one integrated check for the first and third suggestions before fitting either network. For the dry part of each 12 km square, group the 3 km cells by their earlier fixed FART pair. The paired network also sees the wind-transported history. Infer the probability that the previous radar state **would have been** clear at the same location. Use the initiation head's conditional estimate in that fraction. Use the paired network's estimated joint probability of a wet previous and current state for the continuing component. Sum over the four possible measured histories and average the joint probabilities across seeds. If either forecast predecessor is unavailable, retain the original marginal dry-support estimate. No measured history is read during prediction.

Test the same pre-generator change on weather alone, interpolated point physics, native tails and rotated tails. The tails are primary. Hold the earlier fixed three-head probabilities, 50% dry-fraction weighting, innovations, rendering and allocation policy constant. This checks whether the paired state can put the new 6 km **onset** signal to use. The paired branch models survival on all ground, whereas the dry head specializes in physically unsupported cells. Treat this transfer as a hypothesis. Use the original formation maps unmodified as controls. The 12-start 2024 data are calibration material and the 24 starts in 2025 are development. The daily calendar lacks the native physics inputs and cannot authorize this variant for release.


At 06:53, the [combined forecast](../scripts/fart_unified/joint_support.py) ran a dry run on the M5 using a new network at initialization and the first 2024 weather launch. Reproduced all 336 original matched frames exactly, then ran the alternative through the 3 km draw and checked protected cells. The [new tests](../tests/test_plains_storm_native_paths.py) include missing predecessors, masked cells, probability bounds and a counterexample for multiplying ensemble averages. All 679 related Vibe checks passed with the existing NumPy import warning. Previous GPU checks on 112 endpoints also reproduced identical forecast hashes on two passes with synthetic parameters. Both tests concern the calculation path only.

The M5 finished the 2025 daily history at 06:47, receipt `4b8e28502aa7f6867b6144bc3f66135d2096f94926b6735cdf34e3a67004fbc7`. All 2,782 eligible first frames on 356 issues matched the original input fields. Keep the other 53 short starts in the 2,835-triple evaluation with older unavailable hours unknown. The M1 finished the 23rd national 2025 case, issue 487274. Vibe checked its hash and prepared its input patches. The mounted r29a still passed its 240 + 15 checks.


## Wind and cutout audit

Test the raw forecast histories independently of network training. For each three-frame sequence use the FART 700–500 hPa steering wind at the endpoint and the exact back trajectories used by the network. Compare the initial (two-hour) or middle (one-hour) r29a echo left in place, moved downwind, and moved upwind. Evaluate 20 dBZ CSI and 33 km fractions skill at the final observed hour. Include the contemporaneous r29a endpoint for reference. The primary downwind versus fixed comparison uses every measured endpoint with a valid downwind and fixed history. Use the smaller intersection of all three for the reversed control. Report how much measured area and how much actual rain were reachable. This separates the effect of the 384 km forecast window from the steering choice. Do not classify a trajectory outside a cutout as clear, and do not transport a verifying radar scan as a forecast.


The [steering check](../scripts/fart_unified/steering_check.py) used signed, forecast-only history files. All values below are F36–60 **endpoints**. These are diagnostic samples on each common mask and should not be combined with multi-frame release scores. Each row gives 33 km FSS on the measurable locations reached by both static and downwind histories. Higher is better. The endpoint column is the actual r29a forecast at the final time on that same mask.

| Calendar | Lag | Measured area reached | Measured wet area reached | Static | Downwind | Endpoint | Downwind minus static, 95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| 24 launches | 1 h | 98.67% | 98.53% | .13988 | .13462 | .12907 | [−.0204, +.0105] |
| 24 launches | 2 h | 87.31% | 84.71% | .12257 | .11196 | .12497 | [−.0379, +.0135] |
| Daily | 1 h | 98.82% | 99.18% | .13491 | .13883 | .14981 | [−.0122, +.0226] |
| Daily | 2 h | 88.67% | 89.61% | .09367 | .10597 | .13144 | [−.0124, +.0380] |
| Separated daily | 2 h | 88.71% | 92.11% | .06272 | .07626 | .10867 | [−.0147, +.0404] |

At two hours, requiring reverse paths as well leaves 73.20% of measured area on the 24 starts and 75.96% on daily. Downwind scored .09388 versus reversed .06262 on the 24 starts, change interval [+.0003, +.0619]. On daily it scored .09647 versus .07829, interval [−.0055, +.0426]. Earlier daily hours beat the reversed control at both lags, but differences from leaving the prior fixed were still inconclusive. Keep static and transported branches, retain the missing indicator, and do not force all echoes to follow the wind. A larger upstream halo is worth testing before adopting the same boundary behavior in a national product.

[Four tests](../tests/test_plains_storm_steering_check.py) check advection direction, unknown terrain and exposure, time order and fair denominators. Corrected a test assumption that two 15-cell-wide echoes separated by 12 cells would have zero overlap. The implementation preserved the correct three cells of overlap. All 683 tests passed. The M5 results are under `$J/unified/steering/{extra,fit,triplets}/`. Forecast and report hashes in that order.

```text
extra     acc2d94c83ece0751d0ab62ef3596b3f5d62e17a6e23b4a0e3b257da2283e913 6b0ae598da0c85d03d9c6bec9c664e3a3062496b99dd66b49c11e654f3b488f6
fit       d1d018b25f1d8a97bc7bc70ef9ee8ffdb4685bfeebc400ddf5cce9c6afe545ba 51872730ca2cf1d5908d4e2317cecaf0fcec04988d241ee4e90180b7b7beaa9b
triplets  666c482fb7f703dfece39ae65f6e9e9b7deb746669d99a7f6b3ab18b0d5434c3 cd071dc924d7cc86e1c0df494bc4c68a8ddad8fc4a5265fe61657c16a55e0044
```

Vibe verified the copies of all 393 forecast archives and three scorecards at 06:58. Keep the original receipts with the forecasts.


## Direct comparisons between components

A positive difference from r29a does not by itself establish that a specific input helped. Compare the changes in the same launches and use a direct 8,000-draw paired week interval. For equal coverage, crop each comparison to **one common count** in each radar scene, the smallest 20 dBZ area across r29a and both alternatives. The two individual equal-area scores versus r29a can have different matched counts. Subtracting those scores would answer a different question. For clearing and survival keep all initially correct r29a cells fixed. Retain the ordinary common-hit scores for the promotion decision.

Use these contrasts on the same 2025 clocks. Compare tails with center interpolation, weather and rotated forcing. Compare the two wind branches with weather, fixed history, shared clock, opposite winds and the masked-history control. Then compare measured-label supervision with forecast-only and the paired measured-history model with its direct counterpart. Keep all exploratory results subordinate to the signed r29a comparisons.


The [direct scorer](../scripts/fart_unified/component_effect.py) recomputed the late scores for moving full-radar placement versus the gentle amount adjustment on all three calendars. It reproduced each signed forecast's ordinary FSS, CSI, detection, false coverage, false share and one- and two-hour results on fixed r29a hits. The table measures **gentle minus placement** at F36–60.

| Sample | Ordinary FSS change | Matched area | Direct equal-area FSS change [95%] | Matched point hits change | False cells per 1,000 change |
|---|---:|---:|---:|---:|---:|
| 2024 | −.000580 | 203,969 | +.001190 [+.000511, +.001631] | +45 | −.208 |
| 24 starts | −.000548 | 447,272 | +.000906 [+.000607, +.001215] | −72 | −.201 |
| Daily | −.000303 | 299,460 | +.001386 [+.000917, +.001851] | +96 | −.100 |
| Separated daily | −.000395 | 121,191 | +.000891 [+.000303, +.001478] | +10 | −.078 |

The gentle adjustment gives slightly better neighborhood placement for a matched count. The 24 starts illustrate the difference between nearby rain and an exact point hit. None of the ordinary FSS differences separated from zero. [Five tests](../tests/test_plains_storm_component_effect.py) cover exact matching, missing support, ties, reversed pair order and fixed initial hits. A test initially expected a perfect one-point score gap between disjoint footprints. Their 33 km neighborhoods still overlapped. Corrected that expectation and confirmed all 688 checks passed. Report files on the M5 are `$J/unified/component-effects/{extra,fit,triplets}/amount.json`, in order.

```text
extra     fa6a479d3a1cf579b99cbecf6e124e8c953bed91efe611cad835cb8c3117e54a
fit       dec85fdfb42d797e7e2b9b7b2f5004352bd5edb62911ed5d8b500bfacc6e55c9
triplets  34904c375d58e993c2122e173b7cda47a1994d7e2a1e3c65e65aefb3e032f7b1
```

## Full native column diagnostic at 07:12 UTC

Both Macs finished all 24 national 6 km launches for 2025. The M1 calculated positions 7–10 and 17–20, including last issue 489502. The M5 completed positions 21–24. Positions 1–6 and 11–16 were already available. The M5 verified the complete archive. Vibe verified each local copy and independently rebuilt the same archive receipt. In 2,688 three-hour sequences the original interpolation touched 3,881,472 of 11,010,048 inner columns (35.25%). The footprint method touched all of them. This counts individual cutouts, including repeats. Forecast histories through two preceding hours reproduced r29a input fields in all 2,528 cases needing the long-range forecast generator. Earlier hours without that history remain explicitly unknown.

Use [patch discrimination](../scripts/fart_unified/patch_discrimination.py) with all 24 starts. Only consider F36–60 cells where the original generator has no physical support. AUC measures the chance of ranking a measured wet cell above a measured clear cell, assigning half credit to ties. The same-hour score can compare different sites at the same valid time. Within-site pairs hold both site and hour fixed. Confidence intervals are 8,000 paired resamples of the 24 launch weeks. The values below are diagnostics. They do not include new issued echoes.

| Pair group | Variable | Center | Maximum | Change [95%] |
|---|---|---:|---:|---:|
| Across sites | Moisture convergence | .51768 | .52012 | +.00244 [−.00976, +.01516] |
| Across sites | Deep humidity | .63334 | .63353 | +.00018 [−.00046, +.00088] |
| Within site | Moisture convergence | .49093 | .49129 | +.00036 [−.00469, +.00530] |
| Within site | Deep humidity | .54771 | .54710 | −.00061 [−.00133, +.00016] |
| Across sites after clear radar | Moisture convergence | .51312 | .51842 | +.00530 [−.00638, +.01739] |
| Across sites after clear radar | Deep humidity | .61884 | .61921 | +.00037 [−.00027, +.00108] |

No peak improvement separates from zero. The full 2025 sample supersedes the apparent four-start head start. The fraction of the footprint with both layers over 75% relative humidity scored .49981 on late same-hour unsupported pairs. Continuous humidity carries considerably more information. A preliminary one-in-four sample of interior 6 km columns at the first hour of each triplet found fewer than 1% over that threshold at F36–58. Check how often that feature applies on the actual measured grid, and how much humidity change helps in initially correct rain. Continue the preregistered neural comparison with the original thresholds intact.

```text
2025 physics both hosts   66a7b480ec8faaace9170109fd994be1ea9449f09de4211ee1b28cccbd363f2e
2025 pooled M5            32e86363ae100fbad630c3b89e3b86add4f4b6eaf19b0b70b8121e85367e1a63
2025 pooled Vibe          106a0163b41393f44e383c3f7d63b892598d4933ce8b19ba875edbd2d4cf8045
Vibe diagnostics/all.json 967ce3bbd7acbc08edc70b1e6795c02ccf678ea82d5c41eaa6a4325567436a6d
M5 previous forecasts     560f7ef43413b3e4928b3f2d243130500f227d5005a589e9aa726f793a7b8999
```

The 24 raw histories match. The independently produced summary archives have identical column totals and different receipt hashes. Check the uncompressed values before mixing them. M5 is the designated network host. Keep all fitted comparisons on a single host's derived arrays.

At 07:12 UTC the M5 became unreachable after the above receipts and the 1,700/1,720 training forecast progress entry. The powered M1 continued 2024 national launches in reverse with positions 12 and 11. Vibe verified all 6,467 available historical radar scans in its first block of 6,500 (`e722d9485f687cfde7ed617fb4241824324e6ed15e746357366393bb946ef8f8`). The M1 is collecting the last block. Vibe assisted with a gap in the middle. A host with only part of the original radar file collection derives a shorter calendar when recreating it locally. Use the frozen plan and verify all 24,513 target cases. Never substitute that smaller sample.

## Does humidity help after a correct forecast

The [opportunity audit](../scripts/fart_unified/opportunities.py) uses the 24 starts on Vibe with both current and two-hours-earlier physical coverage. At F36–60 r29a missed 1,561,250 of 1,653,137 radar cells at or above 20 dBZ. Of those misses 1,068,130 had no physical support, **68.42%**. The older 69.9% was from a different sample. Of 25,554,895 measured cells without support, only 9,663 had any positive weight on the above-75% humidity feature. That feature was positive for only 123 of 1,068,130 unsupported wet cells, or 0.012%. The continuous variable remains important. Keep missing radar separate from clear. These counts include all valid sites and hours. They are spatially and temporally correlated.

One apparent result needs careful weighting. Among initially correct r29a echoes, rank the 20 dBZ outcomes two hours later using the change in transformed mean humidity over that period from the **same forecast launch**. With within-site cell-pair weighting, AUC was .7272 [95% interval .5391, .8608] over F36–60. Issue 483602 supplied 42.7% of eligible cell pairs. Removing it lowered AUC to .5910. Averaging within each of 20 informative issues first gave .6249. Among r29a forecasts that dipped below threshold for an hour it was .7676 with 55.2% of weight from one issue. The comparison against absolute humidity was inconclusive.

The [second test](../scripts/fart_unified/forcing_survival.py) uses only cells where both r29a and the gentle forecast initially predicted actual rain. Every radar scene with both wet and clear outcomes gets one AUC vote. This changes the population as well as the weighting. Hold the r29a wet count fixed **within each scene and group** and split ties evenly. The counts match the signed two-hour report. The physics fields cover all 64,555 initial common hits across the earlier and late hours. The table shows each method's late AUC. A gap uses the gentle forecast at the middle hour. Rotation reverses both spatial axes of the physical signal in each scene. AUC has no units. All intervals use 8,000 paired issue-week draws.

| F36–60 group | Informative scenes | r29a | Gentle | Current humidity | Two-hour change | Rotated change | Aligned minus rotated [95%] |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial common hit | 80 | .5347 | .5371 | .5179 | .5574 | .4728 | +.0846 [+.0065, +.1647] |
| Gap | 76 | .5307 | .5289 | .5249 | .5648 | .4635 | +.1013 [+.0314, +.1895] |
| Stayed wet | 51 | .5338 | .5386 | .4823 | .5838 | .4798 | +.1040 [−.0499, +.2447] |
| Near final threshold | 41 | .5190 | .5235 | .5343 | .6160 | .4073 | +.2086 [+.0286, +.3824] |

On the 80 scenes, the change vs r29a was +.0227 [−.042, +.081]. At the same 6,993 final wet cells the new rank gave 85.9 more expected hits [−371.2, +560.9]. Earlier, AUC for humidity change was .4957 vs .4980 for r29a and .5364 for rotated. This is exploratory evidence of late location dependence, with a wide interval against the incumbent and several comparisons. A humidity signal alone does not clear a release test. Retain earlier behavior in any targeted experiment. Keep the same comparator, independently test the gap subset in 2024, and compare full forecast results. Keep observed hits and verification budgets out of all forecast inputs.

Vibe receipts in `$J/unified/forcing/fit/diagnostics` are `opportunities.json` (`28c1fa340c977fe892b67b3f3792a78161c7cfe2391a461374168ea09f8c2468`) and `survival.json` (`26cfceb0618f2c5c2664bbab28b380bb66d1b3958f813a3fc2267c6e0a22c9de`). The first stores issue-level pair contributions. The second stores each issue's informative scene count, AUC sum and wet count. Use them to reconstruct influence and paired contrasts. There is no calibration claim for rank scores.

## All earlier radar targets on Vibe at 07:30 UTC

The M5 returned at 07:21 with the lid closed. It finished 1,720 training launches at 07:23. The earlier forecast generator reproduced the same weather and noise for all 16,650 eligible long-range examples, SHA-256 `5566aaf760070a5547a20fc9f956011dc3fe05bbd30777ba71d181ee80493523`. Its next fit request is waiting on SSH. Look for `$J/unified/logs/shift-fit-base.log` before repeating it. No power settings changed.

The M1 finished the last 8,588 requests with 8,558 available scans. Its own [audit](../scripts/fart_unified/transition_audit.py) verified that receipt on the originating host. Reusing the M1 byte hashes on Vibe was rejected for five independently decoded overlaps (AMA, ATX, BLX, BMX and FFC). Both copies had identical scan identities, grid coordinates and metadata. Auxiliary target values differed by at most .0078125 in stored units. All five had identical final observed dBZ grids, masks and 5/20/35 dBZ classes. See `$J/unified/cache-check/compare-m1-radar.json` and `radar-m1/`. Keep each host's actual byte hashes.

Vibe's ordinary local source list covered only 327 of 24,513 cases. [Training mirror](../scripts/fart_unified/training_mirror.py) addresses this by checking all 9,795 original 2020–24 endpoint files (837,213,828 bytes) from the M1 under `$J/unified/transition-training/calendar`, with the same launch selection code and frozen calendar hash. It scopes the alternate directory to a private reader and restores the original path on exit. No writes into public data. The ordinary collector then found four more scans on retry, leaving 91 unavailable. One KDDC volume was unusable. Withhold labels where unavailable. Do not overwrite an already verified inventory.

The independent Vibe audit verified **19,497 of 19,588** earlier scans and all **24,513** endpoint examples. These collapse to 9,795 distinct radar endpoints, 9,722 with both earlier measurements and overlapping coverage. The table counts simultaneous measured cells from those unique three-hour sequences. No future radar goes into a forecast.

| Radar at −2 and −1 hours | Clear at endpoint | Wet at endpoint | Chance of ≥20 dBZ |
|---|---:|---:|---:|
| Clear, clear | 63,165,480 | 1,332,612 | 2.07% |
| Clear, wet | 975,104 | 664,641 | 40.53% |
| Wet, clear | 1,387,712 | 296,704 | 17.61% |
| Wet, wet | 680,176 | 1,035,558 | 60.36% |

The return rate after a gap supports testing a distinct history state. It describes radar observations at fixed locations and includes storms moving into or out of the grid cell. It does not give the skill of forecast histories. Compare the paired direct and hidden-history models on 2024 and 2025. Use only the fitted model's estimate of the state at forecast time.

```text
M1 endpoint files      ed2e0ce0e636d2235f967765c3c7d82431f262409265f3e96e7d929cae191945
M1 earlier audit       0d262502b0263f5088d912e7706f70b322a66b6ee8e0ca702fac6451860fc7df
Vibe full scan list    c8d94ef14fdcb9afc434fffbd64437ab148b15158dacddf43000e64d413264ab
Vibe full audit        5d97c2551ad5fd290b33b8190374cd699376f71abbfa48e752c3b579eeaabb13
```

The [opportunity](../tests/test_plains_storm_opportunities.py), [survival](../tests/test_plains_storm_forcing_survival.py) and [training mirror](../tests/test_plains_storm_training_mirror.py) tests bring the Vibe regression count to 698 passing with the existing NumPy warning. The live release still matched all 240 files and 15 companions at 07:27 UTC.

## Simple forecast-history control at 07:34 UTC

Use the same 12 starts in 2024 to estimate two small reference forecasts before reading the 2025 table. Both classify the final cell at or above 20 dBZ from r29a's own issued maps. The first assigns the observed 2024 frequency given the final forecast bit alone. The second subdivides each final bin by the two preceding forecast bits. Regularize each smaller group toward its parent rate using 1,024 prior cells. Keep separate rates at F15–35 and F36–60. Also calculate rates conditioned on the first two forecast bits alone. Neither rule can use measured history to issue a probability.

Compare Brier error on fully measured triplets over all available 2025 cells. Preserve paired resampling by launch week for the 24 starts and valid week for the daily sample. Report matched daily dates more than 72 hours from the original 24 starts separately. Tabulate the measured history frequencies conditional on each r29a forecast history to quantify the gap between predicting an echo and knowing a prior radar measurement. These are verification summaries only. No choice of a new operational threshold, candidate or test year follows from this calculation.

## How much do the previous forecast echoes add

The [predeclared frequency control](../scripts/fart_unified/history_value.py) uses one bit for whether r29a reaches 20 dBZ each hour, with 2024 held separate from the 2025 test. Its scores cover all cells with three measured radar times, including cells with nothing forecast. Lower Brier error is better. Intervals use 8,000 paired weekly resamples. Each score describes a probability. The 33 km placement, false coverage and lifetime gates require issuing and scoring maps separately.

| Window | Sample | Triplets | Final only | Previous two only | Combined | Combined minus final only [95%] |
|---|---|---:|---:|---:|---:|---:|
| F15–35 | 24 starts | 1,296 | .046353 | .046007 | .045746 | −.000607 [−.000959, −.000299] |
| F15–35 | Daily | 1,142 | .037097 | .036925 | .036648 | −.000449 [−.000744, −.000177] |
| F15–35 | Separated daily | 575 | .039778 | .039571 | .039152 | −.000627 [−.001128, −.000183] |
| F36–60 | 24 starts | 1,392 | .053257 | .053051 | .052930 | −.000327 [−.000670, −.000056] |
| F36–60 | Daily | 1,693 | .038099 | .038033 | .037877 | −.000222 [−.000335, −.000117] |
| F36–60 | Separated daily | 811 | .037497 | .037464 | .037368 | −.000129 [−.000277, −.000003] |

At late leads, adding forecast history reduced probability error by 0.61%, 0.58% and 0.34% respectively. The paired weekly intervals for all six comparisons favored the combined rule. The samples overlap. The two preceding forecast states yield useful information even though their connection to actual history is weak. Where r29a predicted two wet hours in the daily late sample, the **second** of them actually verified wet only 15.5% of the time. The history cannot be treated as known radar.

Within the 811 separated late windows, a forecast of wet, clear, wet verified wet at the end on 1,044 of 3,924 cells. A forecast of wet throughout verified wet on 588 of 4,742. The 2024 counts favored the opposite ordering. The 24-start rates were 18.1% and 18.6%. These are raw point frequencies without a requirement that the first prediction was correct. They are different from the release test. Keep the distinction between histories and avoid a blanket suppression rule.

Vibe saved the counts, 2024 probabilities and scores to `$J/unified/transition-training/audit/forecast-history.json` with SHA-256 `7a61f34668de372ef37eab3bcb33e2e4ccfa25294a37211d656bdc32722b5d79`. All 701 Vibe checks passed, including [history order, previous-label invariance and shrinkage](../tests/test_plains_storm_history_value.py). The existing NumPy warning remains.

## Turning the frequency control into maps

Use the [original timing and echo protection](../scripts/fart_unified/transition_forecast.py) for a simple control alongside the neural transition models. Freeze the earlier and late empirical probabilities using only 2024. Hold out every fourth month for cross-fitted 2024 guidance and use all 12 months for 2025. Within each launch recover both **forecast** predecessors, including the two hours before the verification triplet. At each current r29a bit interpolate rates over F24 to F48, then mix 25% current-only and 75% conditional. Take the change in log odds. Compare the same gentle map plus the usual 60% relative and 40% absolute correction, purely relative correction and a time-reversed prior control. Missing histories stay unchanged. Check one- and two-hour clearing before considering a broader replay. No correction to the public forecast.

## Early check on the 2024 maps at 07:45 UTC

[Forecast histories](../scripts/fart_unified/history_maps.py) use cross-fitted 2024 frequencies. Each row compares scores against r29a, with a starting 33 km FSS of .13227 in F36–60. Clearing and retention changes are in percentage points after a previously correct wet forecast at the same location. Lower lingering and higher retention are better. Reverse swaps the two earlier forecasts. It leaves the current forecast fixed.

| Correction on the gentle map | 33 km FSS | Equal-count change | Extra false per 1,000 | Lingering 1h / 2h | Retained 1h / 2h |
|---|---:|---:|---:|---:|---:|
| None | .15392 | +.00312 | +.459 | −.94 / −.92 | +.16 / +.02 |
| Frequency, both components | .15630 | +.00338 | +.888 | +2.95 / +.49 | +4.28 / +2.07 |
| Frequency, relative only | .15469 | +.00340 | +.439 | +1.31 / −.81 | +3.11 / +1.12 |
| Frequency, reversed | .15634 | +.00356 | +.861 | +2.21 / +.99 | +3.50 / +2.45 |

All three adjustments failed one-hour clearing. Reversing history performed similarly on spatial skill, so this does not establish learned motion. The gentle control passed the aggregate checks here. It had already failed a distinct 2025 timing subset. Repeat the unchanged controls on 2025 and keep the independent reserve closed. The fitted 2024 table has SHA-256 `d31501eabdb5f1eba27f13726cabbf4fa55169eaa36945089da0d83ffb9e91d1`. All 705 Vibe checks passed with the existing NumPy import warning, including [fold exclusion, order, missing history and timing protections](../tests/test_plains_storm_history_maps.py).

## Learning the difference between survival and lingering

As a smaller control for the neural networks, fit conditional probabilities for what happens **after an initially correct echo**. These probabilities have a specific interpretation. They only apply if the earlier 20 dBZ forecast was correct. Radar decides eligibility for fitting and scoring. A forecast can evaluate all its prior wet predictions, without knowing which verified.

Use the two one-hour pairs and the two-hour pair in each of the same radar triplets. Fit on initial r29a hits with measured endpoints in 2024. Equalize large and small storms partway by giving each scene weight proportional to the square root of its eligible cell count. Use ridge logistic regression, separate fits per elapsed interval and a continuous lead feature. Hold out every fourth month, then train on all 12 starts for development.

Compare the current r29a intensity alone, both current maps plus r29a history, and the same features with changing 33 and 99 km forecast coverage. Include a spatially reversed coverage control. Never use a future forecast hour. For the 36 launches with the national solver add the change in deep humidity, then all native signals. Rotate the physics as a control. These are comparisons of information. At the starting common hits, score AUC per scene, Brier error and hits at a fixed r29a count in each scene, including forecasts that leave and then return. Use paired weekly intervals and confirm that counts reproduce the original official report. No per-scene verification counts can enter a forecast map.

In a separate map experiment compare a uniform compromise and a probability-weighted compromise between the gentle forecast and r29a where either of the preceding two **forecast** hours already had an echo. Protect the gentle 5 dBZ footprint, F13–15 and all 35 dBZ pixels. Agreement outside older rain should remain intact. Check normal forecast gates and separately track lingering on fixed r29a hits so changing the population cannot pass a poor candidate.

## Storm area and survival at 07:54 UTC

[The small survival model](../scripts/fart_unified/continuation_fit.py) used **81,992** one-hour and **41,166** two-hour samples in 2024 with a correct initial r29a forecast. These are cells, often from one storm. Features include the current r29a intensity alone, both current intensities plus r29a history and lead, then the square root of prior r29a and both current wet fractions inside 33 and 99 km windows. The reversal control rotates only the area features by 180°. The ridge penalty is .02. [Forecast features](../scripts/fart_unified/continuation.py) and [scoring](../scripts/fart_unified/continuation_score.py) are separate.

Late scores below condition on both r29a and the gentle version initially getting the echo right. The first column of numbers counts scenes with both observed outcomes. The hit change compares the area model with r29a **at r29a's final wet count in each verification scene**, an evaluation constraint that cannot be supplied at forecast time. AUC weights each informative scene equally. Brier error weights cells equally and compares the two calibrated probabilities. All eligibility counts agree with the corresponding signed reports.

| Set | Gap in hours | Scenes | AUC r29a | AUC area | AUC rotated | Hit change | Brier current only / area |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 out of fold | 1 | 74 | .4883 | .5219 | .5141 | −4 | .25552 / .25810 |
| 2024 out of fold | 2 | 32 | .4640 | .4982 | .5326 | −94 | .27243 / .28371 |
| 2025, 24 starts | 1 | 168 | .5107 | .4667 | .4855 | −672 | .24563 / .24917 |
| 2025, 24 starts | 2 | 80 | .5347 | .4958 | .5032 | +58 | .25563 / .26235 |
| 2025 daily | 1 | 139 | .4833 | .5114 | .5129 | +400 | .24455 / .24318 |
| 2025 daily | 2 | 68 | .5010 | .5185 | .5351 | +24 | .26219 / .26693 |
| 2025 separated | 1 | 57 | .4835 | .5302 | .5223 | +105 | .24343 / .24090 |
| 2025 separated | 2 | 25 | .5127 | .4798 | .5844 | +28 | .26168 / .26533 |

The local area signal changed sign across samples. The paired 95% interval for AUC change included zero in every row. Two-hour Brier error was higher in all four comparisons. Among two-hour separated events that included a one-hour dip in the gentle forecast, area AUC was .4814 vs .5230 for r29a on 22 informative scenes. **Do not use this score alone to decide which echoes survive.** The native column study can use these results as an identical comparison. Any benefit from accepting only part of a change must be checked against a uniform compromise.

```text
Vibe $J/unified/models/continuation/echo/
fit.json                 1e3265fa896435aed0819ad6b865e8c93a7da67f0c5cb8d063c03b351274c5bf
comparison-extra.json    1fc90d09335fd5090c1f23aef0a9968d22ae46770367903c7d35ce1e0f49d139
comparison-fit.json      734abeb639fd1d370a3164a67345e5ac1186bbc20fe537603ca13d5de4301494
comparison-triplets.json f8fb49b2198d31eb7725866daa2bcadfed09215c3d8822d2beddf0c010da2a62
```

All 711 Vibe checks passed with the pre-existing NumPy import warning. The six [new tests](../tests/test_plains_storm_continuation.py) cover ordering, gaps, rotational controls, masking, folds and exposure to training labels.

## Comparing the unchanged forecast with conditional revisions

For F16–60, use the 20 dBZ peak of the two earlier r29a forecasts at the same grid cell as an indicator of existing rain. Require both earlier fields to be known. Fade in the restriction smoothly from 5 to 20 dBZ. Outside earlier echoes keep the gentle forecast. In earlier rain first accept half the difference between r29a and the gentle forecast, then test a stricter tenth as a control. Blend in linear reflectivity with a 5 dBZ floor for an originally visible gentle echo, and always preserve the gentle 5 dBZ footprint and r29a 35 dBZ intensities.

Compare the half blend with acceptance conditional on continuation. Use the one-hour and two-hour calibrated predictions at prior wet cells, with weights 2 and 1 when both are available. Compare log odds to each training average. When greater, favor whichever map has the stronger echo. Reverse that preference when lower. Saturate the reliability shift smoothly over 2.5 dBZ of disagreement. Use the area version and its rotation on all cases. For 6 km launches add the humidity change, all physics and rotated physics. Missing columns give no physical correction. Require performance beyond the unchanged blend before attributing any gain to survival estimation. A uniform choice can still be tested if it independently meets all release gates. Keep the timing test on separated cases and the fixed original hits.

## Testing humidity change along the flow

A fixed spot can get wetter simply because a moist band arrived. Use the previous two hours of each 6 km forecast to separate that effect from moistening while moving with the air. Test the following as a diagnostic before adding another predictor to the networks.

- Use the original 32 by 32 network centers. Trace a two-hour path backwards with four steps per hour. Use the mean wind on the lowest three layers for low humidity and the mean steering wind in model layers 3–8 for mid-level humidity. These are the solver's grid-relative winds. Also trace in the reverse direction as a control. Only compare endpoints with both directions, both layers and the fixed spot available. Do not fill missing areas.
- Calculate the two layers separately and the smaller of their relative humidities. Compare current humidity, two-hour change here, change along the flow and change using reversed winds. Also inspect net condensation, the low layer moisture convergence and cloud water. Compare late and earlier hours separately. Use measured 20 dBZ outcomes on originally unsupported areas, including after measured clear radar, and cells with a correct initial r29a forecast two hours earlier. Number of prior hits, storm size or a radar coverage mask cannot enter the predictors.
- Give each scene with both wet and dry endpoints one vote in AUC. Include cells with tied predictor values and check the count surviving the path requirement. Use paired issue-week resampling. Test 2025 and then the 2024 launches with identical formulas. A promising direction would beat the same-point change and reversed winds in both sets. Report any failure and avoid assuming material change is an independent release candidate.

## First compromise and air motion results at 08:01 UTC

The [compromise test](../scripts/fart_unified/continuation_maps.py) used all 12 cross-fitted starts. The table gives late 2024 calibration scores against r29a. All rows passed the aggregate checks **on this calendar**, including the one- and two-hour tests. No release follows from that. Steering the blend using the learned area chance gave no measurable advantage here. Retain the simpler alternatives as controls.

| Share of gentle correction where earlier rain was forecast | FSS gain | Equal-count gain | Extra false per 1,000 | Lingering 1 / 2 hours, points | Retained 1 / 2 hours, points |
|---|---:|---:|---:|---:|---:|
| All, gentle | .02166 | .00312 | .459 | −.94 / −.92 | +.16 / +.02 |
| Half | .02116 | .00203 | .754 | −.52 / −.48 | +.04 / +.06 |
| One tenth | .02019 | .00133 | .956 | −.08 / −.11 | +.05 / +.14 |
| Area chance | .02112 | .00208 | .736 | −.54 / −.44 | +.02 / +.06 |
| Area reversed | .02105 | .00205 | .731 | −.56 / −.42 | −.05 / −.06 |

The [motion diagnostic](../scripts/fart_unified/parcel.py) used all 24 national starts from 2025. Table entries are mean AUC over informative F36–60 scenes. The comparison requires overlap of the low and mid-level paths in both directions. The first two samples refer to the original dry support mask. The final row requires a correct initial r29a prediction only. Do not compare its absolute AUC with the smaller pool that required the gentle map to have been correct too.

| 20 dBZ endpoint | Scenes | Covered / eligible cells | Current deep RH | Change at fixed spot | Change following wind | Reversed flow |
|---|---:|---:|---:|---:|---:|---:|
| Unsupported | 3,182 | 24,799,629 / 25,554,895 | .5234 | .4959 | .4920 | .5030 |
| Unsupported after clear radar | 2,086 | 15,809,078 / 16,286,329 | .5153 | .4935 | .4918 | .5026 |
| Two hours after initial hit | 79 | 29,912 / 31,391 | .5155 | .5614 | .5316 | .5454 |

Following the forecast wind fell short of the fixed and reversed comparisons on each late group. At earlier leads, the initial-hit deep RH change reached .5370 vs .5019 at a fixed spot and .5022 reversed, with both paired difference intervals including zero. For the late initial hits, the fixed-location **mid-layer** change scored .5667 vs .5158 following flow. Net condensation, low-layer moisture convergence and cloud water were .5101, .4849 and .5052. Keep the unchanged 2024 replication. These scores test moisture changes. [Moving earlier reflectivity](../scripts/fart_unified/transport.py) and learning a conditional probability is a separate experiment.

Vibe saved the [motion results](../scripts/fart_unified/parcel_score.py) under `$J/unified/forcing/fit/diagnostics/motion.json` with SHA-256 `36a35983354f643c64be79eb6befb5661e47af28026e1a88a14ac8195e2d1920`. The [uniform and learned blends](../tests/test_plains_storm_continuation_maps.py) and [moving and static humidity checks](../tests/test_plains_storm_parcel.py) bring Vibe to 721 passing tests with the pre-existing NumPy import warning. Vibe verified all 240 r29a files and 15 companions at 07:56 UTC. Disk use fell from 87% to 84% during automatic rotation. No changes to retention.

## How much can an initiation score change

A separate diagnostic for the 2,835 available 2025 triplets uses the frozen matched forecasts on Vibe. The new head can change 20 dBZ probability only up to the parent's 5 dBZ probability. The sampler has a weak-echo threshold, then the map uses a second probability ramp and a regional allocation floor. Test whether these rules could suppress even a perfect signal before opening a new training route.

Compare the frozen probability with a deliberately extreme constant prediction of 100% for the initiation head everywhere, with the usual half-weight and dry fraction. No observation selects these cells. Then repeat the extreme test allowing the 5 dBZ probability to rise just enough to keep the two probabilities ordered. In each case assume the largest 80 dBZ sampling value permitted in the blending code and remove the penalty for pre-existing echoes. This is an optimistic bound on possible new 20 dBZ pixels in the dry mask. It cannot measure achievable forecast skill. Preserve lead ramps, competition and weak/strong thresholds. Compare against actual matched output, keep individual stages and count total measured cells and observed wet cells separately. Assess the nominal and distant daily subsets. An upper bound alone cannot authorize any change.

## Bottleneck in generating new echoes at 08:05 UTC

[The ceiling calculation](../scripts/fart_unified/support_limits.py) found a limit imposed after the dry decision. On the 4,850 F36–60 frames of the 2025 daily triplets, 1,407,918 cells reached 20 dBZ on radar. Of those, 932,433 had zero r29a support. The table follows this last group. The last column includes clear as well as wet radar cells. No count is a distinct storm count.

| Step of the frozen matched path | Observed wet still eligible | Share of unsupported wet | All originally unsupported cells passing |
|---|---:|---:|---:|
| 5 dBZ probability over .10 | 811,461 | 87.03% | 18,560,376 |
| Positive local gain before sampling | 468,939 | 50.29% | 6,066,713 |
| Possible after best-case blending | 100,612 | 10.79% | 627,263 |
| Possible after regional and local weighting | 48,443 | **5.20%** | 210,940 |
| Actually issued at 20 dBZ in the matched research maps | 11,865 | **1.27%** | 45,798 |

The separated late sample gave 26,286 theoretically reachable and 6,783 issued out of 472,839. The current map blend and final allocation can reject a highly reflective draw even when the generator is receptive to a positive signal. In this conservative path the local and regional probability mixture needs to exceed roughly .17 at late leads to make any positive change. Raising every dry prediction to 100% before the usual half-weight and weak ceiling would still leave 35.25% of the late radar echoes in this group unreachable. Raising the weak probability as well would make virtually every location reachable, including almost every clear cell. Neither extreme is a viable forecast.

The [four new checks](../tests/test_plains_storm_support_limits.py) include masking, the weak-probability ceiling, the regional floor and a deliberate inconsistency that must fail. All 725 Vibe tests passed with the existing NumPy warning. The first audit is `$J/unified/forcing/audit/triplet-ceilings.json`, SHA-256 `136374420e150435bcd29bbe16e69fd38c99c9e539d53a0409bc571fab26afbb`. The label `observed20` in its paired counts denotes the original forecast at 20 dBZ and its overlap with measured echoes. Use `measured` for the measured total and observed wet count.

Next apply the actual bounded log-odds shift from the dry head to these same forecasts. Check how much the final decision can respond under the original half weight. Confirm whether the 5 dBZ ceiling or the bounded residual is the stronger restriction. Interpret this as a test of the architecture and keep the scheduled neural comparison unchanged.

## Actual initiation head ceiling at 08:09 UTC

The matched-network experiment uses a 1.6 limit on log-odds changes. [The second diagnostic](../scripts/fart_unified/support_limits.py) sets the adjustment to that limit everywhere with a one-bin margin for half-precision storage, still mixing half the change in proportion to the unsupported area. The coupled column raises the weak probability only where the capped increase would otherwise violate probability ordering. Both use the optimistic 80 dBZ intensity and ignore competing existing rain. Counts in common with the original audit reproduced exactly.

| Originally unsupported cells with 20 dBZ on radar | Original maximum | Bounded head maximum | Bounded, allowing higher weak chance |
|---|---:|---:|---:|
| F16–35 daily | 3.31% | 28.29% | 28.99% |
| F36–60 daily | 5.20% | 34.18% | 34.77% |
| F36–60 separated | 5.56% | 31.71% | 32.43% |

The late daily upper limit expanded from 48,443 to 318,712 of 932,433 wet cells. Only another 5,474 wet cells could be reached by relaxing the weak probability. **Keep the weak protection.** Selectivity is essential. Across 3,702,320 theoretically reachable cells, only 318,712 were wet. The newly reachable pool has 270,269 wet out of 3,491,380, or 7.74%. The original 20 dBZ forecast verified on 61,594 of 319,494, or 19.28%. Taking the new pool indiscriminately would worsen the false alarm share. The original issue, radar and actual trained result remain separate.

The first calculation is reproducible at commit `ef8b075`. The later program with `--bounded` verifies the signed first calculation before sealing `$J/unified/forcing/audit/support-bounded.json` with SHA-256 `ecab2d3af870a50230431fcb6c3d402cb652253ea5e7c02f1cabf59177d1ca59`. All 727 related tests passed, including checks against the actual network transformation and nested bounds. The existing NumPy import warning remains.

## Independent check of last-hour decisions

The Vibe archive already has three successive original and gentle maps in each triplet. It supplies both earlier r29a predictions needed for a decision at the final hour. Use that to compare the half, tenth, area and rotated-area corrections at the final hour only, independently of the earlier forecast transfer. Check 2024 against the complete maps byte for byte. Freeze the 2025 endpoints before scoring. Evaluate late placement, false volume, one- and two-hour lingering and retention on three separate initial groups, using common r29a/gentle hits, all r29a hits and the *additional* initial gentle hits. Keep all groups fixed while comparing final maps. Report the separated daily set separately. This is a diagnostic of the final decision, with no use of a synthetic initial hour or changes to the official whole-map gate.

## Where a smaller correction fails at 08:16 UTC

The [endpoint check](../scripts/fart_unified/continuation_end.py) exactly reproduced the full-map decisions for 1,344 2024 endpoints. The table uses F36–60 endpoints only, holding the initial group fixed. Placement is the change in 33 km FSS versus r29a after matching area. Timing columns show percentage point changes after two hours. Positive lingering is a cost. The last two columns use only additional correct initial forecasts by the gentle version, where r29a initially missed the echo.

| 2025 schedule and final map | Equal area | Common lingering | Common retained | Additional lingering | Additional retained |
|---|---:|---:|---:|---:|---:|
| 24 launches, gentle | +.00325 | +.56 | +.66 | +30.01 | +17.02 |
| 24 launches, one tenth | +.00115 | .00 | +.08 | +29.05 | +15.71 |
| Daily, gentle | +.00747 | +.43 | +1.44 | +17.24 | +19.48 |
| Daily, one tenth | +.00361 | +.26 | +.11 | +16.61 | +17.70 |
| Separated, gentle | +.00813 | +2.68 | +3.12 | +22.68 | +23.42 |
| Separated, one half | +.00667 | +2.14 | +1.18 | +22.10 | +22.48 |
| Separated, area | +.00673 | +2.17 | +1.14 | +22.10 | +22.48 |
| Separated, rotated area | +.00660 | +2.14 | +1.11 | +22.10 | +22.48 |
| Separated, one tenth | +.00460 | +.85 | +.17 | +21.75 | +21.58 |

In the 24 launches, 4,495 of the additional two-hour initial hits cleared on radar and 3,813 continued. The gentle version still forecast rain over 32.06% of the cleared cells, and just 21.09% of the continuing cells. For r29a the rates were 2.05% and 4.07% on this selected population. The paired difference in the retained-minus-lingering gap was −12.99 points with a weekly 95% interval of −20.62 to −3.95. This result was weaker on the daily schedule, where the difference was +2.24 points with an interval of −6.84 to +9.28. The samples overlap. On separated daily cases 2,570 additional hits cleared and 2,442 continued. A tighter correction made very little difference to this population because it only checks r29a history. **Track earlier predictions from the revised forecast too.** Use these additional counts to guard against reducing errors on the original population alone. Keep release scoring on full sequences unchanged.

The Vibe records live in `$J/unified/models/continuation/echo/endpoints/{extra,fit,triplets}/report.json`. The missing `triplets/plan.json` on Vibe was reconstructed from the 357 signed forecast files, with site ordering and hour spacing checked. Its complete SHA-256 matched the original `cc787a3de7748d44370db43051bf9d43cadd24911471ffd37387941f1c2f1a73` before writing. Local raw scan availability differs by host, so do not create a fresh site selection for comparisons. All 730 related checks passed on Vibe with the existing NumPy warning.

```text
extra    235a7bd929a1319557c14d02c641d7150972f3d64525ed0b2261b1cead4fa685
fit      7ec831b8952f53fcd4dc1b37a170fe325848b0a6d26623de6ef94d93a695b89c
triplets 9319ba5750e052c5c6738d9cc7363a7c94befafbf4a0046962c3d520135cec91
```

## Does the earlier revised forecast have more rain moving in

Test an extra implication of the requested transition method while the Mac completes training. An echo should have a better chance of continuing at a given spot if more rain is upstream. Take **previous gentle forecasts** as well as r29a. At the final hour, follow each 6 km FART steering wind back one and two hours through the saved hourly native atmosphere. Interpolate velocity in space and time, including the half step. Sample 20 dBZ fractional coverage on the earlier 3 km forecast in 33 and 99 km windows. Compare the same point without transport, and with the steering direction reversed. Use the identical set of complete trajectories and neighborhoods on every arm, report excluded measurements, and count no outside data as dry. Measure whether these fields can sort continuing from cleared radar cells within a scene. Hold the number of final wet cells equal to the gentle version in each scoring subset. Include the final gentle and r29a intensities as comparison rankings.

Report initial hits shared by r29a and gentle separately from those found only by gentle. Use equal weights for informative scenes in AUC, credit ties fractionally and resample by week. Keep both 2025 and 2024 calendars, with the latter serving as an implementation cross-check. This diagnostic uses radar only in scoring and cannot itself generate maps. A gain should hold beyond fixed and reversed transport on both schedules before crediting steering. This is a different test from transporting relative humidity, or from the neural run using the pressure-level winds.

## Complete compromise forecasts at 08:23 UTC

The [full sequence evaluation](../scripts/fart_unified/continuation_maps.py) now uses the same two earlier r29a maps at **each** eligible decision, including the first hour of the evaluation windows. All four variants passed the daily pooled checks and all failed the no-increase rule for the false alarm share on the 24 main launches. The 3-per-1,000 cap is a separate check. No trade between these rules.

| F36–60 | 24 starts FSS gain | Equal area | False per 1,000 | False share change, pp | Daily FSS gain | Separated 2 h lingering / retention, pp |
|---|---:|---:|---:|---:|---:|---:|
| One half | +.01999 | +.00091 | +2.863 | +.042 | +.03278 | +2.07 / +1.07 |
| One tenth | +.01918 | +.00056 | +2.874 | +.113 | +.02957 | +.83 / +.17 |
| Predicted from area | +.01992 | +.00089 | +2.842 | +.032 | +.03288 | +2.11 / +1.03 |
| Rotated area control | +.01984 | +.00087 | +2.834 | +.036 | +.03271 | +2.07 / +1.00 |

At one tenth, the separation of continuing and clearing cases deteriorated in the separated group. A conditional area estimate added little beyond the half adjustment or the rotated map. Keep all four private. Scorecards are under `$J/unified/models/regional/fit/stay-*/report.json` and `$J/unified/models/pairs-matched/triplets/stay-*/timing/report.json` on Vibe.

## Wind direction and continuing echoes at 08:24 UTC

The [6 km transport](../scripts/fart_unified/supply.py) and [independent ranking check](../scripts/fart_unified/supply_score.py) measured earlier gentle coverage at 33 km on 24 launches. At F36–60, higher values correctly ranked a continuing echo above a cleared one with these frequencies. The last column gives the change in hits from using upstream coverage to sort the same forecast count as the final gentle intensity, with fractional credit for ties. This diagnostic uses a radar-defined sample. It cannot issue maps.

| Previous correct forecast | Covered / all hits with measured endpoints | Informative scenes | Fixed | Upstream | Reversed | Final gentle | Change in hits and paired 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| One hour, common | 22,447 / 30,746 | 75 | .4870 | .5078 | .4590 | .5032 | +194 [−49, +435] |
| One hour, additional | 6,183 / 6,963 | 90 | .4653 | .5236 | .4926 | .5142 | +8 [−38, +54] |
| Two hours, common | 7,682 / 29,882 | 45 | .4428 | .5654 | .4931 | .5594 | +88 [+1, +207] |
| Two hours, additional | 6,223 / 8,308 | 72 | .4621 | .5191 | .4927 | .5121 | −2 [−53, +50] |

On common hits at two hours the AUC gain was +.1226 over fixed [+.0473, +.2103] and +.0723 over reversed [−.0310, +.1649]. Only 25.7% of those initial hits had room for both trajectories and the full 99 km neighborhood. Earlier leads behaved differently. For F15–35 additional hits at one hour, upstream lost about 100 hits [−219, −6]. These are exploratory intervals across many comparisons. Replicate on 2024, check narrower footprints and protect early leads. No credit yet for wind direction as a reliable rule.

Vibe saved `$J/unified/forcing/fit/diagnostics/supply.json` at `7d37d0bda9e9e0c1f1e37ccb96209b178afe5ec7dafd964309513c5789f2ef4f`. The [tests](../tests/test_plains_storm_supply.py) include direction, variable hourly velocity, missing cells and matched counts. All 734 checks passed with the existing NumPy warning.

### Replication across machines

Both machines have the same signed native physics fields on the 24 launches. Comparing the full summary arrays found 909 differences out of 867,041,280 values. Every difference was one representable half-precision step. The largest absolute difference was .001953125. The mean absolute difference was 1.32 × 10⁻¹⁰. Preserve both hashes. Vibe's `$J/unified/cache-check/summaries-diff.json` has digest `b9f37c6c2952a8986e78d7c90568df0d5a386f5faa1c128c24a42ea1c634ed94`. No identical forecast claim follows from these numbers.

The M5 finished the first seven 2024 launches. At 08:20 UTC the eighth was only one forecast hour into 60 after several brief wakes. I interrupted that research process to release its 1.7 GiB scratch space and reassigned #8 to the M1 after #9–12. M5 training and earlier radar retrieval are separate and remained active. At 08:22 all six prior forecast archives were present on Vibe. Do not restart the M5 national loop until #8–12 are copied and verified there. Finish by validating all files and creating the receipt.

### Wind coverage sensitivity

Hold the original results fixed. Repeat the 33 km comparison requiring only the 33 km neighborhood around both trajectories, then around the upstream and fixed positions alone. Count any excluded cells in the overall denominator, and leave their gentle decisions unchanged. Within the included locations keep the final gentle count by scene. Use only complete 33 km windows, independent of measured radar. Show cells gained outside the 99 km criterion separately. Retain the reverse comparison only where both directions are available. Compare forecast counts and skill after removing each week in turn. Check both time lags and earlier and later bands, and verify the original paired 99 km mask and results exactly in the same pass.

## Changing the wind footprint at 08:28 UTC

The [second pass](../scripts/fart_unified/supply_extent.py) exactly reproduced all 24 launches on the original common area. The 33 km requirement admitted 16,093 of 29,882 late two-hour common hits with room for both flow directions. Earlier upstream coverage ranked continuing over cleared cells 56.91% of the time. Its advantage over reversed flow was .0808 [.0134, .1639], and over a fixed location .1592 [.0933, .2306]. The difference in hits from reranking the same gentle count was +135 [−12, +300]. Sorting and actually getting the best locations at a particular forecast count are distinct tests.

With no reversed path required, upstream coverage could be measured for 22,764 of 29,882 common hits (76.2%). The estimate was +187 hits [−69, +460]. Leaving one week out at a time gave +108 to +251. The 15,082 additional positions beyond the original area accounted for an estimated +100 hits [−102, +336] if ranked on their own. On two-hour *additional initial hits* the expanded test gave just +4 [−44, +54]. One-hour additional initial hits in the **earlier** band still lost 80 [−170, −4].

Keep this as an exploratory late-lead signal on the previously forecast area. Verify 2024, and test selecting forecasts without access to any radar-defined group before considering use. The conditional results do not establish a full-map improvement. Vibe `$J/unified/forcing/fit/diagnostics/supply-area.json` has digest `2bc44facde7c7cd02ef6402974fe319fc24711dad19adcf4a06020f43e11167c`. All 736 checks passed with the same import warning.

## Selecting what to keep without radar

Test the 33 km upstream measure as an actual final-frame ranking. Use both earlier forecasts at the start of a two-hour interval. The main group is locations where r29a and gentle **forecast** at least 20 dBZ, whether those forecasts are right or wrong. Let only the last gentle forecast's 5 to <35 dBZ pixels in that group compete. Leave F13–35, other locations, weak visibility and intense echoes unchanged. Reassign the same list of dBZ values within the eligible group in each frame. Average the rank of current gentle intensity and the rank of earlier gentle wet coverage with equal weights. Resolve equal scores in favor of the original intensity. Use no measured footprint, weather reports from the future or storm knowledge.

Compare fixed and reversed prior locations against upstream with both trajectories required. Also try coverage rank alone, then equal weights with only upstream required, and finally repeat that wider ranking in a separate group of additional earlier gentle forecasts. Keep the two populations' counts separate. These comparisons are diagnostic on radar-sized windows. A national version would need overlapping windows with smooth transitions. Freeze the resulting last frames before evaluating placement and timing versus gentle, with common and additional earlier hits fixed. Recheck r29a on the same frames. A positive result here would still require whole-sequence tests.

## Final frequency controls at 08:32 UTC

The [simple forecast-history test](#turning-the-frequency-control-into-maps) now has both complete 2025 reports, including earlier predicted maps for the start of every window. The M5 and Vibe hashes of both 2025 forecast histories agreed. The table shows F36–60 changes relative to r29a. Lingering and retention are percentage point changes.

| Calendar and method | FSS gain | Equal area | False per 1,000 | Lingering 1h / 2h | Retention 1h / 2h |
|---|---:|---:|---:|---:|---:|
| 24 launches, joint | +.02459 | +.00204 | +3.267 | +5.59 / +3.59 | +5.80 / +3.96 |
| 24 launches, relative | +.02088 | +.00198 | +2.759 | +3.63 / +1.62 | +3.61 / +2.18 |
| 24 launches, reversed | +.02430 | +.00211 | +3.215 | +4.21 / +4.35 | +4.43 / +4.75 |
| Daily, joint | +.03862 | +.00793 | +1.944 | +5.20 / +3.09 | +7.72 / +5.47 |
| Daily, relative | +.03643 | +.00848 | +1.717 | +3.32 / +1.42 | +6.48 / +4.29 |
| Daily, reversed | +.03840 | +.00822 | +1.916 | +3.71 / +4.28 | +6.53 / +6.13 |

All failed clearing in both main samples and the separated subset. Joint and reversed also failed the coverage cap on the 24 launches. The relative control still increased lingering by 4.43 and 4.49 points after one and two hours on separated daily cases. **Reject the history-only adjustment.** Higher absolute FSS does not establish motion skill when reversing the order barely changes placement. Keep this as a control for the neural models. Vibe reports are under `$J/unified/models/regional/fit/history-*/report.json` and `$J/unified/models/pairs-matched/triplets/history-*/timing/report.json`.

## Forecast-only two-hour selection at 08:34 UTC

[Selecting by incoming rain](../scripts/fart_unified/supply_maps.py) did help on the 24 historical launches. Each result below uses only the **final frame** of each F36–60 window. Unlike the earlier diagnostic, selection counts include every eligible forecast cell, even when the original forecast was wrong. All forecast histograms were preserved before measuring on radar. The observed subset can still have a different count. Timing changes in percentage points are relative to r29a, on the same initially correct r29a and gentle predictions. Higher retention and lower lingering are favorable.

| Rank used | FSS change vs gentle | Equal-area change vs gentle | FSS change vs r29a | Extra false per 1,000 vs r29a | 1 h lingering / retained | 2 h lingering / retained |
|---|---:|---:|---:|---:|---:|---:|
| Gentle unchanged | 0 | 0 | +.02155 | +2.742 | +.81 / +.62 | +.56 / +.66 |
| Same place | +.00027 | +.00041 | +.02183 | +2.767 | +2.26 / +1.19 | +.19 / +.59 |
| Reversed | −.00012 | −.00061 | +.02143 | +2.779 | +1.81 / +1.56 | +1.07 / +1.68 |
| Upstream and current ranks | +.00169 | +.00235 | +.02324 | +2.728 | +.62 / +1.16 | +.31 / +1.97 |
| Upstream rank alone | +.00263 | +.00436 | +.02418 | +2.736 | +.25 / +1.50 | +.67 / +2.24 |
| Upstream and current, wider sample | +.00089 | +.00145 | +.02244 | +2.631 | −.08 / +1.20 | −.82 / +1.84 |
| Wider, including added echoes | +.00080 | +.00172 | +.02235 | +2.617 | −.15 / +1.17 | −.82 / +1.84 |

On common trajectories the paired FSS gain over gentle was +.00169 [.00057, .00313] and +.00263 [.00090, .00446] with upstream alone. Their equal-area changes were also positive in the weekly intervals. The wider interval for FSS spanned zero, as did both variants' two-hour separation intervals. Extending to additional initial echoes increased their two-hour lingering from +30.01 to +30.48 points. **Do not extend to that population by default.** These are multiple exploratory comparisons after inspecting the same 24 development launches. Repeat without changing definitions on 2024 and evaluate all hours. No rollout.

Vibe froze forecasts `d2b71d1ee59c47cc79ac18e457d815cacbe7a01c46dd36b5d737f55e1283c54b` before verification `75e5dbc25cb40cd2a46494f85148481091ecfe99bf882848274e41032c75c68b` under `$J/unified/forcing/fit/supply-forecasts/`. All 739 tests passed including [forecast population, ordering and protections](../tests/test_plains_storm_supply_maps.py) with the existing NumPy warning. Vibe checked 240 public files and 15 companions against r29a at 08:31 UTC.

### Whole-window wind test

The first two **gentle** predecessors before a window have not been saved. The corresponding **r29a** predecessors are available. Test the full-window variant explicitly on those original forecasts first. At F36–60 only, use the forecast from two hours earlier and require that it predicted 20 dBZ at the same position. Rank visible, non-intense gentle predictions using the same 33 km previous forecast fractions. Every earlier and new map is from the same issue. Use fixed and reversed comparisons, the equal mixture, the pure upstream rank, and the wider footprint with the equal mixture. Also test the identical r29a-based rules with FART's projected 700–500 hPa steering from the original station-based forecast on all calendars including separated days. Check each full scorecard against r29a with the original release rules. If needed, distinguish a difference caused by changing the initial forecast from one caused by the earlier hours or the velocity source. Do not allow missing trajectories to supply a dry forecast.

### Counting actual new support

After freezing the native initiation maps, follow each arm from its probability change through the two blend steps and the final map. Record the supported and originally unsupported 20 dBZ counts and the count when radar was clear one hour earlier. Require known radar at both ends of an onset and never cross a window. Keep counts of newly reachable, lost, added and removed pixels against the unmodified matched parent. Use the original 80 dBZ optimistic draw with the actual weather penalty as an intermediate upper bound. A higher probability alone may not lead to a forecast. Check whether the new selection finds more measured rain or simply increases coverage. No forecast data changes during this audit.

## Native data complete on Vibe at 08:40 UTC

Both sets of historical physics are complete. The M1 finished #8 through F60 at 08:39:33 UTC and packaged its last 112 three-hour sequences at 08:39:41. Each of the 12 launch records passed the native archive checks on Vibe. The combined 2024 physics receipt is `2ce46c1113dcbda03d76ce668736b072183e8174459d72ccbd5ab68d13150a67`. Vibe independently pooled all columns from 5,505,024 native locations, with 1,940,736 sampled by the center scheme. Summary receipt `e26ed5e4a9e2cdf454c80e3462ecf0768c82b9867d392c248891eb28dd82d263`. These counts include repeated positions across scenes. Wait for the M5 transfer, check the same 12 physics receipts, and use its own pooled feature digest for neural training.

The M5 saved a training radar inventory covering 19,497 of 19,588 earlier observations with SHA-256 `89b58a42edd0e821857790fb77f45e709727e709ba53c6732d450d6c3bd63996`. The file count matches Vibe. Audit the paired observations on the M5 as a separate step before comparing neural variants. With the lid closed, the Mac has mostly been active for brief periods. M5 weights have not been promoted.

[Pressure wind transfer](../scripts/fart_unified/wind_archive.py) keeps the exact projected float32 column winds for [the whole-window comparison](../scripts/fart_unified/wind_rank.py). The [dry-support audit](../scripts/fart_unified/formation_reach.py) runs **after** the initiation forecast receipt exists. Its `after_allocation` count is a ceiling under the actual tendency and neighborhood corrections. Compare with `issued20` and `new20_outside_parent`. All 746 tests passed with the pre-existing import warning, including [constant-wind equivalence, missing and future winds](../tests/test_plains_storm_wind_rank.py) and [support accounting](../tests/test_plains_storm_formation_reach.py).

## Replication of the last hour on 2024 at 08:43 UTC

The **two-hour** ranking signal showed up in the 12-launch schedule too. At 33 km, 8,885 of the 10,027 initially correct shared wet cells had room for both directions. Across 29 informative scenes the upstream AUC was .5274, a gain of .0854 [.0229, .1632] over reversed and .0551 [−.0505, .1643] over fixed. That translates to about 31 additional hits [−39, +119] at the same gentle count. The one-hour common result was about −8 hits [−147, +115]. For additional initial gentle hits the two-hour estimate was −14 [−33, +1].

On final-frame **forecast-only** decisions, equally mixing current and upstream ranks improved FSS by .00021 [−.00087, .00118] and equal-area FSS by .00076 relative to gentle. Upstream alone improved FSS by .00080 but lost 2.06 points of one-hour retention and 1.90 points at two hours against r29a. The equal mixture lost .74 and .80 points of retention. The wider, upstream-only footprint with equal weights lost .00148 FSS and 2.04 points of two-hour retention. Both fixed (−.00057 FSS) and reverse (−.00239) ranked below the equal mixture again. Keep the direction finding separate from the decision to use it. Forecast-only verification on 2024 does not yet support using wind alone or widening that footprint.

```text
Vibe $J/unified/forcing/extra/
diagnostics/supply.json        88f582e6c0e9259b807eb2e9154c0a539f97cbb0360f7ad3065052e76feb0572
diagnostics/supply-area.json   880942d24bfb8c7f19ba5f5cb504b081c3477b4cb0845af84187bc44174d03a6
supply-forecasts/receipt.json  780c815bb019e5b864919ae1d9707769d988e4b060ea09137597d31259cc42e7
supply-forecasts/report.json   e3b383963199477b9ac309a43dcdd04d148278ce2a522d187366da3490e9da87
```

## Whole-window results on 36 launches at 08:48 UTC

The [two-hour forecast selection](../scripts/fart_unified/wind_rank.py) changes only the locations of existing predicted intensities at F36–60. All three frames in each window use r29a at lead minus two. The control is the unaltered gentle forecast. Positive lingering is harmful, positive retention is helpful. Scores are differences from r29a.

| Year and method | FSS33 | FSS99 | Equal FSS33 | False / 1,000 | 1 h lingering / retained, pp | 2 h lingering / retained, pp |
|---|---:|---:|---:|---:|---:|---:|
| 2024 gentle | +.02166 | +.03409 | +.00312 | +.459 | −.94 / +.16 | −.92 / +.02 |
| 2024 half upstream, half current | +.02041 | +.03380 | +.00104 | +.475 | +.33 / −.75 | −2.29 / −.86 |
| 2025 gentle | +.02048 | +.03641 | +.00134 | +2.779 | +.35 / +.28 | +.56 / +.66 |
| 2025 half upstream, half current | +.02021 | +.03604 | +.00040 | +2.791 | +.07 / +.65 | +.12 / +2.02 |

Both half-upstream results passed the main scorecards. The 33 km intervals were [.0051, .0452] for 2024 and [.0094, .0333] for 2025. **The additional wind step cost placement versus gentle in both years.** It helped timing on the 24 launches and lost some retention on the other 12. Reversing wind failed retention on 2024, while the wider footprint lost equal-area skill on 2025. The 6 km flow here is the mean of levels 2 through 7 of the fine solver. The explicit 700–500 hPa pressure wind is a separate experiment. Its inexpensive archive covers the daily schedule. The 357 daily launches lack full 6 km integrations. Do not attribute the pressure result to the 6 km variant or imply a pass on separated daily dates from this table.

### Before interpreting the wind effect

Check how far real radar echoes moved within each window and how far the forecast moved its own echoes. At one and two hours, compare the current 33 km wet fraction with earlier wet fractions at the same location and upstream. Compare reverse, half and 1.5 times forecast flow on a second common footprint. Center both fields within the same footprint in each scene to remove effects of different regional coverage. Require real coverage in both earlier and current windows, a valid wind path and identical locations across fields. Use the same observations only for verification. A high correlation between two forecasts can reflect stuck echoes. The direction and speed comparison against radar matters more than a high absolute forecast correlation.

### Native signal on 2024

Vibe measured 421,999 of 672,778 observed wet cells in originally unsupported F36–60 areas (62.7%). After a clear hour 156,674 of 8,211,386 unsupported cells turned wet (1.91%). Same-site deep humidity AUC was .51865 for the center and .52042 for the peak, difference +.00177 [−.00032, +.00442]. At the same hour across sites that change was −.00023. The peak of low-level moisture convergence gave +.00965 [−.00018, +.02401] across sites but −.00341 [−.00965, +.00185] within a site. No dependable new local ranking signal yet. Following humidity for two hours in moving air gave .4304 AUC for distinguishing continued echoes from clearing, versus .4815 at a fixed position. With 34 contributing scenes, the difference interval [−.1533, +.0911] spans zero. See Vibe `$J/unified/forcing/extra/diagnostics/`, including `all.json` (`df25ae27c0b85741f8fe05035130324718669f514c21921818da6742664a39ca`) and the [humidity test](../scripts/fart_unified/parcel_score.py) (`8bd47d315f3e249ae89bf8d29b08c33df61fdeeac66f34370666631b657025ba`).

## Measuring actual displacement at 08:54 UTC

The [direct comparison](../scripts/fart_unified/component_effect.py) independently reconstructed FSS and fixed-hit timing for both gentle and the two-hour 6 km blend. On a three-way equal area of 203,637 cells in 2024, using upstream ranks lost .00206 FSS and 224 hits. In 2025, with 447,204 cells, it lost .00094 and 31 hits. The paired intervals on equal-area placement include zero for both calendars. Changes in raw FSS were −.00125 [−.00322, −.00006] and −.00027 [−.00117, +.00069]. Against gentle on fixed r29a hits the wind step changed two-hour lingering / retention by −1.79 / −1.00 points in 2024 and −.36 / +1.28 in 2025. Vibe receipts in `$J/unified/component-effects/{extra,fit}/flow6.json` start with `e2975ad6d9f0` and `0c28e95c13c4`.

[Motion verification](../scripts/fart_unified/flow_alignment.py) correlates the **same source** one or two hours apart, after centering its 33 km wet fraction separately for each time within the matched part of the scene. The sources are measured radar, r29a, gentle and the half-upstream blend. At the final F36–60 frame, require a measured center and at least 75% of each neighborhood observed. Every interpolation weight and wind trajectory must be valid. The original forecast stays sealed throughout. The last two columns below are comparisons of a forecast with its own history. They do **not** measure forecast accuracy.

| Year, lag | Pixels retained across all five velocities | Radar fixed | Radar following wind | Radar reversed | Radar half speed | Radar 1.5× | r29a following wind | Gentle following wind |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2024, 1 h | 51.0% | .563 | .644 | .381 | .626 | .608 | .794 | .757 |
| 2024, 2 h | 23.8% | .315 | .333 | .147 | .329 | .322 | .600 | .534 |
| 2025, 1 h | 46.9% | .541 | .601 | .353 | .599 | .548 | .773 | .746 |
| 2025, 2 h | 21.0% | .299 | .323 | .205 | .327 | .296 | .707 | .576 |

On the larger footprint requiring only fixed and upstream, the radar one-hour gains were +.085 [.021, .133] and +.076 [.042, .114] respectively. At two hours the gains were +.039 [−.071, .114] and +.079 [.030, .134]. Nominal and half-speed radar intervals overlap in all four comparisons. The original forecast has stronger two-hour wind-following correlations than radar. Differences in wet coverage, storm population, forecast smoothing and radar gaps may affect these values. Check area-matched fields before attributing this entirely to decay. File digests under `$J/unified/steering/{extra,fit}/flow6-alignment.json` are `3d200f102c80171deac906ed94899999e12b0ae0fd514f4f2b7e1a1f4f9d0162`, `44beaa83c423d2948c747bb9f40afbcb5cf1c26a8271aaee5d31ea5605ce6f8a`.

The first diagnostic stopped on a three-hour mask shape check. The archived mask has one plane per window. Each hourly plane is now required to match before reducing to that shape. The [six motion tests](../tests/test_plains_storm_flow_alignment.py) cover wind units, missing support, direction, constant fields and window alignment. The full related suite passed 752 tests with the existing NumPy import warning. Mounted r29a passed 240 file and 15 companion checks at 08:53 UTC.

### Native conditional survival check

[Survival comparisons](../scripts/fart_unified/continuation_score.py) used four 2024 folds and forecasts on the 24 launches in 2025. Among late shared hits the two-hour AUC for physics / rotated physics was .4630 / .5141 on 2024 and .4921 / .4991 on 2025. At the exact common forecast count the physics arm lost 137 hits and 190 hits respectively. In the actual map test the 2025 physics arm gained .01987 FSS vs r29a, +.00091 equal area and +2.830 false cells per 1,000, but false share rose .028 percentage points. Rotation produced almost the same results. The humidity-only version also failed false share. All passed the 2024 scorecard. **Reject this conditional adjustment.** This test used individual native signals for existing echoes. The pre-generator initiation comparison is still separate. Vibe weights receipt `e6d634305352547f4e1708baead9e956af131c37da497f68188cd2cb6c22d50e`. Results under `$J/unified/models/regional/{extra,fit}/stay-{humidity,physics,physics-rotated}/report.json`.

### Coverage controls for motion

Use the larger forward footprint. Keep two independent checks. First, in every scene with at least one 20 dBZ pixel per source at both times, reduce all four sources to their common minimum count at each time using the existing intensity tie rule. Also compare the untouched subset where counts across sources differ by at most a factor of two at each end. Both select on storms, so report sample size. Second, trace each valid endpoint upstream to a location at which radar and all forecasts actually agreed on rain, and compare the fraction still wet at the endpoint in untouched maps. Check the same-location case separately. This compares the same starting hits within each direction. No such masks or information will be supplied to the generator.

## Tracking the same storms at 08:58 UTC

The [coverage check](../scripts/fart_unified/flow_matched.py) reproduced the earlier correlations exactly before doing the two additional comparisons. It uses only the existing issued forecasts, with no path back to training. Weekly intervals below group by valid time.

| Year, lag | Windows with wet area at both ends | Equal-area correlation, radar / r29a / gentle | Shared upstream hits | Wet at destination, radar / r29a / gentle / blend |
|---|---:|---:|---:|---:|
| 2024, 1 h | 69 | .581 / .781 / .772 | 9,626 | 69.3 / 67.4 / 67.9 / 70.2% |
| 2024, 2 h | 66 | .386 / .560 / .547 | 7,155 | 64.2 / 55.1 / 55.5 / 57.7% |
| 2025, 1 h | 153 | .538 / .650 / .641 | 23,117 | 69.7 / 52.0 / 54.4 / 56.2% |
| 2025, 2 h | 147 | .304 / .437 / .431 | 14,295 | 66.0 / 40.9 / 43.8 / 45.9% |

Reducing all sources, including radar, to the same number of strong returns still left stronger correlation in r29a. For the 2025 two-hour test the difference was +.133 [−.039, +.364]. The restriction to naturally similar areas left only 4–19 windows. These estimates are too uncertain for a choice of speed or decay.

**Tracking the same starting hits changes the interpretation.** Among 14,295 endpoint samples with radar and all forecasts wet at the two-hour departure point on 2025 dates, 9,439 still had observed rain. The r29a rate was 25.1 percentage points below the observed rate [−38.1, −4.2]. Even the blend was 20.1 points low [−32.3, −1.2]. These are frequencies, not detection rates. R29a forecast rain on 40.1% of those continuing cells, but also on 42.6% of those that cleared. For 2024 the blend bias was −6.5 [−20.2, +9.3]. This sample conditions on earlier forecast success. Its upstream accuracy is unknown when making a forecast. Applying a generic lifetime reduction to all echoes risks losing still more continuing rain. The [latent transition training](../scripts/fart_unified/path_model.py) is designed to estimate probable earlier hits using only forecast inputs and to average across uncertain prior states.

Vibe `$J/unified/steering/{extra,fit}/flow6-matched.json` receipts are `0928bb4512760d64438f6c49d6a51a0be3e0328cc506c98a42881722844a296a` and `64273baebb8f188d06a9e87928f5b58097ab6dd6c261f4eb3945a6b90dd99cb6`. [Coverage tests](../tests/test_plains_storm_flow_matched.py) include missing upstream paths, exactly 20 dBZ, shifted fields and the measured-only equal-area trim. All 756 related tests passed with the existing import warning.

## M1 comparison registered at 09:01 UTC

The M5 retains the large weather, initiation and paired wind experiments. Use the M1 to check one smaller question in parallel. **Does the 3 km structure within each 12 km training square help distinguish a real earlier echo and continuing rain?** Keep the M5 experiment intact. Use the same FART launch's two earlier original forecasts as inputs plus lead and time. No measured radar as input. Train on the 2020–23 labels, stop on the first half of 2024, leave 72 hours after the cutoff and check the second half of 2024 before any 2025 scoring. Exclude F13–14 where two earlier post-handoff maps are unavailable. Expect 16,650 F15–60 examples on 1,720 launches. Use Vibe's independently audited 2020–24 states. Count missing scans as unknown at each time.

Compare two versions of the same network with identical optimization, initialization and randomly ordered batches. Both see summary statistics of the forecast, including frequencies of weak, moderate and strong echoes and intensity. The second also sees the positions within each 4×4 group of 3 km pixels. Estimate earlier observation and endpoint joint frequencies with missing scans masked. Check forecast probability error, agreement at 33 km and 99 km, and whether spatial structure improves the distinction between clearing and survival in areas with forecast wet origins. Compare against reversed forecast history at inference. Promote no maps from this diagnostic alone. The test uses no 2026 observations.

### Portable comparison at 09:10 UTC

Vibe [recovered 16,650 pairs](../scripts/fart_unified/detail_archive.py) with 10,272 late leads. Verified the exact 2020–24 inventory before packaging. It occupies 44,121,752 bytes as 43 chunks and two manifests, receipt `742ebf8f158cb0f8f8799dedbb75839796d220c011adecd796cb71622c05c37c` at `$J/unified/detail/train/receipt.json`. The M1 independently verified this and the reader versions. There are 13,072 training, 1,795 early stopping and 1,747 later check examples. The remaining 36 fall in the exclusion band. The separate M5 training calendar also includes 7,648 F04–12 and 215 F13–14 examples. Radar remains a training target or verification observation throughout.

The [small model](../scripts/fart_unified/detail_model.py) sees means, maxima, frequencies and available coverage for each 12 km square plus lead, UTC hour and annual phase. The detail arm also sees where 3 km intensity and threshold values depart from the square mean. The dilated convolutions cover 180 km. The two fitted distributions share one current probability with conditional probabilities for each earlier wet state given the endpoint. Use their product to recover the earlier-and-current probability. [Training](../scripts/fart_unified/detail_fit.py) uses three seeds, 10 epochs maximum and three-epoch early stopping. The same initial probabilities and optimizer apply to both. The [subsequent check](../scripts/fart_unified/detail_score.py) averages the joint distributions before estimating persistence. Conditioning on a measured earlier hit is verification only. Positive current ranking and probability gains are needed before using the added detail in a map. Use this check to decide whether to proceed to 2025, never to promote.

M1 started at 09:05 UTC. A synthetic three-step test with GPU fallback disabled returned the same initial CPU and MPS loss for each arm. The Vibe suite passed 766 tests with the existing import warning, including [ten additional tests](../tests/test_plains_storm_detail.py). On the M1, the log is `$J/unified/logs/m1-3km-fit.log`. After completion, verify the pinned receipt in `$J/unified/detail/models/` with `$P -B -m scripts.fart_unified.detail_score "$J" "$pin"`. Keep the M5 study separate.

## Pressure wind selection on 2024 at 09:10 UTC

The M5 produced all three velocity exports at 08:47. Vibe received 2,064 late 2024 pressure fields from 12 launches and verified the full inventory against `92869f549d12e9dce247d92333de430ea534d16fa4e15b9751743cacb9db9aef`. The 2025 and daily transfers still need completion and digest checks. The M5's SSH session for training timed out after the first logged evaluation. Verify the process and weights before any resume. It can keep executing during wake windows after the shell disconnects.

**None of the pressure-based reordering rules passed on 2024.** Against r29a the half-upstream version gained .02064 FSS33, .00101 equal area and added .480 false per 1,000. Two-hour lingering fell 1.97 percentage points, but retention fell 1.46 points, exceeding the one-point tolerance. At fixed counts relative to gentle alone it lost .00212 FSS [−.00478, −.00039] and 261 hits. Even though the one-hour radar correlation improved from .566 to .635 when following wind, this alone cannot justify using the rule. Among 7,201 shared two-hour upstream hits, radar remained wet 61.8% of the time versus r29a 48.9%, gentle 49.2% and the blend 52.2%. Directional coverage differs from the 6 km sample. The full comparison belongs with 2025 and the separated daily cases. Do not use this pressure rule alone as a release.

Vibe files under `$J/unified/` include `models/regional/extra/level-wind/report.json` (`b81676fd9be3`), `component-effects/extra/level.json` (`63c4d6c08765`) and `steering/extra/level-{alignment,matched}.json` (`f85765f54fae`, `2f70f21797fb`).

## Pressure winds on 2025 at 09:22 UTC

The complete 2025 wind archives reached Vibe and passed verification, `f3fc2dee59628d5941b5a3aaf6ac426c9093044bbf9955f6647ef6e04b19059f` for 24 launches and `8e0ae96d80f771f40e19f349163c3f0f255265c5ed1609d6f2d3d6542eaba216` for 357 starts. The [same model-only rank rule](../scripts/fart_unified/wind_rank.py) was applied to every late lead. A pressure trajectory needs a complete 33 km footprint. The common sample requires coverage in both directions. The wider sample needs only the upwind path and original cell. Lower extra false, lower lingering and higher retention are better.

| Pressure wind ranking at F36–60 | FSS change | Equal area change | Extra false / 1,000 | Two-hour lingering / retention change (points) |
|---|---:|---:|---:|---:|
| Half current and half upstream, 24 | +.02070 | +.00168 | +2.777 | +.15 / +1.72 |
| Same, daily | +.03556 | +.00691 | +1.768 | −.23 / +2.43 |
| Same, separated | +.04481 | +.00674 | +2.006 | +1.22 / +4.11 |
| Upstream only, 24 | +.02051 | +.00158 | +2.782 | +.38 / +1.89 |
| Same, daily | +.03548 | +.00677 | +1.777 | −1.56 / +2.81 |
| Same, separated | +.04454 | +.00622 | +2.017 | +.36 / +4.52 |
| Half and half, wider sample, 24 | +.02008 | +.00121 | +2.685 | −1.13 / +1.65 |
| Same, daily | +.03513 | +.00699 | +1.739 | +.11 / +2.72 |
| Same, separated | +.04410 | +.00608 | +1.991 | +.91 / +5.59 |

**The upstream-only and wider variants cleared all three pooled 2025 summaries.** On calibration 2024 they lost 3.00 and 2.20 points of continuing rain, respectively. Upstream only also left 1.22 points too much stale rain after one hour. Keep them as private challengers and check lead bands, week sensitivity and dependence on the arbitrary cutout edge before considering any move toward a national version. On the main common sample, the extra gain over gentle alone was +.00022 [−.00045, +.00109] FSS on 24 starts, −.00025 [−.00075, +.00026] daily. Both intervals contain zero. Its separated two-hour lingering still missed the one-point limit. Evidence under `$J/unified/component-effects/{fit,triplets}/level.json` (`dd5bda97d711`, `edcfae3ea8f7`).

## 3 km detail on the M1 at 09:22 UTC

All six fits and validation completed. Vibe verified the six weight files against the M1 training receipt `a12f3e605d2ad46d00dba2db1c8ab51ecbdafe9e926480b6e672f51e5c372ced` and validation `9f3a7a88a7793be78e1759903d833d533e7f63009d367b9e7f4b24c00d033053`. On 1,074 late endpoint scenes over 26 later 2024 weeks, 3 km detail reduced current Brier error .042032 → .041966, change −.000066 [−.000147, +.000010]. Within-scene ranking AUC improved .56374 → .56822 [change +.00014, +.00803]. Soft FSS fell .00362 at 33 km and .00536 at 99 km. Reversing the order of the two earlier maps removed just .00106 AUC. The distinction between correct and reversed history needs independent checking.

When the prior forecast and radar were clear, the estimated new-echo ranking improved .01551 at one hour and .01157 at two. After a confirmed hit, one-hour survival AUC fell .53565 → .50724 and two-hour survival Brier error rose .00351. **Do not change the maps.** The earlier and later 2024 windows are development. Apply the six frozen weights once to the endpoints of the 2,688 and 2,835 2025 sequences. Check the separated daily subset as well. Test conditional scores against the same observed subsets, and separately test the current probability in places an actual forecast can identify as previously dry. Compare correct history with reversed time and reversed positions within fully known 12 km blocks. Hold the original r29a forecast history and the clock fixed. Check whether the benefit survives in the 5–35 dBZ range available for a location change. No verification measurements can enter prediction or a proposed placement rule.

## Development replication of 3 km history at 09:28 UTC

**No map change.** [Pack the history](../scripts/fart_unified/detail_bundle.py) on Vibe with `$P -B -m scripts.fart_unified.detail_bundle "$J" "$group"` for `fit` and `triplets`. Vibe and M1 share verified copies of `$J/unified/detail/{fit,triplets}/`. Only two earlier r29a fields and the clock go into prediction. The separate verification file holds the radar observations, calendar split and locations where the gentle forecast had 5 to under 35 dBZ. The [M1 comparison](../scripts/fart_unified/detail_transfer.py) used `$P -B -m scripts.fart_unified.detail_transfer "$J" "$group" "$pin"` for each. It froze 112 and 119 forecast batch digests before opening verification and reproduced every digest on a second pass. This avoided writing about 7 GB to the laptop. The extra control reverses the positions in complete four-by-four blocks and leaves the earlier times in order. All 774 tests passed, including [eight transfer checks](../tests/test_plains_storm_detail_transfer.py). The existing NumPy import warning persists.

| Late 2025 development sample | 24 starts | 357 starts | Separated daily |
|---|---:|---:|---:|
| Final F36–60 maps | 1,392 | 1,693 | 811 |
| AUC of current probability with detail | .53430 | .54477 | .53881 |
| Change from coarse | +.00032 | +.00397 | +.00504 |
| Change from reversed time | +.00087 | −.00022 | +.00312 |
| Change from rotated subpixels | +.00180 | +.00317 | +.00522 |
| AUC change if both previous forecasts were dry | +.00001 | +.00283 | +.00395 |
| AUC change if both were dry and the map permits a change | +.00186 | +.00537 | +.01201 |
| AUC change if either previously forecast rain | −.00029 | +.02982 | +.03134 |
| Conditional new rain AUC change after one hour | −.00068 | +.00363 | +.00636 |
| Conditional survival AUC change after one hour | +.01326 | +.03203 | +.03528 |
| Soft 33 km FSS change | −.00930 | −.00712 | −.00620 |
| Soft 99 km FSS change | −.01127 | −.00958 | −.00867 |

The late 2024 onset advantage disappeared on the 24 launches. All three intervals on previously dry and movable cells span zero. The improvement among earlier forecast echoes had a positive interval in the daily sample [.00228, .05123] and separated subset [.00390, .04985], with only 120 and 47 informative scenes. The effect was absent on 24 starts [−.01823, +.02403]. Even with its relative one-hour gain the daily conditional survival AUC was .45586, below chance. Soft spatial skill was worse in both sizes in all three cohorts, with paired weekly intervals below zero throughout. The amount and timing tests on actual maps remain separate. Avoid using the finer-detail network alone to allocate wet area.

| Artifact | 24 starts | Daily |
|---|---|---|
| Pack receipt | `c9f5e8c83600605ea3840ebd4cdcab2ca3177241dbe4054ef3dc98e3ce8ee8bb` | `e3f459fa32f27b139e01263c4dc964d7cbd9e1c19dddf38be43978fb57a47182` |
| Prediction hashes | `4e6e25c3a686` | `a62357299a6e` |
| Report | `f63232a0dad69b06bcfc5db9e858450738ca455fc3b250209ffd953bb0958af9` | `d59348a87282509b8f6ea10b64179166fa29fc60f092a56476befafcbe757561` |

### Pressure wind controls across lead bands

On the 24 launches, both upstream-only and wider variants retained the original +3.606 false cells per 1,000 clear at F24–35. At F48–60 they added 3.461 and 3.380 respectively, even though their pooled late numbers remained inside the owner's limit. Their false alarm ratios also rose .00194 and .00039 at F36–47. Daily F48–60 false changes were smaller at +1.298 and +1.266. Keep the pooled decision and the band concerns visible together. In the separated late two-hour check, upstream only had 9 net additional stale cells among 2,504 cases. Wider had 23 among 2,527. Removing one valid week at a time raised the worst change to +3.24 and +3.32 points. In 2024 upstream-only retention was lower by 136/4,537 and wider by 103/4,685. M1 and Vibe training data remain separate from these tests.

The pressure-wind verification also followed shared upstream hits. Using just cases with coincident measured and predicted earlier 20 dBZ echoes two hours upstream, 65.81% of 11,815 destinations were wet on the 24 starts, versus 33.80% predicted by r29a, 37.49% by gentle, 39.97% by the half blend. On the daily sample, the same rates among 8,895 matches were 53.14%, 38.46%, 39.99% and 42.46%. With equal wet counts the daily two-hour correlation following the wind was .292 for radar, .452 for r29a, .430 for gentle and .479 for the half blend. These measure different things. A model can carry its own echoes too coherently while missing many of the locations where real storms continue. Pressure tracks have limited coverage near the edges of the 384 km examples. Keep missing wind paths unknown. See `$J/unified/steering/{fit,triplets}/level-matched.json` (`b12e93a9af94`, `44f81a170534`) and `$J/unified/timing-stability/level-{only,forward}.json` (`7e2701741b68`, `5a56988f9f6c`).

The [timing paths](../scripts/fart_unified/timing_paths.py) explain the modest net differences. For the upstream-only separated sample, forecasts wet again after an hour's gap contributed +22 stale echoes while uninterrupted echoes contributed −13. The wider variant had +14 and +9. On 2024 the lost continuing echoes split −86 after a forecast gap and −50 uninterrupted for upstream only, −64 and −39 for wider. These are changes versus r29a in each rule's common-hit population. Check fixed initial hits before attributing differences to a particular change. Files are `$J/unified/timing-paths/level-{only,forward}-{extra,fit,triplets}.json`. The daily reports start with `ad89dde7e40f` and `bd5d2cc05ede`.

## Locally limited coverage and wind experiment registered at 09:32 UTC

A whole-cutout rank depends on an arbitrary 384 km boundary. To test whether the wind gain survives with only nearby changes, freeze a comparison that allows exchanges up to 33 km from each donor. Keep the calibrated gentle forecast as the parent. Compare the following on 2024 first, then repeat the same analysis on both 2025 sets.

- Reduce one quarter of the local increase beyond two forecast wet cells per 1,000 valid in moving 99 km squares. Use a soft 20 dBZ transition, a maximum 3 dBZ adjustment and the interval between the two maps where gentle increased a sub-20 dBZ r29a cell. Never brighten an echo or create or erase a 5 dBZ footprint in this step. The two-cell allowance is a test of sensitivity to expansion. It gives no guarantee on measured false coverage. Measure the actual changes after forecasting.
- With this coverage rule fixed, compare a stationary history, two-hour wind and a blend weighted two to one toward one-hour wind. Also run the two-hour wind by itself on the unchanged gentle area. Compare to gentle alone. Use the same eligibility and masks for the history arms. Use these tests to distinguish an amount change from a change in placement.
- For placement, require original FART rain two hours earlier, present 5 to under 35 dBZ echoes, and complete nearby 33 km windows for both pressure-wind paths and the stationary control. Rank locations by the upstream fraction plus current intensity scaled over the 30 dBZ range. Only transfer intensity to a higher-ranked dry cell within 33 km when the donor and recipient prefer each other. Prioritize gain divided by one plus distance in grid cells, with deterministic ties and two simultaneous passes. A cell can take part once. Conserve every intensity and wet count of the input to this step. F13–15 and 35 dBZ and above remain protected throughout. Apply the area control from F16 and the pressure correction from F36.
- Test locality with a crop and a synthetic translation. Compare real input changes across the edge of smaller cutouts. Measure the number of edits, travel distances, the known support and survival effects on fixed r29a hits. No promotion on this diagnostic alone.

## M1 native dry-area test registered at 09:40 UTC

The M5 comparison tests an initiation adjustment around an established prior. The independent M1 diagnostic asks a separate question. Can physics, the original pre-drawing dry fraction, terrain and the clock rank where unsupported rain will form without depending on the intensity generator or the matched neural prior? Test predictions before drawing. Use identical supervision and trainable parameter counts. Include the three heads for unsupported rain, unsupported rain following a clear observation, and all rain. Earlier measured state determines which training loss applies. It never enters the predictors.

Use the 12 starts of 2024 for fitting and checkpoint choice. Split months into three interleaved groups, giving each fit eight starts for training and four for epoch choice. Use three paired seeds, one per split, with patience three and a maximum of 12 epochs. Keep 2025 solely for checking the frozen ensembles. Report paired intervals across the 24 2025 starts. Many grid cells share an atmosphere, so do not use them as independent replicates. Keep later years closed.

Compare dry fraction and clock, center columns, native patch tails, and tails with terrain. Compute a wind projection on surface slopes in the native 6 km solver coordinates. Include slope size and interactions with local solar time. Use a matched location control reversing the slope field across valid positions while keeping local wind, clock and weather fixed. Compare the wide terrain arm at about 180 km with an otherwise equal local arm. Test within-scene ranking loss against the same model using likelihood alone. Score 20 dBZ Brier error and paired ranking among same-issue cells within the same site and across sites at the same hour. Count observed onsets separately. Evaluate any map effect only in a separate matched replay with the original false coverage and lifetime rules. No use of HRRR or other external models.

## Storage, label inventory and operating state at 09:47 UTC

- Both Macs and Vibe initially held the same 20 overlapping raw 2025 physics archives. Vibe verified all 24 2025 and 12 2024 archives including individual SHA-256, byte count, method and launch metadata. The M1 verified all 20 overlapping 2025 and 5 overlapping 2024 files. The M5 verified the 20 originals, their complete summary sets and both preservation manifests before removal. Only 20 third copies made for this research were removed from the M5 (`$J/storm/fit/physics/<issue>.npz`, 2,205,931,825 bytes). Free space initially rose by only 382 MB, so check actual headroom and keep the 24 GiB research minimum. Do not use the nominal byte total as available capacity. No public forecast, training feed, retained forecast archive or Mac power setting was changed.
- All 24 forecast and 12 calibration solver inputs remain available on Vibe. The M5 retains the 2025 metadata, four other raw launches, the complete 2025 pooled archive and all 12 calibration launches. The reader for the M5 neural experiment uses the pooled files and checked source receipts. To rerun raw physics diagnostics on the M5, restore the corresponding files from Vibe under the same relative directory. Select only the 20 issues in `$J/unified/cache-check/physics-m5-fit-offloaded.json` on the M5 (`6f88c857c6d8`). Verify them against `physics-preservation.json` (`1dee20a55533`) and the individual solver metadata. The M1 list is `physics-m1.json` (`100ba7de969d`), and the pre-removal check is `physics-m5-fit-duplicates.json` (`dec34850f3ca`).
- The M5 reported the lid closed and made progress in short wake periods. The audit of 1,728 training endpoint files completed at 09:34:49 UTC, `657bebf66528731afc2b3bdd5f549ed76e6b302e98392372fd503a031d472a4f`. Compare its counts with Vibe before using earlier measured states as training labels. The training and pooling logs were still progressing. Check the actual process list before recovering from SSH disconnects.
- Vibe rechecked all 240 r29a files and 15 companion checks at 09:35 UTC. Weather, publisher and web services remained active. Six finished forecasts and a seventh in progress were on disk. Research uses background CPU priority and idle I/O. Leave the normal production rotation in place.

## Local allocation on 2024 and first 2025 calendar

The [implementation](../scripts/fart_unified/nearby_flow.py) and [issuance](../scripts/fart_unified/nearby_maps.py) kept the 5 dBZ footprint and original 35 dBZ cores. All five versions passed the 16 pooled checks on the 12 and 24 starts. On 2024 the coverage-only change gained .01648 late FSS33, .00287 at fixed area and added .074 false per 1,000. Two-hour retention fell .35 points. On the 24 starts gains were .01552 and .00155, with +1.971 false cells. Adding two-hour wind on the adjusted area gave +.01551, +.00154 and +1.967 false. There is very little room to attribute this improvement to the wind. The unchanged area plus local wind gained .02048 and .00135 but added +3.606 and +3.440 false at F24–35 and F48–60 respectively. The coverage-only rule gave +2.569 and +2.483 in these bands. It still increased the F36–47 false share by .126 percentage points.

The crop test fixed the previous forecasts and trajectory availability, then removed the western 96 km before allocation. At least 132 km inside the new edge, 142 of 65,789 eligible decisions changed under global ranking in 2024, 290 of 161,815 on the 24 starts, 438 of 81,205 daily. No local 20 dBZ decisions changed in this interior region. In the first 33 km from the crop the local rule changed 84, 124 and 93 respectively. This checks the final placement step only. Boundary effects on input weather and trajectories need a national replay. Evidence under `$J/unified/steering/{extra,fit,triplets}/nearby.json` (`a032953166ee`, `5decb2be8128`, `36409b1256bb`). [Tests](../tests/test_plains_storm_nearby_flow.py) cover direction, timing, conservative moves and protected values. One fixture initially expected zero overlap when a single column was still in the 33 km neighborhood. The corrected analytic count is 23/363.

## M1 physics setup

Vibe prepared the [portable inputs](../scripts/fart_unified/lift_data.py) for 2024 under `$J/unified/native-lift/extra/` (`f6e4e7f93ae44cbd1285845cc02cf2b036c837a3a600455424ae3be19d4aa026`). The 3 km elevation and domain hashes match the M1. The low three layers supply wind along the solver grid axes and the surface gradient uses a 6 km stride on the static elevation. Sample both at the same 12 km centers. Project the wind onto the gradient, calculate its interaction with local solar sine and cosine, and keep slope size. Rotate the gradient at valid paired locations, keeping wind fixed. Original and rotated gradients are withheld from every arm except the respective terrain tests.

The [network](../scripts/fart_unified/lift_net.py) uses shared 24-channel convolutions with 1/2/4 dilation for the wide setting and 1/1/1 for the narrow one. Coarse and tail channels use the same inputs as the M5 15 km summary experiment, including two-hour changes of the means. Each 12 km square gets measured wet and total counts for each task. The optional loss samples 64 measured wet/clear pairs at a common site and hour per task. A scene missing one state cannot contribute a ranking loss. Selection uses the same score for all candidates, with the late leads weighted 70%. A 48-scene CPU and M1 GPU comparison gave losses .124230511 and .124230519 with maximum output-weight gradient discrepancy 2.19e−8. [Training](../scripts/fart_unified/lift_fit.py) started on M1 at 09:44:26 UTC. All 25 recent tests passed on the M1 after copying a missing test module, including [nine checks of the new study](../tests/test_plains_storm_native_lift.py).

## Local placement on daily sequences at 09:51 UTC

All five versions passed the 16 pooled checks on daily sequences. Each failed separated two-hour lingering. Positive timing numbers are percentage-point increases on cells where both forecasts were initially right. The three daily frames are scored as sequences. F36–60 contains 286 issue windows, including 140 in the separated check. These calendars overlap.

| Allocation | Daily FSS gain | Equal-area gain | Extra false per 1,000 | Separated two-hour lingering | Separated retention |
|---|---:|---:|---:|---:|---:|
| Local count alone | .02798 | .00656 | 1.211 | +2.29 | +1.75 |
| Stationary history | .02799 | .00652 | 1.212 | +2.50 | +1.38 |
| Two-hour wind | .02792 | .00646 | 1.212 | +2.07 | +1.85 |
| One and two hours | .02791 | .00638 | 1.212 | +2.06 | +1.85 |
| Gentle area, two-hour wind | .03574 | .00728 | 1.754 | +2.42 | +3.26 |

Local count improved FSS from .11756 to .14554 [gain .01541, .04349] and detection from 4.37% to 5.60% on full daily cases. The latter is still very low. Its two-hour onset and exit CSI gained .00426 and .00559. The separated sample gained .00638 and .00708, but retention minus lingering fell .00545. Of **59 excess stale cells on 2,575 confirmed starts that cleared**, 44 came from a forecast dropping below 20 and coming back, and 15 from staying wet. Of 52 additional hits on 2,977 continuing cells, 25 returned after a gap and 27 stayed wet. Treating every returning echo as spurious would remove real rain. Excluding single weeks gave +.91 to +3.64 points of excess lingering. With both wind hours these numbers were +.67 to +3.65 points. The weekly sensitivity exceeds the one-point tolerance. **Keep private**.

Direct [paired component](../scripts/fart_unified/component_effect.py) results on daily cases versus gentle showed that the count guard gave up .00783 FSS and .00087 equal-area FSS while saving .543 false cells per thousand. Adding the two earlier pressure-wind hours to that guard lost another .00007 FSS and .00019 equal-area FSS. These were tiny losses, but both intervals excluded zero. The second step made 2,945 swaps among 63,331 eligible wet donors, averaging 21.27 km. Cropping the west 96 km changed 438 of 81,205 far-interior threshold choices with whole-region placement and zero with local exchanges. That checks allocation only. Parent forecasts and upwind histories were fixed for this test. A national run still needs halo and seam checks.

Vibe evidence lives under `$J/unified/` in `steering/{extra,fit,triplets}/nearby.json`, `timing-stability/nearby-{count,recent}.json`, `timing-paths/nearby-{count,recent}-*.json`, and `component-effects/{extra,fit,triplets}/{reduce,local-wind}.json`. The two daily reports for count and recent are `fc483b45e19e` and `e993dd42bd57` under `models/pairs-matched/triplets/nearby-*/timing/`. Read the complete hashes from the receipt copies before reuse.

## Native terrain and formation results at 09:53 UTC

All 18 fits completed on M1 at 09:49:26 UTC. [Predictions](../scripts/fart_unified/lift_verify.py) for 24 launches froze at 09:52:06 before transferring the 2025 targets to this experiment on M1. Scoring finished at 09:52:44. Each entry counts measured pixels across overlapping forecast windows, with pairing by launch week. The diagnostic estimates the chance of at least 20 dBZ. A higher AUC orders the wet and clear cells better, a lower Brier error estimates probability better. Comparisons below are with the same dry fraction and clock as inputs to the reference.

| F36–60 sample | Wet / measured | Same-site AUC, clock → full | Same-hour AUC, clock → full | Brier, clock → full |
|---|---:|---:|---:|---:|
| Original generator unsupported | 1,068,130 / 25,554,895 | .53059 → .53146 | .53781 → .62453 | .04033 → .04003 |
| Unsupported after measured clear | 375,589 / 16,286,329 | .53922 → .53182 | .53563 → .61618 | .02257 → .02248 |
| All | 1,653,137 / 29,237,952 | .51018 → .52238 | .63711 → .67763 | .05284 → .05233 |

- The full network improves same-hour ordering across sites in unsupported areas by .08672 [.0440, .1309] and after measured clear by .08056 [.0529, .1124]. The respective same-site differences of +.00087 and −.00740 have intervals spanning zero. The point-only arm already gained .08545 across sites. Tail pooling over point changed same-site AUC by −.00052 and same-hour AUC by −.00187. Both intervals include zero.
- **Real terrain contributed useful information.** On unsupported cells aligned terrain beat rotated slopes by .00890 [.00351, .01597] within a site, .00392 [.0012, .0073] across sites and .000009 in Brier improvement. Compared with removing terrain, the same-site gain was .00407 [.00092, .00753]. On previously clear cells the .00561 within-site benefit against rotation had an interval of [−.00037, .01177]. Wider context gave +.00230 within site and +.00228 across sites over narrow, both uncertain. Pairwise loss gained .00489 across sites over likelihood alone but worsened Brier by .000007.
- Late unsupported wet frequency was 4.18% versus a mean estimate of 3.15%. The 10–15% forecast bin averaged 11.19% against 6.01% measured. The 2–5% bin averaged 3.24% against 5.63% measured. Avoid a direct high-probability threshold. Test the ranking at matched forecast area. Any real improvement must survive full maps and movement checks.

M5 and Vibe complete audit records agree on plan, source, scan volumes, outcomes and all paired transition counts for 2020–24. Their aggregate label-file hashes differ. Never substitute one machine’s file identifiers for another. M5 training was active on its latest wake at 09:52 UTC. The 791 Vibe checks passed with the existing NumPy import warning. No public changes. M1 records copied to Vibe under `$J/unified/native-lift/` include the following SHA-256 hashes.

```text
2025 input     5516353f7b853011ecaa4a41fd6627ee5b7519f3c2182688b2a8c5a6c4ad9421
model receipt  1eb073f02f2a29421b92b53229d83f466a25ba922db71917150ecaf47597a31f
forecast       521d65347688547b918213e0b8f0aff7f685dbc6a11e72bcbd6381e765c17f35
score          96765bec5bcd50b47bc01e101fcc40f6fb68811b3a46f7cd7ce0bfa5c2df86e5
```

## Testing terrain on the maps at 09:56 UTC

Use the frozen 2025 M1 forecasts without fitting or calibrating on the scored weather. The diagnostic changes location while keeping the **same total count and identical intensity distribution for each forecast hour** as `nearby-count`, with every 35 dBZ or stronger core fixed and the 5 dBZ footprint unchanged. Protect F13–15. Use all available scored sites grouped by the same issue and lead, without consulting radar coverage or the outcomes. This tests relative placement, including between sites. A national deployment would need a contiguous set of grid cells and a new test.

For each 12 km probability compare its log odds to the matching clock and support control, clip this increment to ±2, scale by the existing 1.2 dBZ soft threshold, and add to the original ranking score after expansion to the 3 km grid. Use the unconditional all-weather channel because 99.9% of mobile echoes in the first launch were on supported cells. Compare point, tail, fully aligned, rotated, local, and likelihood-only scores. Also test the difference between aligned and rotated terrain alone. Test the late unsupported channel separately as a predictor of the surroundings. Neither the withdrawn support mask nor previous verifying radar can create or remove a forecast. Assess direct comparisons at fixed count, true wet and stale transitions, 33 km FSS and the protected bands. The M5 work before the generator treats previously unsupported cells directly.

## Measuring uncertainty in storm motion at 10:01 UTC

The next M1 test complements the M5 weather network. The latter predicts the unobserved states with a forecast history. Here we ask how to correct a simulated echo **after seeing the same-issue r29a forecast for the target hour**. Compare the two earlier FART snapshots held in place, carried at the 700–500 hPa FART speed, and carried at a mixture of half, nominal and 1.5 times that speed. Compare both time lags. Use a negative control with reversed winds. Evaluate whether motion helps distinguish reappearing rain from stale returns and new formation from false positives.

Recover only the original simulated current dBZ and projected winds on the 16,650 existing 2020–24 F15–60 training cases from the M5. Carry over the M1's separate two earlier forecasts and measured training states. Use no value of an observed radar frame in the predictors. Predict current probability, one-hour and two-hour transition probabilities. The actual earlier state can determine a training target or evaluation stratum. It cannot tell the map which cells to change at issuance. Hold out 2024 for stopping and diagnostics, preserve the 72-hour gap, then compare on both 2025 samples before considering a map change. All earlier restrictions on deployment remain.

### Three-hour probability design at 10:04 UTC

Use a seven-logit network with the fully dry path as the reference to assign probabilities to all eight sequences of clear and 20 dBZ echo at t−2, t−1 and t. Derive marginal, initiation, retention and re-entry probabilities from the same normalized distribution. Integrate missing labels by summing the probabilities of compatible paths, and skip a missing endpoint in endpoint loss. Add a conditional score at initially correct r29a echoes. Feed the observed paths only to training and evaluation.

The matched versions see r29a at all three times, with a direct 3 km intensity and category term plus 12 km spatial context. Use valid fractions, weak and moderate coverage, strength, time of day, season and lead. All have the same parameter count. Pass the two previous fields in place, follow the wind at nominal speed, or use a 1:2:1 weighted average at half, nominal and 1.5 speed. Use four backwards steps per hour on the 12 km lattice. For the negative control reverse the paths at inference. Keep weaker or absent trajectory support explicit. Test previous observed wet and previously clear groups as diagnostics. Apply no radar-defined mask to the map.

## Terrain allocation on 24 launches at 10:09 UTC

[Frozen allocations](../scripts/fart_unified/lift_rank.py) passed all count, tie, early-lead and protected-intensity checks. Among 975,395 original late wet grid cells on the sampled model geography, 76,378 fell where r29a's pre-draw support had been zero. The aligned version moved 18,922 wet decisions, including 16,349 net across site totals and 1,395 into previously unsupported locations. A different amount can fall inside actual radar coverage despite identical total forecast area. These figures describe model coverage before any observation mask.

| F36–60 versus r29a | FSS33 change | Equal-area change | Extra false per 1,000 | False share change, pp |
|---|---:|---:|---:|---:|
| Local count parent | +.01552 | +.00155 | 1.971 | −.080 |
| Point | +.01359 | +.00093 | 1.989 | +.111 |
| Tail | +.01358 | +.00098 | 1.984 | +.112 |
| Aligned | +.01385 | +.00096 | 2.010 | +.105 |
| Rotated | +.01385 | +.00105 | 2.008 | +.099 |
| Narrow | +.01292 | +.00095 | 1.866 | +.091 |
| Likelihood | +.01383 | +.00095 | 2.025 | +.117 |
| Aligned minus rotated | +.01552 | +.00148 | 1.970 | −.081 |
| Dry-channel context | +.01347 | +.00111 | 2.151 | +.249 |

**No benefit over the local count parent.** The seven direct probabilities raised the false alarm ratio. Using just the terrain difference passed this calendar but lost .00008 equal-area FSS versus the parent. Direct paired comparisons between aligned and rotated gave −.000006 FSS [−.000108, +.000107] and −42 equal-count hits [−94, −1]. Tail versus point gave −.000011 FSS [−.000164, +.000153]. Aligned versus parent gave −.001676 [−.005180, +.001353]. The better unadjusted probabilities did not transfer to the locations eligible for a change. Preserve this negative result separately from the M5 pre-generator trial.

Receipts are in `$J/unified/native-lift/fit/forecasts/ranking.json` (`95cbbc70404e3c56e751811a132b3c79cafd773277b2af837a4fbe755a03fca2`), `models/regional/fit/lift-*/report.json` and `component-effects/fit/rank-{main,geo,tail}.json` relative to `$J/unified`. The [eight allocation tests](../tests/test_plains_storm_lift_rank.py) and [twelve motion tests](../tests/test_plains_storm_motion_states.py) are included in the 811 passing Vibe checks. The latter twelve passed separately on M1. The 48-scene synthetic M1 check gave CPU and Metal loss 2.97506261, maximum discrepancy .00004285 for the native term’s weights in the gradient, relative norm discrepancy .000511 and cosine .9999998. This checks numerical behavior only.

## Intervening forecast intensity at 10:10 UTC

The [re-entry audit](../scripts/fart_unified/reentry_audit.py) bins fixed, shared early hits by the **intervening r29a** value, limiting both endpoints to measured cases and preserving the original scores. Below are net changes at the last frame versus r29a. Columns show stale / retained. Rising retained counts are desirable. Rising stale counts are harmful.

| F36–60 | Below 5 | 5 to under 15 | 15 to under 20 | 20 to under 25 | At least 25 |
|---|---:|---:|---:|---:|---:|
| 2024 | −2 / +1 | −2 / +2 | −9 / −3 | −8 / −1 | −28 / −16 |
| 24 starts | +5 / +17 | +27 / +34 | +6 / +25 | −1 / +10 | −4 / −21 |
| All daily | +49 / +27 | +6 / +38 | −11 / +4 | −7 / +5 | −17 / −4 |
| Separated daily | +47 / +15 | +13 / +30 | 0 / +3 | +5 / +3 | −6 / +1 |

On separated cases **47 of the 59 additional stale cells followed an original echo that disappeared below the 5 dBZ display threshold**. Grouped by observed radar at the middle frame, +62 stale and +55 retained occurred after observed wet, −3 and −3 after observed clear. In other words many storms really were active at the intervening time. Suppressing everything that returns would be costly. Results differ between calendar samples. See `$J/unified/timing-paths/middle-nearby-count-{extra,fit,triplets}.json` (`654e2b372652`, `51d4fe68d786`, `e34512d7faeb`).

## Guard for a lost forecast echo registered at 10:11 UTC

This test uses a pattern noticed in the **development** scores. The separated subset is no longer an independent test for this choice. Use all early maps unchanged from local count. At F36–60, only when r29a had 20 dBZ two hours ago, was below 5 dBZ an hour ago and remains below 20 now, halve the new positive dBZ correction above the larger of 5 and the original value. This keeps one half of the extra intensity when the forecast shows a one-hour break. Compare with allowing part of that correction back, proportional to the earlier 20 dBZ fraction moving into the site in the last two hours. Include fixed and reverse steering controls with shared coverage and hold at one half outside the joint footprint. These changes apply at each forecast hour, including the first two frames of every triplet. Preserve 5 dBZ coverage, F13–15 and all strong cores. Test whether changing this one transition improves clearing without losing continuing rain, compare the older 2024 launches and recheck weeks one at a time. Reject if the improvement depends on an individual storm. A candidate still requires the scheduled M5 comparisons, a new unopened verification period and a contiguous national replay.

## Operating checkpoint at 10:16 UTC

- M5 native pooling reached 12/12 at 10:13:58 UTC. The M5 receipt is `efe22edb57f6885f7bb940c0b31612eab60631acbd100e51ef71aff9e06cac92`. The pre-draw fitting process started alongside the transition study. Both remain private. Read the last record of `$J/unified/logs/{init-fit,shift-fit-base}.log` and identify active processes before retrying after a wake.
- The [motion export](../scripts/fart_unified/motion_archive.py) uses only verified original FART simulations and pressure columns. The first launch failed before writing when the M5 lacked the shared detail reader. Copied and hash-checked the module, then restarted. By 10:14:22 it had 1,080 launches of 1,720. Seven chunks reached Vibe and the M1, matching 2,697 rows on the prior-forecast calendar including site, lead and map mask. Wait for the complete receipt and verify all 43 chunks before training. [Trajectory inputs](../scripts/fart_unified/motion_features.py), [path network](../scripts/fart_unified/motion_net.py) and [fitter](../scripts/fart_unified/motion_fit.py) are staged on M1. A 48-row check used no optimizer steps. Fitting will use `$P -B -m scripts.fart_unified.motion_fit "$J" "$motion_receipt_sha"`. Allow three paired random initializations per version. The selection score uses 70% weight at F36–60, 30% earlier, split among the marginal, locations with 5–35 dBZ, one-hour and two-hour survival, and rain after a clear observation.
- [Lost-echo guard](../scripts/fart_unified/revival.py) outputs are signed for all calendars. Reissued after formatting and compared 48,384 grid arrays across the 12 and 24 launches. Every map matched exactly. Among the 887 daily late wet forecasts eligible for attenuation, 305 remain wet with the half adjustment, 324 with the upstream allowance, 329 stationary and 343 reversed. These are issue counts. The [verification](../scripts/fart_unified/reentry_audit.py) has separate radar totals.
- On 12 launches all four passed the pooled r29a checks. Halving the change gave +.01641 FSS, +.00283 at equal area, +.058 extra false per 1,000, −1.00 points lingering and −.37 retention at two hours. Wind and reversed controls were almost equal. On M1 [six revival tests](../tests/test_plains_storm_revival.py) and twelve motion tests passed after correcting a test expectation for exactly 15 dBZ. Vibe’s normal cycle pruning brought disk usage from 88% to 82%. Live release r29a passed 240 file and 15 companion checks at 09:57 UTC. No changes to services, public forecasts or retention.

## Lost-echo rule on 2025 at 10:27 UTC

**Hold.** Applying local coverage and the half adjustment passed all 16 pooled checks on each of the three calendars and on the separated daily subset. It is the best simple timing control so far. These cases helped identify the adjustment. All scores below are development scores against r29a. The half adjustment preserves its parent’s 5 dBZ footprint. The full forecast can add weak echoes relative to r29a. At 5 dBZ its 33 km FSS rose .03304, .05100 and .04989 on the 12, 24 and daily sets. The 35 dBZ mask and intensities remain identical to r29a. FSS uses the 20 dBZ threshold. All columns are differences, except the first two numerical columns. The last four columns use percentage points, with negative stale and positive retained preferred.

| F36–60 | r29a 33 km | New 33 km | Change [paired 95%] | 99 km | Equal-area 33 km | Extra false / 1,000 clear | Stale 1h | Kept 1h | Stale 2h | Kept 2h |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 12 calibration launches | .13227 | .14868 | +.01641 [.00376, .03647] | +.02563 | +.00283 | +.058 | −1.008 | −.237 | −.996 | −.367 |
| 24 development launches | .13764 | .15310 | +.01546 [.00705, .02606] | +.02829 | +.00157 | +1.959 | −.191 | −.085 | +.180 | +.377 |
| 2,835 daily sequences | .11756 | .14534 | +.02777 [.01524, .04322] | +.04547 | +.00652 | +1.203 | −.475 | +.967 | −.305 | +.634 |
| Separated daily subset | .08351 | .11880 | +.03529 [.01466, .06301] | +.05700 | +.00624 | +1.438 | +.280 | +2.073 | +.738 | +1.478 |

The share of false forecasts fell .084 percentage points on 24 launches, 1.618 on all daily and 2.933 on separated. On the 24 starts alone this share rose .123 points at F36–47 and F48–60 two-hour lingering rose .995 points. On the 12 earlier starts F48–60 retention fell 1.134 points. These subgroup margins are warnings. Adding back intensity along flow was indistinguishable from stationary and reversed in practical terms. On 24 launches 33 km improvements were +.015463 (half), +.015471 (stationary), +.015472 (wind) and +.015472 (reverse). On separated daily sequences all 4 passed the main timing screen.

### Why this stays private

- The whole candidate added 19 stale cells among 2,575 common hits that cleared and retained an extra 44 among 2,977 continuing cells. The two-hour lingering difference of +.738 points has a paired 95% interval of −.844 to +3.880. Dropping one week at a time gives −.082 to +1.313 points. Omitting a site gives −.082 to +1.106, and an overlapping 72-hour period −.082 to +1.202. Keeping the starting mask fixed at all original hits gives +17/2,676 stale and +37/3,049 continuing.
- **Isolating the change** against the immediately preceding local count adjustment on the fixed starting mask removes 40 stale and 8 real continuing echoes on the separated sample. **35 of those 40** came from the LNX case ending 23 September at 11 UTC. Removing its 72-hour period leaves only a .189 point improvement. At TWX on 10 August the full candidate still adds 21 stale and 19 continuing cells on common hits. The August and September cases pull in opposite directions. Keep all of them in verification.
- Against the local count parent on all daily sequences, the change cost .000208 in FSS [−.000380, −.000074] and .000043 at equal area [−.000118, +.000015], and removed 42 stale and 16 continuing at two hours on the fixed mask. The separated stale difference on common hits now splits into +17 after a gap below 20 and +2 without a gap. Retention splits into +18 and +26 respectively. Only +7 of the +19 stale had fallen below 5 on r29a at the middle hour. A categorical rule for the gap is too dependent on this one weather event to justify using the reserve.
- Read the [matched component](../scripts/fart_unified/component_effect.py), [path counts](../scripts/fart_unified/timing_paths.py), [weekly](../scripts/fart_unified/timing_stability.py) and [event](../scripts/fart_unified/weather_influence.py) reports at `$J/unified/component-effects/{extra,fit,triplets}/gap-effect.json`, `timing-paths/revival-half-*.json` and `timing-stability/revival-half{,-events}.json` below the same unified directory. The last two receipts start `75300cbc0333` and `820b11cb61cd`. The first attempt expected a launch field only present in the daily format. Fixed the calendar check, retaining all common identifiers and requiring identical launch IDs wherever recorded.
- [Portable wind bundles](../scripts/fart_unified/motion_bundle.py) and [motion scoring](../scripts/fart_unified/motion_score.py) are on M1. 25 targeted tests passed there and 824 related tests passed on Vibe with the prior NumPy import warning. Before starting the full motion fit recheck free disk on M1. At 10:26 it had about 14.5 GiB free, down several GiB, with only about 50 MiB recently added under this experiment. Leave unrelated workloads and files alone. No change to r29a, forecast delivery or the sealed sample.

## National rehearsal and gap comparison registered at 10:54 UTC

- Rehearse continental inference using only the issued 28 December 10Z archive on Vibe once it completes. This is a delivery and visual check for the strongest development alternatives. Keep the sample out of calibration and scoring. Never access future radar or the sealed calendar in this check.
- Use the 3 km footprint with the original pre-launch [stations and satellite](../scripts/fart_unified/continental_inputs.py) and [radar](../scripts/fart_unified/continental_radar.py). 104 of 106 sites had usable pre-launch pairs, with DIX and MXX missing. Keep missing separate from clear. Four GOES-19 C09/C13 frames ended about 64 and 1,264 seconds before launch. The continuous 12 km input grid has the same transforms as the tested local patches. Advance generator noise from F04. Pass through F12–15 exactly. Compare the [tile draw](../scripts/fart_unified/continental_draw.py) against the original public operator with identical reconstructed inputs at F16, F36 and F60. Compare both with the issued archive too. Rounded field precision and excluding underground levels can change the reconstructed map.
- The [private runner](../scripts/fart_unified/continental_run.py) compares published r29a, fixed guidance, overlapping placement, partial light echoes, the local count limit and the half-strength gap guard. [Check](../scripts/fart_unified/continental_report.py) F12–13 and F15–16, timing without the extra control calls, exact strong cores, area, longest straight edge, and wet/dry crossings on and next to 32, 96 and 128 cell lines. Read outputs under `$J/unified/continental/2026122810/audit`. No viewer writes.
- Separately, test the premise behind the gap guard on 2020–23 training histories. Among F36–60 forecasts starting at ≥20 dBZ two hours earlier and ending below 20, compare prior-hour forecasts below 5 against weak 5–<20 and continued ≥20. Require valid final radar. Repeat requiring a true first-hour hit. Match within site, launch, lead, first and final forecast strength bins, then within 96 km blocks. Weight pairs by overlap and resample valid weeks together 8,000 times. Check effects of dropping each week. This estimates association with decay. It does not validate a forecast revision. Keep all 2024 aside for this diagnostic.
- M5 produced 43 matching weather packs of 134,565,446 bytes in total. Copies on Vibe and M1 passed their hashes (`7e5882725ffe`). After M1 space recovered above 26 GiB, the M1 began the three-hour path training at 10:44 UTC. 16,650 earlier forecast sequences are available. M5 was still advancing the competition between weather, steering and static history and the original native initiation test at its last contact, intermittently while its lid was closed. Recheck processes and receipts on wake. Keep the owner’s power settings.

## Historical evidence on breaks at 10:56 UTC

**A one-hour gap is a weak reason to remove a forecast echo.** The [independent diagnostic](../scripts/fart_unified/historical_gap.py) used 8,099 earlier F36–60 site sequences spanning 195 valid-week groups in 2020–23. It skipped all of 2024–26. For every included 3 km cell the original forecast was at least 20 dBZ two hours earlier and below 20 dBZ now. Was the verifying radar wet at the ending hour more often after a complete forecast gap (<5 dBZ) or after a weak forecast (5 to below 20) in between?

| Matched sample | Weak middle | Gap | Gap minus weak, percentage points [paired 95%] |
|---|---:|---:|---:|
| Same issue, lead, site, starting and ending bands | 18.642% | 18.983% | +.341 [−.667, +1.361] |
| Also same 96 km square | 19.225% | 19.570% | +.345 [−.333, +1.049] |
| Same site, 1 dBZ bands | 18.363% | 18.796% | +.432 [−.612, +1.496] |
| Confirmed initial hit, same site and bands | 50.268% | 52.634% | +2.366 [−.353, +5.153] |
| Confirmed initial hit, same 96 km square | 51.585% | 53.141% | +1.556 [−.279, +3.328] |
| Confirmed initial hit, same site and 1 dBZ bands | 51.522% | 53.949% | +2.427 [−.597, +5.653] |

- The local initial-hit row includes 16,217 matched gap and 27,436 weak observations, 401 sequences and 150 active weeks. The largest week carried 2.99% of the overlap weight. Dropping each week in turn gave +1.258 to +1.917 points. The comparison with continued ≥20 in between gave +1.209 [−2.369, +4.761]. The original categorical signal does not reliably indicate less rain after a gap. Radar on the first hour is a verification condition only. The model cannot know whether the first forecast was right.
- For the broad bins use 20–<25, 25–<35 and ≥35 at the start, <5, 5–<15 and 15–<20 at the end. Use weight `n_gap × n_control / (n_gap + n_control)` inside each stratum. Confidence intervals use 8,000 paired weekly resamples. This measures the general association, including cells where the candidate never tried to add rain. It cannot determine effects at the much rarer candidate corrections. Keep the direct forecast comparisons and event sensitivity above.
- On Vibe the immutable result is `$J/unified/detail/gap/receipt.json`, SHA-256 `9d32fcce42d0ca73a1c72147ec47e68d27960c59815173904b35deba2d4e78ce`. All 844 related Vibe tests passed with the previous NumPy import warning. Mounted r29a passed 240 files and 15 companions again. The live system and storage policy are unchanged.

## Path ranking on the maps registered at 11:06 UTC

The 2020–23 result makes it important to separate the effect of moving an echo from deciding whether to erase one. Use the trained eight-outcome network after its 2024 check. Compare the published r29a, the existing local count parent, and matched exchanges of positions in F36–60. The forecast never sees the outcomes or a radar verification mask. Keep every value and the number of forecast echoes at every strength in each local 3 km scene. In particular preserve the count within each of the four original two-hour forecast histories at 20 dBZ (dry/dry, dry/wet, wet/dry and wet/wet). Retain every 35 dBZ location and value and the exact 5 dBZ footprint. This test cannot introduce a broader rain shield or blanket suppression after a gap.

Use the existing disjoint location matching within 33 km. Keep its intensity preference, neighborhood and two passes fixed. The primary motion rank uses the average of the marginal and the one- or two-hour conditional probabilities for prior hours when the original FART forecast was wet. These are forecasts of survival given a possible hit. There is no way to know whether a hit actually occurred at issuance. Use the pressure wind model as the primary comparison, test the three-speed average, no transport and reversal controls, and compare the same wind model using its marginal alone. Run on the 12-launch development calendar as an engineering check before 2025. Verify both earlier and later scores and timing as usual, then compare the change against the unedited count parent and sensitivity to individual storms. Report if the learned rankings fail to become map improvements. Keep the separate M5 weather and initiation experiments independent.

## Continental engineering replay at 11:13 UTC

**Private study complete, with one long boundary and a reconstruction caveat.** [View the F16, F36 and F60 maps](fart-continental-10z-20261228.png). Outcomes were unavailable to the forecast reader. This exercise did not use the reserved radar. Run 2026122810 has 1,867,520 active 3 km cells and a 10Z start. The public API reported all 85 hours, all 61 composite echoes, all 13 one-kilometer reflectivity hours and six complete selectable runs. The existing publisher, web process and scheduler remained active.

- On one low-priority Vibe CPU the timed rehearsal took 443.48 seconds, including replay, storage and control work after the initial checksum. Peak resident memory was 4,727 MiB, including mapped inputs. At non-control leads F16–60 the median total was 8.44 seconds per forecast hour. The separate component medians were 2.58 s to reconstruct archived columns, 0.50 s for the feature grid, 1.52 s for probabilities, 3.18 s in the generator step, and 0.38 s comparing local adjustments. Launch loading and radar assembly took 3.82 s. These are timings of a stand-alone private comparison across six maps. A live run already has many of these inputs. Measure actual incremental cost in a matching shadow before any release.
- All six forecasts match from F12 to F15. The transition from F12 to F13 had 72,374 new and 58,862 lost 20 dBZ cells on both the published and trial forecasts. At F16, 476 cells changed classification. Every value and position at ≥35 dBZ stayed identical. Decoding and encoding all 72 example maps preserved their values.
- At F16, F36 and F60 the private implementation and public tile operator produced identical arrays on the same reconstructed inputs. Reconstructed control versus **published** r29a differed at 728, 1,304 and 775 cells at 20 dBZ. That can matter when the candidate itself changes 476, 4,134 and 1,251 respectively. The reference has rounded input products, pressure levels below terrain are excluded and trial serialization protects exact class membership. Separate input reconstruction from the effect of the change. Do not claim exact reproduction of a historical publication.
- The new support covered 3,148,923 previously suppressed cell-hours at F16–35 with 49,072 raw pre-allocation returns ≥20. At F36–60 it covered 5,920,651 with only 10,749 returns (0.18%). Gaining permission to generate in an area rarely produced a late moderate echo there. These are generator counts with no information about whether it actually rained.
- Over F16–35 the local count plus gap trial added 51,334 wet cell-hours and removed 33,778 relative to 2,340,278 published (net +0.75%). Over F36–60 it added 52,203 and removed 59,292 relative to 1,160,076 (net −0.61%). Late 5 dBZ area grew 3.20%. These area changes cannot establish a hit rate or false coverage.
- [Split counts](../scripts/fart_unified/continental_regions.py) by the original Lower 48 footprint and remaining coverage. At F36, F37, F48, F59 and F60 combined the original footprint had 49,172 wet cell-hours, changed to 47,533 by adding 805 and removing 2,444. The extension changed from 216,273 to 211,903. The extension includes neighboring countries and ocean. This issue was dominated by storms around the two coasts, limiting what it says about inland systems.
- Late boundary-crossing rates at grid lines spaced by 32, 96 and 128 cells relative to adjacent lines were 1.003, .977 and .999 on the reference and .997, .979 and .978 on the trial. There was no systematic excess along these test lines. The longest 20 dBZ straight boundary increased from 15 to 20 cells. At F60 west of Fresno near 36.85°N 120.66°W (native x=222, y=497…516), the original already crossed 20 in 16 of those 20 adjacent pairs. The partial light correction put the remaining four on the same side. Mean intensity contrast at that boundary went from 5.05 to 5.03 dBZ and the largest local change was 0.59 dBZ. The edge is off the tested tile lines. Neither the count limit nor the gap rule produced it. Keep this example as a visual regression check.
- Evidence lives in `$J/unified/continental/2026122810/audit` on Vibe. Replay `c5488c5a3c38864e3bf5b568824014abc7cfc03cf891f39dd07b9a82b2aeb700`, summary `2f73f6e8a3f4`, geographic partition `c845f488547d` and [forecast plot](../scripts/fart_unified/continental_plot.py) `fbfc6d0a1ee1`. 851 related tests passed with the previous NumPy warning. The one-seed 2024 dry run for [motion-based swaps](../scripts/fart_unified/motion_maps.py) kept every count, including in each original two-hour forecast category. Wait for the complete three-seed comparisons and the 2024 evaluation before scoring 2025.

### Storage locations at 11:15 UTC

The complete 36 original 6 km physics simulations remain on Vibe under `$J/storm/{extra,fit}/physics`. On M1, five calibration and twenty development files are under those same relative paths. Eleven more are under `$J/unified/cache-check/physics-raw-20261228/{extra,fit}/physics`. The transfer of those eleven resumed once and matched Vibe byte counts and hashes (`25a918ca2f28`) before clearing redundant M5 research copies. The M5 still has all raw metadata and receipts, plus both full sets of pooled summaries in `$J/unified/forcing/{extra,fit}`. The summary reader checks the original manifest and the individual pooled hashes. Restore any needed raw M5 file from the matching Vibe path and verify the adjacent JSON before re-pooling. No public cache, training weights, verification data or retention settings changed. M5 records in `$J/unified/cache-check` include `physics-m5-extra-offloaded.json` (`d9ca524d5ff4`, 592,901,613 bytes) and `physics-m5-remain-offloaded.json` (`a23a76847984`, 1,145,400,472 bytes). After the move the M5 had 25.3 GiB free and the M1 had 25.4 GiB.

## Which filter removed the new echoes at 11:30 UTC

**No new forecast data were used for validation.** This is a controlled rerun of the private 10Z rehearsal to see what the code lets through. The unit is a native 3 km grid cell at a given hour. Many cells can describe one storm.

[Matched replay](../scripts/fart_unified/continental_attribution.py) rebuilt the original generator and the guided version with the same input weather, noise and clock. It also rebuilt the original two prior maps where needed for the gap rule. All six archived-branch map hashes at each of F16, F36 and F60 matched the first rehearsal. The table counts differences at 20 dBZ. The third column compares the original published field with the archived-branch trial. The fourth compares a recalculated original with the recalculated trial. The last holds all downstream steps fixed and changes only the extra guidance before drawing.

| Hour | Reconstructed original differs from published | Edits vs published | Edits vs same-input original | Identical edits | Effect of pre-draw guidance alone |
|---|---:|---:|---:|---:|---:|
| F16 | 716 | +293 / −183 | +300 / −191 | 254 | +262 / −1 |
| F36 | 1,306 | +1,237 / −2,897 | +1,167 / −2,876 | 3,356 | +904 / −31 |
| F60 | 768 | +114 / −1,137 | +119 / −1,135 | 932 | +20 / −2 |

There were zero opposite-direction edits. Threshold rounding changed 44, 44 and 27 original classifications in independent checks. Rounding alone does not explain the mismatch. Small exact-location differences versus archived fields are uncertain. Keep the symmetric control for future tests. Both comparisons preserved the locations of all 35 dBZ or greater echoes relative to their own original.

[Stage trace](../scripts/fart_unified/continental_stages.py) followed the subset with zero original generator weight and positive weight after seeding. It checked its intermediate calculation against the original allocation function and checked both ends against the matched replay. The probability tests below count independent opportunities in the same raw set. Blend and subsequent counts follow actual values through the processing steps.

| Hour | Opened | Raw ≥20 | Adjusted confidence above .135 | Regional score can pass | After power blend ≥20 | After allocation ≥20 | Final ≥20 | Raw → final ≥5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F16 | 121,360 | 2,132 | 1,587 | 8 | 10 | 0 | 0 | 12,029 → 1 |
| F36 | 183,892 | 715 | 171 | 19 | 13 | 0 | 0 | 8,267 → 3 |
| F60 | 200,093 | 34 | 0 | 0 | 0 | 0 | 0 | 1,586 → 0 |

At F36, where the lead-hour weight is one, median raw intensity was 21.77 dBZ and median adjusted confidence was .130. The first blend starts at .135 and reaches full strength at .205. The regional blend gives zero lift at or below .170 and full lift at .230. Median regional score for these cells was .131 and the maximum was .178. The first blend alone removed 702 of 715 and the second removed the last 13. At F16 and F60 the lead-hour weights were also low (.074 and .104). No later placement, count or gap adjustment recovered any of the 2,881 cells. The positive net effect of pre-draw guidance occurred elsewhere. Whether any lost cells actually should have been wet requires historical radar. Avoid lowering the cutoffs everywhere based on one launch.

The audit directory contains `attribution.json` (`b382b9bba7457a8d8929cdbb5582a775f634f75ea271609b661cfee0c9af4f5d`) and `stages.json` (`a727c63ec261aa08b5124421bf965aa5bed01fd6b186c38e4b58e0d85b7c7256`). Both are private. Vibe verified all 240 mounted files and 15 companions at 11:30 UTC. The current cycle was publishing, and 10Z had all 85 forecast hours, 61 composite reflectivity hours and 13 one-kilometer reflectivity hours.

## M1 path forecasts at 11:32 UTC

The [nine fits](../scripts/fart_unified/motion_fit.py) completed on M1 at 11:26:05 UTC. [Scoring](../scripts/fart_unified/motion_score.py) ran on the same machine, first for the second part of 2024 following the 72-hour split and then on the 2025 launches and daily sequences. These are probability diagnostics at F36–60. Each cell has three same-issue forecast values as inputs and three independent radar time stamps as possible labels. The measured mask and the presence of a correct starting echo enter **evaluation only**. Ties at equal forecast counts receive fractional credit.

| Sample | Scenes | Wind minus stationary matched hits at 1h [95%] | At 2h [95%] | 2h Brier stationary → wind | Soft 33 km FSS stationary → wind |
|---|---:|---:|---:|---:|---:|
| 2024 check | 1,074 | −52 [−164, +38] | −56 [−143, +21] | .25523 → .25193 | .25864 → .26085 |
| 2025, 24 launches | 1,392 | +244 [+69, +485] | +165 [+36, +322] | .24923 → .24815 | .23706 → .23428 |
| 2025, daily | 1,693 | +68 [−48, +191] | +68 [−43, +184] | .24443 → .24857 | .25334 → .25059 |
| Daily separated | 811 | +39 [−28, +122] | +37 [−6, +115] | .23779 → .24174 | .22979 → .22819 |

On 24 starts wind beat the reversed input at two hours by 374 [+111, +702] matched cells, falling to +49 [−3, +142] for separated cases. The score for all visible, non-core forecast cells on that subset favored wind over reversal by 725 [+59, +1,609], but its lead over stationary was +315 [−133, +832]. The three-speed average lost to the stationary model in soft neighborhood FSS in both 2025 comparisons. **Mixed evidence for ranking.** Wind sometimes improves conditional ordering. The probability estimates and spatial scores do not show reliable improvement. Keep the frozen stationary and reversal comparisons.

For reproducibility, use `$J/unified/detail/motion-models` on M1 or Vibe. Training receipt `186e3e7a0438112f65df8e8920f244dffed3d564dd88d7ec2081d43ef99703f0`. Reports `check-report.json` (`1072753a417f`), `fit-report.json` (`e50f398daf9c`) and `triplets-report.json` (`477d902b4f1f`). On 12 launches the five fixed-count map variants passed all 16 checks vs r29a. Wind's 33 km gain was +.01667 vs +.01648 for the unchanged count parent, but its equal-area result fell from +.00287 to +.00265. The marginal version did just as well as conditional. The [registered map experiment](#path-ranking-on-the-maps-registered-at-1106-utc) continues on both development calendars.

### Retaining generator evidence

The [pre-draw comparison](../scripts/fart_unified/formation_maps.py) now retains each 3 km proposal at or above 5 dBZ where the original generator lacked support, and four bits recording 5 and 20 dBZ passage through the original blend and allocation. These are separate forecast-only files under each arm's `before` directory. A test confirms that recording the stages leaves forecast maps bit-for-bit identical. This is essential to distinguish poor raw suggestions from useful suggestions that the filters discard. Compare all arms against ground radar using identical areas. Include clear cells, prior dry observations, available launch hours, storm concentration and the original fixed forecast. Evaluate both 2024 and 2025. Keep the reserve shut.

## Conditional amount experiment registered at 11:34 UTC

Separate local **placement** from **how far to change existing echoes**. In the forecast-only branch take the existing count parent and its original r29a values. Work at F36–60 where either of the last two original forecasts called 20 dBZ. Use the joint distribution of the eight paths learned on M1. For a forecast wet at lag one, use the conditional persistence probability at lag one. For a forecast wet at lag two, use the corresponding lag-two probability. Average if both forecasts were wet. These are hypothetical prior hits. The forecaster has no access to verifying radar. Both an increase and a decrease must have support.

For the primary comparison calibrate these two probabilities separately using the existing temperature and bias method on **only** the 2024 check set where the corresponding original starting forecast verified. This sample is development data. Also score on the 2025 periods without refitting. Use a 50% constant, stationary and reversed wind, plus uncalibrated wind as controls. Evaluate the change in dBZ from the original to the count parent. Keep a fraction equal to the estimated persistence on increases and the estimated clearing probability on decreases. Apply this continuously to changes within the 5 to under 35 dBZ footprint. For a newly visible cell use 5 dBZ as the lower endpoint. Preserve earlier forecasts, all strong values, the existing 5 dBZ footprint and every location with no prior wet prediction. This limits development after evidence of drying and avoids suppressing storms the network expects to continue. It cannot manufacture a new echo in a dry location.

Compare with both r29a and the count parent. Evaluate actual lingering, retention, equal-count skill, onset and exit behavior. Require a material advantage over the simple constant control before crediting the learned probabilities. Do not use passing pooled scores by themselves to select this trial. The independent dry-support investigation continues separately.

### Calibration did not transfer at 11:36 UTC

The [M1 probability replay](../scripts/fart_unified/motion_calibrate.py) verified the SHA-256 of every probability batch for all 3 calendars against the original unmodified forecasts. Confidence was fitted on the latter part of 2024 only, using a 72-hour exclusion after the stopping period. The fitted logit multipliers were .442 for one hour and .250 for two hours on wind, the latter reaching the permitted lower bound. The corresponding intercepts were −.139 and −.412. Reversal uses the forward parameters.

| Previously correct forecast wet at | Verified continuation | Original mean → scaled | Brier before → after |
|---|---:|---:|---:|
| 2024 calibration, 1h | 51.90% | 61.88% → 51.91% | .25970 → .24948 |
| 2024 calibration, 2h | 39.31% | 47.78% → 39.32% | .25193 → .23971 |
| 24 launches, 1h | 60.09% | 61.88% → 51.90% | .24058 → .24654 |
| 24 launches, 2h | 49.25% | 47.57% → 39.26% | .24815 → .25914 |
| Daily, 1h | 67.97% | 62.39% → 52.15% | .21632 → .24036 |
| Daily, 2h | 53.78% | 47.75% → 39.31% | .24857 → .26830 |
| Separated, 1h | 69.37% | 62.82% → 52.35% | .21254 → .23916 |
| Separated, 2h | 53.26% | 49.44% → 39.72% | .24174 → .26485 |

These conditional rates are sensitive to the weather sampled. The small calibration set pushed forecasts too far toward its low continuation rate. **Reject transferring this calibration as an operational probability estimate.** Retain it as a registered control for the actual [amount test](../scripts/fart_unified/motion_amount.py). The final calibration file at `$J/unified/detail/motion-models/survival-temperature.json` has hash `10388250baa389ba47c3c73a11eaac840934931d8dbb60c3228fd1a12af70e86`. The preliminary formatting check `path-scaling.json` had identical numeric estimates and is superseded. The 2025 evidence is in `scaling-fit.json` (`a9a7ba5e4423`) and `scaling-triplets.json` (`b0d1819d34dc`). None of these supervised adjustments enters the national forecast.

## Placement with learned motion at 11:41 UTC

Vibe finished the [sequence placements](../scripts/fart_unified/motion_maps.py) registered at 11:06. Swaps keep the number of echoes at every strength on the full forecast cutout. Radar covers only a subset, so the count of forecast echoes in the **measured** area can still change. Figures are changes versus r29a at F36–60, with timing in percentage points. The location column holds measured coverage equal for each comparison.

| Sample | Placement | FSS | Equal area | False / 1,000 | Lingering 2h | Retained 2h |
|---|---|---:|---:|---:|---:|---:|
| 24 launches | Count parent | +.01552 | +.00155 | +1.971 | +.22 | +.44 |
| 24 launches | Wind | +.01575 | +.00130 | +2.030 | +.23 | +.50 |
| Daily | Count parent | +.02798 | +.00656 | +1.211 | +.28 | +.82 |
| Daily | Wind | +.02826 | +.00639 | +1.242 | +.28 | +.89 |
| Separated | Count parent | +.03566 | +.00624 | +1.447 | +2.29 | +1.75 |
| Separated | Still | +.03587 | +.00611 | +1.471 | +2.25 | +1.78 |
| Separated | Wind | +.03587 | +.00612 | +1.476 | +2.21 | +1.78 |
| Separated | Three speeds | +.03584 | +.00609 | +1.476 | +2.21 | +1.81 |
| Separated | Reverse | +.03583 | +.00605 | +1.477 | +2.17 | +1.78 |
| Separated | Marginal only | +.03590 | +.00611 | +1.478 | +2.36 | +1.81 |

**Reject the exchanges.** All five failed the +1 point two-hour lingering limit on separated sequences. Directly comparing wind with its parent yielded +.000235 FSS on 24 launches but −.000273 [−.000431, −.000119] at their own matched area. Daily values were +.000276 and −.000180 [−.000372, −.000025]. At equal counts, wind lost 30 hits on 24 launches and 2 on daily sequences. The wind versus stationary comparison was also negative at equal area on the 24 launches (−.000201 [−.000256, −.000147]) and unresolved on daily sequences. A small ordinary FSS improvement did not translate to better ranking.

The issued-map manifests in `$J/unified/steering/{extra,fit,triplets}/sequence.json` start `2baba405ca57`, `e317b3f2c97b` and `22a84401af79`. Paired evidence is in `$J/unified/component-effects/{fit,triplets}/{speed,windswap}.json`. For the separate conditional amount trial, 714 MB of matched histories, controls, verification radar and wind fields were copied to M1 under the same relative paths. No reserved data were transferred. A complete M1 recalculation of the 12-launch count parent matched the earlier Vibe score report byte for byte (`ee33efe6933bc41885db3df03f45622054fbfdf196ceb4ef42709412ac0d9abd`). Vibe passed 861 tests with the older NumPy warning. M1 passed four focused tests with a NumPy date deprecation warning.

## Conditional amount results at 11:50 UTC

**Most promising simple version for further checks is `survival-constant`.** Start from the fixed three-part network, overlapping 33/99 km ranking, gentle amount adjustment and soft local limit. From F36, wherever the original FART forecast was ≥20 dBZ at either of the two previous hours, apply half of the proposed dBZ change. Keep the existing 5 dBZ footprint, the original ≥35 dBZ cells and intensities, and the entire F13–15 map. This differs from the earlier gentle compromise in the parent, first hour, intensity interpolation and history threshold. It does not require running a separate motion network on Vibe.

M1 finished all five versions, preserving the two original prior forecasts throughout. Every version passed the 16 pooled checks on the 12 calibration launches, 24 development launches, daily sequences and separated subset. All numbers are changes against r29a. Late FSS is 20 dBZ on 33 km windows. Last two columns are percentage point changes.

| Sample and version | Late FSS | Equal area | Extra false / 1,000 clear | Lingering 2h | Retained 2h |
|---|---:|---:|---:|---:|---:|
| 2024, half | +.01636 | +.00229 | +.195 | −.443 | −.203 |
| 24 starts, half | +.01529 | +.00122 | +2.044 | −.046 | +.040 |
| 24 starts, calibrated wind | +.01520 | +.00121 | +2.028 | −.158 | −.094 |
| 24 starts, unscaled wind | +.01550 | +.00125 | +2.083 | −.026 | +.053 |
| Daily, half | +.02625 | +.00536 | +1.266 | −.193 | +.058 |
| Daily, calibrated wind | +.02613 | +.00535 | +1.258 | −.358 | −.047 |
| Daily, unscaled wind | +.02648 | +.00523 | +1.290 | −.151 | +.082 |
| Separated, half | +.03264 | +.00542 | +1.452 | +.193 | +.301 |
| Separated, calibrated wind | +.03246 | +.00537 | +1.446 | −.077 | +.134 |
| Separated, stationary | +.03249 | +.00539 | +1.445 | −.039 | +.134 |
| Separated, reversed | +.03247 | +.00538 | +1.446 | −.039 | +.134 |
| Separated, unscaled wind | +.03295 | +.00541 | +1.470 | +.193 | +.333 |

- Paired-week 95% limits on the half adjustment's FSS gain were [.00408, .03628], [.00689, .02593], [.01453, .04075] and [.01380, .05787]. On 24 starts, 99 km FSS gained .02794, CSI .00539, detection .00836 and light 5 dBZ FSS .05100. Daily gains were .04367, .00868, .01163 and .04989. These are incremental improvements on a weak baseline. Late 33 km skill on 24 starts was .13764 → .15292.
- Half adjustment one-hour lingering / retention changed by −.142 / −.161 percentage points on 24 starts, −.306 / +.261 daily and 0 / +.701 separated. At two hours, onset / exit CSI rose .363 / .298 points on the 24 starts, .429 / .523 daily and .639 / .645 separated. The two-hour difference between retention and lingering rose .086, .251 and .108 points. At one hour this difference fell .019 points on the 24 starts.
- On separated cases 5 additional cells lingered among 2,592 cleared, and 9 additional cells continued among 2,994 still wet. Removing one week leaves the two-hour lingering change within −.286 to +.532 points, removing one site leaves −.286 to +.418. The former gap rule could exceed +1 point. Compared directly with keeping the existing local count unchanged, the half adjustment pays .00174 in ordinary FSS and .00118 at matched area on daily sequences to improve the timing. The direct paired comparisons are in `component-effects/{fit,triplets}/{limit-count,calibrated,unscaled}.json`.
- Calibrated wind lost .000090 and .000116 in ordinary FSS versus the half adjustment on the two 2025 calendars. Unscaled wind gained .000215 and .000230, but lost 18 matched hits on daily sequences and added .039 and .024 false per thousand. Its additional network cost and small, inconsistent placement changes are hard to justify. The simpler variant is the comparison to carry forward.
- The [full-domain implementation](../scripts/fart_unified/continental_amount.py) is being checked independently against all original and limited map hashes from the private launch. The three M1 `steering/{extra,fit,triplets}/survival.json` receipts on Vibe start `cd61e4c91dc0`, `4f5a15f5c33e` and `b42b696e2fa5`. The corresponding five forecast directories under `models/regional/{extra,fit}` and `models/pairs-matched/triplets` begin with `survival-`. Check `timing-stability/survival-constant.json` (`fd11c2266b5c`), `survival-constant-events.json` (`4a564b3dee10`) and `survival-constant-spatial.json` (`40d4c42c7372`) below `$J/unified`.

### False alarm sensitivity

**The margin in the fraction of false forecasts is thin.** On the 24 starts the original predicted 470,186 cells at 20 dBZ and hit 91,887. The half adjustment predicted 540,392 and hit 105,699. This reduces the false alarm ratio from .80457 to .80440, with the difference's 95% interval [−.01337, +.01207]. The [deletion diagnostic](../scripts/fart_unified/development_stability.py) found the sign reverses in 11/24 single week omissions, 5/12 month omissions and 29/106 site omissions. The worst weekly increase was .00348. It also rose by .00401 on the middle hour of each timing sequence and by .00156 on F36–47 alone. Neither daily sample showed a sign reversal on omitting any week, month or site. The +3 per 1,000 clear-cell limit is a different measure. It held throughout these deletions.

| Half adjustment at F36–60 | First frame FSS / equal | Middle | Final |
|---|---:|---:|---:|
| 24 starts | +.01852 / +.00114 | +.01171 / +.00061 | +.01564 / +.00195 |
| Daily | +.02799 / +.00512 | +.02674 / +.00555 | +.02422 / +.00552 |
| Separated | +.03277 / +.00680 | +.03471 / +.00376 | +.03060 / +.00605 |

On the 24 starts 49,552 of the 56,394 net extra false cells were in originally unsupported territory, alongside 10,923 of 13,812 net extra hits. That is the most consequential place to check whether growth should be allowed. Keep the new 2026 verification closed until the pre-draw and transition work has been compared and a single method is locked.

## Second national forecast with the timing adjustment at 11:55 UTC

**The half adjustment was inexpensive and removed 19,083 changes at 20 dBZ.** [The replay](../scripts/fart_unified/continental_amount.py) on Vibe matched each earlier original and limited-area forecast hash. The 10Z experiment covered the full grid from F12 through F60, protected F12–15 and preserved the previous local coverage result through F35. The specific new calculation took a median of 16.67 ms per late hour on one CPU. The whole replay including loading, forecast calculations and checks took 478.34 s, with peak memory of 3,326 MiB. The archived inputs have the [same reconstruction limitation](#continental-engineering-replay-at-1113-utc). This test makes no accuracy claim.

- In F36–60 the new rule reduced the number of changed classifications from 112,212 to 93,129. Of those, 46,553 became wet and 46,576 became dry relative to the reconstructed original. This leaves 1,160,053 wet cell-hours versus 1,160,076 originally. The almost identical total on this **single** national case does not establish the false rate.
- The adjustment kept all ≥35 dBZ returns and retained exactly the local coverage map’s 5 dBZ footprint. That footprint is still 3.20% larger than r29a at these hours. At 20 dBZ the longest straight edge on the trial was 20 cells (60 km) at F60 versus a maximum of 15 on the original. Across the 32, 96 and 128 cell grid intervals, the edge density ratios against immediate neighbors were .991, .973 and .982. Inspect individual long edges before deployment even in the absence of a systematic excess.
- Receipt `a1b3e1e1786f` under `$J/unified/continental/2026122810/survival-constant/audit.json`. Tests on Vibe passed 864 checks across analysis, lifetime, moisture, echo and storm modules. The previously seen NumPy import size warning remains. No release, cache policy or service changed. The M5 completed the 48 native formation fits, receipt `3cddf906fe00`. Leave the Mac power settings under owner control.

## Where to check false coverage at 11:55 UTC

Focus next on F36–60 cells where the original drawing step has no support. Check the raw 3 km suggestions captured on the M5 before blending, after blending and after allocation. Compare weather, point, mean, tails and rotated inputs with identical masks. Count 20 and 25 dBZ, a small group of at least four 20 dBZ cells in 3×3, and the two later filter stages. As a proximity control compare new draws with other dry candidates in the same 33 km neighborhood, site and valid time. Show the full eligible population, hits, false alarms, retained fraction and contribution by week. The comparison asks whether the raw guidance knows where to draw more precisely than its surroundings. Generate the locations without radar, then use radar solely to score. Look at 2024 before 2025. No change to the amount allowed on the basis of the diagram alone.

### Dry forecasts on the 2024 comparison at 11:58 UTC

The [dry cell diagnostic](../scripts/fart_unified/dry_diagnosis.py) on the signed half adjustment found 4,484 hits in 15,329 late moderate echo calls on unsupported ground. Their observed wet fraction exceeded nearby unselected locations on dry terrain by 3.73 percentage points. It differed for small groups (fewer than four 20 dBZ calls in a 3 by 3 window, −.08 points, 174/872 hits) versus larger groups (+3.94 points, 4,310/14,457). The former represent under 6% of all additions. A single week had more than half of the total dry-area hits. Only 374 calls had an original ≥20 dBZ echo within the 33 km box at either prior hour. Check whether the contrast in groups and the evidence for calls at or above 25 dBZ also appear on 2025 before considering a size or strength test. Any such test must include matched coverage and a timing check. No candidate tuning from the later 2026 sample.

### 2025 check on small echoes at 12:03 UTC

**Keep the small echoes.** On 24 starts at F36–60, the half adjustment made 60,475 calls at 20 dBZ where forecast support was absent. It hit 10,923 of 1,068,130 measured wet cells there (1.02% of them). Precision on the calls was 18.06%, versus the regional wet frequency of 4.18%. Comparing only calls with at least one nearby unselected measured location, the average difference was +1.87 percentage points [+1.10, +2.43]. The comparison uses a separate control average for each call in the same 11×11 square at the same valid time and site. A hit here does not imply an entire storm was correctly forecast.

| 2025 group | Calls | Hits | Precision | Lift against nearby unselected dry ground |
|---|---:|---:|---:|---:|
| Four or more in 3×3 | 57,815 | 10,457 | 18.09% | +1.87 pp |
| Fewer than four | 2,660 | 466 | 17.52% | +1.00 pp |
| At least 25 dBZ | 29,188 | 5,406 | 18.52% | +1.80 pp |
| Fewer than six in 11×11 | 376 | 60 | 15.96% | −.35 pp |
| No prior visible echo within 11×11 | 58,796 | 10,646 | 18.11% | +1.82 pp |

The group contrast on 2024 barely carried over. Removing the smaller groups would cost 466 hits in return for avoiding 2,194 false cells, an improvement in whole-map precision of just .01 percentage point. Almost all additions are far from the recent forecast footprint. Altering the treatment of small areas or weak echoes alone is unlikely to close the gap. The 2024 and 2025 `dry-diagnosis/{extra,fit}-comparison.json` receipts start `9ee7a2ed4e16` and `4d97f1b4928a`. The onset calculation requires a measured clear previous hour within the same three-hour sequence. Forecast selection does not read that information.

## Checking the 60 km line at 12:03 UTC

[The saved maps](../scripts/fart_unified/continental_boundaries.py) let us trace the longest late 20 dBZ line to F60 near 36.834° N, 120.672° W in central California. The line separates **different intensities of rain**. Every cell along both sides is above 14 dBZ. Median intensity on one side is 16.74, on the other 21.74. The original had the same crossing at 16 of 20 positions, the fixed three-part map at 19, the location variant at 18 and the mild coverage adjustment at 20. The later local count and two-hour adjustment kept all 20. The edge is between columns 221 and 222, away from a 32, 96 or 128 column boundary.

On the nine saved examples between F16 and F60, there were 229 straight 20 dBZ stretches of at least eight cells on the original and 243 on the revised version. Seven versus eight reached 12 cells, zero versus one reached 16. The [boundary check](../scripts/fart_unified/continental_boundaries.py) matched the independently measured maximum on both axes on all 12 saved examples at 5 and 20 dBZ across seven forecasts. Receipt `a4df7dc59842` in the national experiment's `survival-constant/boundaries.json`. One launch is insufficient to establish the frequency of hard edges. Vibe passed 871 tests, with the known import warning.

## Rebuilding the same forecast at 12:32 UTC

A migration check uses [portable_weather.py](../scripts/fart_unified/portable_weather.py) to rebuild the last two r29a hours and the three evaluated hours. [portable_model.py](../scripts/fart_unified/portable_model.py) generates six first-stage estimates from two banks of three network fits, uses the matched estimates for the calibrated local and regional probabilities, and passes the full-radar bank into the generator. It applies the overlapping placement, local amount limit and two-hour protection used in `survival-constant`. All weather measurements stop at launch. The two preceding maps use the original same-issue FART forecast. A separate [development replay](../scripts/fart_unified/portable_replay.py) audits the result against existing files.

* On Vibe the first control-only check of launch `473402` used the original three-hour sequence implementation. One cell crossed the 5 dBZ cutoff. All 13,385 moderate and 45 strong cells agreed. This took 190 s on one CPU. Receipt `324f6a0fefe4` under `unified/continental/rehearsal/preflight-extra.json`.
* The initial five-hour self-check failed at FSX, lead 54. It counted coincident missing 700 hPa quantities over terrain as different. Weather matched wherever available and missing masks matched. Restrict paired missing values to RH and vertical pressure motion at that level. Different support, nonfinite other channels, changed noise and mismatched masks fail the comparison. Earlier aborted methods remain separate.
* Vibe re-fetched ABI infrared and water vapor at all 36 launches. It recovered 3,105 of 3,166 pre-issue site pairs (1,050 of 1,071 on 2024 and 2,055 of 2,095 on 2025). Every file matched its M5 SHA-256 and all 61 gaps agreed. The later scan ended between 718 seconds before issue and launch. The two scans are at or before the requested times. Coverage gaps stay flagged. The first cross-host tests below used M5's frozen two-scan predictors, including records still downloading on Vibe.
* Recomputing the first complete set of 336 atmospheric frames on Vibe changed 16,315 of 33,718,272 normalized non-radar features, with mean absolute change 0.0000003175. The 36 differences larger than .02 were in pressure tendency. Reprocessing all local launch scans changed 51 of the radar feature values by at most .000489. The M1 atmosphere comparison changed 101 values by at most .000977.

| Launch 473402 over 5,505,024 matched positions | 5 dBZ calls changed | 20 dBZ calls changed | 35 dBZ calls changed |
|---|---:|---:|---:|
| M1 CPU control vs archived r29a | 0 | 1 | 0 |
| Vibe CPU control vs archived r29a | 1 | 0 | 0 |
| M1 CPU with stored atmospheric predictors vs archived adjustment | 0 | 40 | 0 |
| Vibe CPU with rebuilt atmospheric predictors vs archived adjustment | 2 | 41 | 0 |

Holding both M5 starting maps and the weather fixed also left 40 of 17,622 moderate calls different. Before the two-hour adjustment there were 52 changed moderate calls in the combined regional placement map. Giving the amount and two-hour functions their original inputs removed all differences downstream. Inspect the two probability heads next. At late leads alone Vibe had 1,462 calls vs 1,477 in the stored experiment. These are differences between forecasts, **not** observed errors. No change to the live 3 km maps. The M1 and Vibe receipts under `unified/portable/extra` start `4d5df9011181` and `0dc125478de9`.

Vibe began the full CPU [paired forecast](../scripts/fart_unified/portable_pairs.py) on the 12-launch 2024 calendar at 12:31 UTC. It uses the freshly rebuilt fields throughout. Check `$J/storm/logs/cpu-pairs-extra.log` and `$J/unified/portable-pairs/extra`. Freeze both unrounded forecasts together, revalidate inputs and all maps, then run [portable_score.py](../scripts/fart_unified/portable_score.py) with the resulting receipt digest. Repeat for `fit` on 24 launches. Keep cross-host differences separate from radar skill. Both commands reject the independent calendar. The 883 relevant tests passed with the existing import warning.

## Restoring the trained sensor split at 12:36 UTC

**Found and corrected an experimental replay error.** The archived [development forecaster](../scripts/fart_unified/forecast.py) masks the launch radar channels of `pairs-matched` after F12. The [daily test](../scripts/fart_unified/trio_maps.py) uses the same rule. The separate `full` ensemble uses the two pre-issue scans at all leads. The first CPU replay and earlier national rehearsal inadvertently gave radar to both. This affected the probabilities used for placement and regional amount. The archived development scores already used the intended rule. No live FART input changed.

A substitution test used the original M5 probabilities at launch 473402. Over 336 frames there were 127,754 differences above .01 across six probability outputs of the matched network. The largest was .21671. With its original input rule restored, the largest difference was .000244 and no differences exceeded .01. Across 344,064 local probabilities the maximum difference became .000061, and across 5,376 regional probabilities it became .0000076. On identical generator maps, the 52 changed decisions at 20 dBZ fell to **zero**. All 19,264 calls matched before the local limiter. Restoring just the original regional probabilities left 26 disagreements, restoring just the original local output left 34.

The fix applies the input mask in memory to the three matched members and keeps the three full-radar members intact. Regression tests compare both branches to explicit historical channel selection with shared weather. Vibe passed 885 tests with the known import warning. The initial Vibe CPU issuance stopped **before saving a launch**. Its method stays in `unified/portable-pairs/extra` for provenance. Use only the new `unified/portable-pairs-v3/{extra,fit}` and `storm/logs/cpu-v3-*.log` for forecasts. Rechecking the first launch on M1. The [revised national replay](../scripts/fart_unified/portable_national.py) writes to `unified/continental/2026122810/matched-v3`. At every applicable hour it must match both the original and the full-radar generator hashes. The previous national comparisons remain documented as a separate experiment with radar in both networks. They cannot establish equivalence to the development candidate.

## Storm placement check registered at 12:38 UTC

Following the input correction, M1 repeated the 336 frames with the original conditioning archive. Every adjusted 5, 20 and 35 dBZ decision matched the old experiment (104,845 / 17,622 / 45 calls). The rebuilt base still differed by a single 20 dBZ cell. M1 receipt `e25a3aaa2089` in `unified/portable/extra/473402-stored-v3.json`. The Vibe test uses independently rebuilt launch predictors.

**Additional diagnostic before opening any new verification year.** On both historical calendars compare the signed `survival-constant` map with r29a for contiguous echoes at or above 20 dBZ. First use actual area. Then trim each forecast separately to the smaller of the two predicted areas in that radar scene using the existing equal-area ranking. Observations determine the valid footprint only for scoring and never set the budget. A storm for this diagnostic is one eight-connected feature with at least nine grid cells. Also repeat with at least 121 cells to detect mergers and large systems. Use the established one-to-one assignment at 33 and 99 km, maximizing the number of distinct radar matches before minimizing centroid distance. Record misses, unmatched forecast objects, CSI, median displacement where paired, boundary sensitivity and paired week uncertainty. Use the same F16–35 and F36–60 split and separate F36–47 and F48–60. This measures connected radar areas. It cannot establish the location of individual severe updrafts. It supplements the existing release criteria.

## Matching distinct radar features at 12:41 UTC

[Object check](../scripts/fart_unified/storm_objects.py) on M1. At F36–60 there were 4,088 measured frames in the 24-launch 2025 test. Features are counted per scene and can recur in time or in overlapping radar windows. Values below are counts of connected ≥20 dBZ features and one-to-one centroid matches, unweighted by size. Paired 95% limits are from 8,000 weekly draws. Unmatched objects here are distinct from the per-cell user guardrail.

| Minimum pixels and radius | Area | Observed | Forecast r29a → revised | Matches | Unmatched forecasts | CSI gain [95% limits] |
|---|---|---:|---:|---:|---:|---|
| 9, 33 km | Actual | 8,203 | 3,067 → 3,937 | 438 → 672 | 2,629 → 3,265 | +.01816 [+.00801, +.02981] |
| 9, 33 km | Equal | 8,203 | 2,969 → 3,160 | 424 → 455 | 2,545 → 2,705 | +.00226 [+.00009, +.00427] |
| 9, 99 km | Actual | 8,203 | 3,067 → 3,937 | 1,116 → 1,571 | 1,951 → 2,366 | +.0387 [+.0185, +.0620] |
| 9, 99 km | Equal | 8,203 | 2,969 → 3,160 | 1,090 → 1,137 | 1,879 → 2,023 | +.0031 [+.0003, +.0060] |
| 121, 33 km | Actual | 1,460 | 687 → 837 | 35 → 50 | 652 → 787 | +.0057 [+.0002, +.0116] |
| 121, 33 km | Equal | 1,460 | 671 → 666 | 34 → 34 | 637 → 632 | +.00004 [−.00130, +.00143] |

Actual smaller-object matches increased by 40 at F36–47 and 194 at F48–60. Holding area fixed gave only 15 and 16 additional matches. At equal area the median 33 km matched separation fell from 20.17 to 19.77 km but the paired CSI interval includes zero after removing components touching a missing-data boundary. At 121 pixels and 99 km, equal-area matches also tied, 196 each. On 2024, nine pixels and 33 km, 190 → 250 actual but only 186 → 187 at equal area. Reports under `unified/objects/{extra,fit}.json` have digests `a754850d2d2b` and `9e1168d1cc59`. These diagnostics support a coverage improvement with much smaller evidence for more accurate placement.

**Follow-up check.** More fragments allow more candidate matches even after conserving wet area. Hold the forecast component count fixed *within every map* at the smaller of the two counts. Trim by largest area first with deterministic ties. Check peak intensity ordering separately. Compare both after the equal-area operation and on the original object shapes. A count cap selects centers only and does not re-equalize the area of selected objects. Test without any weather outcome in the selection step or change to the forecast.

## Equal numbers of storm forecasts at 12:43 UTC

The M1 [shortlist comparison](../scripts/fart_unified/storm_shortlist.py) removed any clear advantage in individual centroid placement. For the 24 launches in 2025, nine or more cells, F36–60 and 33 km, limiting each forecast to the same number of candidates in each frame gave the following results. Matched count changes include 95% weekly resampling limits.

| Initial areas | Selection | Centers retained per forecast across scenes | r29a matches | Revised matches | Change |
|---|---|---:|---:|---:|---|
| As issued | Largest first | 2,878 | 419 | 417 | −2 [−19, +14] |
| As issued | Strongest first | 2,878 | 425 | 412 | −13 [−33, +6] |
| Equal wet area first | Largest first | 2,845 | 411 | 417 | +6 [−10, +21] |
| Equal wet area first | Strongest first | 2,845 | 414 | 419 | +5 [−16, +25] |

The first equal-area check with no count limit had a 31-match gain. More candidate centers explain much of it. With ≥121 pixels the largest-first count comparison tied at 33 matches each after equal-area trimming. The result at 99 km was 192 and 193. In 2024 the nine-pixel, 33 km, equal-area and largest-first counts were 175 and 178, a difference of +3 [−7, +13]. Receipts `unified/objects/{extra,fit}-counts.json` begin `fc9d65295337` and `19cff2332a19`. Keep the neighborhood result and the object result separate in any announcement. These are radar scenes, not unique storms.

## National input correction and Vibe replay at 12:45 UTC

[Corrected national replay](../scripts/fart_unified/portable_national.py), `unified/continental/2026122810/matched-v3/audit.json`, SHA-256 `9eb359facf015179b405a34e86f5405da4abd19b835b6add52729749461f26be`. Same 10Z archived issue, including the original reconstruction limitations. All original and full-radar generator checks matched, no change to F12–15. The [second boundary audit](../scripts/fart_unified/portable_boundaries.py) checked both input histories and decoded the viewer fields. All strong cells stayed protected. The observed counts below are from the private forecast grids and do not use later weather.

- F36–60 had 92,896 changes at the 20 dBZ threshold against the original. There were 46,820 additions and 46,076 removals. Aggregate wet cell-hours went from 1,160,076 to 1,160,820 (+.064%). The 5 dBZ footprint remained 3.20% larger than r29a. The earlier run with both radar inputs predicted 1,160,053 moderate cell-hours.
- At 32, 96 and 128 cells, boundary density ratios were .992, .975 and .983. The longest late line at 20 dBZ was still 60 km at F60. Both sides are wet and the original contained 16 of those 20 crossings. The nine saved F16–60 examples had 242 lines of eight or more cells vs 229 in the original and 243 under the earlier two-radar policy. Boundary receipt `56ed9255535d`.
- End-to-end private replay took 459.1 s on one Vibe CPU, peak process RSS 4,460 MiB. The sums of measured feature assembly, inference, generator, regional placement and late correction were 29.2, 74.9, 166.5, 19.3 and .83 s respectively. The 290.7 s total of those five steps excludes setup, observation collection and output. It is not an integrated operational latency measurement.
- The first development CPU pair built with independent Vibe radar and atmospheric predictors differed from the stored candidate by one of 17,622 decisions at 20 dBZ, two at 5 and zero at 35. The original r29a had zero moderate or strong changes and a single 5 dBZ difference. No dry mask changed. File `unified/portable-pairs-v3/extra/473402.npz`, SHA-256 `c602cfb0d745`. Since 12:44 both calendars have been running on Vibe. The mounted r29a release passed all 240 file and 15 companion checks. Vibe passed 891 analysis, moisture, lifetime, echo and storm tests with the existing NumPy warning. Public forecasts remain unchanged.

## Entire scenes with no forecast echoes at 12:55 UTC

[Case audit](../scripts/fart_unified/scene_audit.py) and [reproducible comparison](../scripts/fart_unified/scene_plot.py) for the original matched `survival-constant` experiment. Use the same archived radar observations and intersect both forecasts with the same measured footprint. Check the recorded scores and every forecast file digest before selecting examples. Each scene is one site, launch and valid hour, so nearby sites and repeated hours can describe the same system. A substantial scene here means at least 121 grid cells at 20 dBZ or higher within the measured area, regardless of connectivity. The distinct storm object test above uses a different definition.

| F36–60 | 12 launches in 2024 | 24 launches in 2025 |
|---|---:|---:|
| Radar scenes | 2,032 | 4,088 |
| Substantial | 636 | 1,406 |
| No 20 dBZ forecast in either version inside measured area | 373 | 868 |
| Observed 20 dBZ cells in those misses | 305,541 | 825,853 |
| Of those, original weather support prohibited echoes | 278,519 | 796,588 |
| Measured 20 dBZ cells across substantial scenes | 647,279 | 1,603,494 |

In 2025 the candidate alone put at least one moderate cell somewhere in the measured area in 186 substantial scenes, the original alone in three. Neither forecast reached even 5 dBZ in 813 of the 868 misses within the measured area, or in 731 anywhere in the valid 384 km square. Of the missed cells, 96.46% had no r29a support. These counts measure absence. A return in the wrong part of a square can still count as present.

![Four comparisons of r29a, the candidate and 2025 measured radar at 3 km](fart-radar-placement-2025.png)

The first three examples are the 10th, 50th and 90th percentiles of the change in 33 km FSS for the 406 substantial 2025 scenes with at least one forecast also reaching 121 moderate cells. The last is the median by observed area among the 868 complete misses. The gray background excludes unmeasured locations. In storage use `$J/unified/scenes/{extra,fit}.json` with hashes `3ace8b0619d6` and `9b4d01fa0cc0`. No hand-selected improvements, later weather inputs or model-derived observations were used.

## What the forecast knew in blank regions at 13:01 UTC

[Regional risk](../scripts/fart_unified/silent_risk.py) measures what the networks knew before rendering. The primary diagnostic uses the average of four central 96 km coverage estimates in each forecast square. Restrict to F36–60 with both forecasts entirely below 5 dBZ. A second target requires nine connected 3 km cells reaching 30 dBZ, using eight-way connectivity. Compare sites sharing an issue and valid hour. An AUC of .5 corresponds to a tied or random ordering. Intervals use 4,000 paired resamples of launch dates. Development only.

| Calendar | Entirely blank | Substantial | Same hour AUC | At least one 30 dBZ core | Core AUC |
|---|---:|---:|---:|---:|---:|
| 2024 | 1,477 | 296 | .7233 [.6597, .7812] | 234 | .7425 |
| 2025 | 2,937 | 731 | .6856 [.6529, .7212] | 547 | .6975 |

On 2025 the raw forecast achieved .6851. The multi-scale network's difference from raw spanned −.00178 to +.00324. Broad wet risk exists even in blank forecasts. The regional head added little here. The 2024 80th percentile of mean coverage (.049672) identified 451 blank 2025 scenes, of which 243 (53.9%) were substantial and 207 had a core. The overall substantial fraction was 24.9%. These 451 accounted for 254,944 of the 676,277 measured moderate cells across blank scenes. The 95th percentile identified 52 substantial scenes in 106. These cutoffs describe risk and are not a new production threshold.

[Within-scene ranking](../scripts/fart_unified/silent_location.py) then gave each method the same fraction of the measured area. The test uses observed coverage only to score placement. Never pass this footprint to a running model. For each selected scene at the 80th percentile cutoff, rank by the point network and take its top 1%. Compare a uniform draw of the same size and an equal quota from the same predicted field rotated 180 degrees. The radar stays fixed.

| Calendar | Selected | Hits / slots | Actual | Uniform expected | Turned 180° | Difference vs turned, 95% interval in points |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | 296 | 1,788 / 21,172 | 8.45% | 4.91% | 10.30% | −2.91 to −.91 |
| 2025 | 451 | 4,381 / 32,276 | 13.57% | 7.90% | 11.78% | −.02 to +3.65 |

The 2025 precision range was 13.04–13.86% across .5%, 1%, 2% and 5% area quotas. Turning the forecast scored better in 2024. A 13.57% hit rate in blank regions would worsen the candidate's pooled false-alarm share if the rest stayed fixed. It needs approximately 19.6% marginal precision for that comparison. **Do not simply light up high-risk blank regions.** This is useful evidence for a probabilistic product or better initiation inputs. For deterministic maps keep testing the generator before allocation. Files under `$J/unified/scenes` include `silent-report.json` (`c2f8037c090b`) and `location-report.json` (`436e287c2c35`). Nine scene and risk unit tests passed on Vibe.

## Are the missed radar returns reliable at 13:08 UTC

The figure's KDIX example suggested a second issue. [Native-gate sensitivity](../scripts/fart_unified/polar_audit.py) recovered each original NEXRAD Archive II volume and compared every measured 3 km composite cell with the frozen development target. It also verified the five-gate range maximum and sweep selection beam by beam. All four examples matched. One regenerated KFTG compressed file differed in bytes across hosts. The actual verification array matched including the missing mask. No archived labels, inputs or release scores were changed.

The original screen removes reported correlation below .78 for reflectivity under 50 dBZ, retaining missing correlations and strong returns. Compare .90 and .95 with these exceptions and a further .95 variant that drops missing correlation under 50. A low correlation can occur with biological targets, mixed precipitation and hail. Treat this as a sensitivity check only. See the [NOAA dual polarization guide](https://www.noaa.gov/jetstream/dual-polarization) and [NWS dual polarization reference](https://www.weather.gov/media/crp/DualPol_OnePager.pdf#page=1).

| Example | Original 20 dBZ cells | At .90 | At .95 |
|---|---:|---:|---:|
| KEOX | 768 | 768 | 766 |
| KDVN | 1,650 | 1,649 | 1,647 |
| KFTG | 1,771 | 1,762 | 1,751 |
| KDIX | 497 | 165 | 55 |

Use a fixed hash of site, launch and lead to sample 48 substantial scenes in each group in 2025. The groups use forecast presence anywhere within the measured support. They say nothing about the exact location of the hit.

| Group | Launches represented | Total cells originally | Cells at .95 | Scenes still substantial at .95 | Scenes losing over half their area |
|---|---:|---:|---:|---:|---:|
| Neither forecast had ≥20 | 22 | 47,687 | 45,518 | 43 / 48 | 5 |
| Candidate alone had ≥20 | 11 | 41,832 | 27,815 | 26 / 48 | 26 |
| r29a had ≥20 | 17 | 76,149 | 75,123 | 45 / 48 | 4 |

The additional zero-observed candidate-only stratum had one eligible scene and no hits to test. The complete misses mostly survived. The selected KDIX example was unusually sensitive. The candidate-only sample was also highly sensitive, particularly in a few launches. Check exact matched cells before interpreting. The [M1 audit](../scripts/fart_unified/polar_hits.py) is measuring each 2025 late scene where either forecast received credit. It retains the original denominator and includes all zero-hit forecasts. A stricter screen cannot add a hit. Store raw volumes only in memory. The 4- and 145-scene receipts in `$J/unified/qc/{examples,sample}` are `15ebf2e48694` and `c31fc1b8e24d`.

## Native initiation forecasts at 13:18 UTC

The [48 formation fits](../scripts/fart_unified/formation_fit.py) were applied on M5 to all 12 and 24 launches. All arms used the same generator, noise and final allocation. The matched parent uses three lead groups and the same fixed allocation. Compare it separately with the original published r29a method. `weather` adds the initiation head without the 6 km predictors. `rotated` deliberately misplaces the native inputs. For these development results, FSS and the equal-area change are 20 dBZ at 33 km for F36–60, relative to r29a. Positive false coverage is extra alarms per 1,000 radar-clear cells.

| Initiation input | 2024 ΔFSS | 2024 equal | 2024 false | 2025 ΔFSS | 2025 equal | 2025 false |
|---|---:|---:|---:|---:|---:|---:|
| Weather | +.01045 | +.00179 | −.302 | +.01381 | −.00072 | +1.124 |
| Point | +.01030 | +.00178 | −.329 | +.01350 | −.00071 | +1.099 |
| Mean | +.01029 | +.00179 | −.328 | +.01350 | −.00071 | +1.098 |
| Tail | +.01036 | +.00179 | −.320 | +.01360 | −.00071 | +1.109 |
| Rotated tail | +.01038 | +.00179 | −.323 | +.01359 | −.00072 | +1.109 |

All five passed the pooled 2024 development checks. All five failed equal-area placement on 2025. The 2025 tail arm increased FSS from .13764 to .15124 with interval [+.0048, +.0253] for the change. Its false-alarm share fell .685 percentage points. The [probability evaluation](../scripts/fart_unified/formation_score.py) showed a modest 2025 onset Brier change from .022551 to .022187, almost identical under point and rotated inputs. With no r29a support the 2025 Brier scores were .038804 matched, .038796 point and .038796 tail. Paired tail vs point intervals included zero for all three tasks on both calendars. No persuasive reason to incur native physics cost for this version.

[Trace through the generator](../scripts/fart_unified/dry_diagnosis.py) for measured F36–60 cells where r29a weather support was zero. Each entry is hits / predicted cells at 20 dBZ for tail inputs.

| Stage | 2024 | 2025 |
|---|---:|---:|
| Raw generator | 18,387 / 106,771 | 38,215 / 243,950 |
| After intensity blend | 8,135 / 35,015 | 18,967 / 97,286 |
| After final allocation | 2,814 / 10,337 | 9,331 / 37,872 |
| Discarded during blend | 10,252 / 71,756 | 19,248 / 146,664 |
| Discarded during allocation | 5,321 / 24,678 | 9,636 / 59,414 |

On 2025 the last filter kept cells with 24.64% precision. The cells it removed had 16.22% precision, down from 21.56% in 2024. Avoid dropping that filter. Of 1,068,130 measured wet cells in the original unsupported area, the matched parent hit 9,104, weather 9,502, point 9,250, mean 9,249, tail 9,331 and rotated 9,319. Tail added 233 hits and lost six versus the matched parent. Just 20 hits came from locations previously ineligible.

**[Maximum possible reach](../scripts/fart_unified/formation_reach.py)** with the same probabilities and an artificial 80 dBZ proposal was 95,222 eligible hits after blending and 34,643 after allocation on 2025. Even an unlimited intensity proposal would only reach 3.24% of those unsupported wet cells under this rule. This upper bound concerns the tested tail inputs, thresholds and drawing process. It is separate from the actual hit rate of .87%. The corresponding 2024 figures were 42,337, 10,732 and 2,814 of 421,999. Test conditional persistence upstream of the generator next.

Files under `$J/unified/models/formation/{extra,fit}` include forecasts `2ea00142c3de`, `9f53c0baedc2`, `dry.json` `fd7d2652aec8`, `e3f836d543cf`, and `reach.json` `412bf965315c`, `a3452ad12cb8`. M5 retains the probabilities and Vibe holds the 3 km maps and completed scores. The Vibe stage reports are `$J/unified/dry-diagnosis/{extra,fit}-raw.json` `1d0fd30fd64d`, `c0a3ce5c8ff7`.

## Forecast history and the first timing tests at 13:22 UTC

**The first map test does not establish a benefit from advecting forecast echoes.** M5 completed all three [families of fits](../scripts/fart_unified/transition_fit.py). Five configurations × three seeds in `transition` (`16f6b2aea28f`), three supervised fits in `transition-observed` (`b058a6cd9af2`) and two path configurations × three seeds in `transition-path` (`60f60eea94aa`). They fit 2020–23 and use disjoint parts of 2024 for epoch selection and calibration. There are 24,513 training and calibration windows. Training radar at preceding hours supplies targets for the extra supervision. In operation only forecasts from the same FART issue and measurements available by launch are allowed.

[History](../scripts/fart_unified/transition_model.py) includes one and two earlier r29a forecasts, with static or flow-relative positions. Check a shared forecast against an interpolated lead embedding from F04 through F60. Conditions select persistence or initiation, with clearing as the complement of persistence. A missing upstream observation or absent forecast support is represented separately. The [latent path network](../scripts/fart_unified/path_model.py) sums over the four possible wet and dry histories. No verifying radar selects a forecast branch. Original 5 and 35 dBZ classifications stay fixed for these [late adjustments](../scripts/fart_unified/transition_forecast.py).

| Map variant | 2024 ΔFSS | 2025 ΔFSS | 2025 equal-area change | 2025 false per 1,000 change | Failed pooled checks in 2025 |
|---|---:|---:|---:|---:|---|
| Weather only | +.02149 | +.02017 | +.00131 | +2.756 | None |
| Previous forecast in place | +.02090 | +.01928 | +.00135 | +2.608 | Retention |
| Advected forecast | +.02117 | +.01952 | +.00131 | +2.665 | Continuing vs clearing |
| Both, shared across leads | +.02141 | +.02007 | +.00125 | +2.714 | Continuing vs clearing |
| Both, conditioned by lead | +.02149 | +.02010 | +.00125 | +2.718 | Continuing vs clearing |
| Both, reversed flow | +.02156 | +.02026 | +.00126 | +2.737 | Continuing vs clearing |
| Both, history disabled at inference | +.01973 | +.01793 | +.00123 | +2.420 | None |
| Both, location adjustment only | +.02158 | +.02044 | +.00119 | +2.766 | None |
| Both, conditional adjustment only | +.02665 | +.02680 | +.00135 | +3.707 | False coverage, two-hour lingering and separation |
| Advected, conditional adjustment only | +.02722 | +.02759 | +.00157 | +3.815 | False coverage, both lingering checks and separation |

On 2024 only the static history arm failed a pooled check, for retention. In 2025 the last two rows have the highest unadjusted gain and exceed the owner's +3 limit. Weather alone had an FSS change interval of +.0097 to +.0332 but a fragile −.033 percentage point change in false-alarm share. With both histories the late separation of continuing and clearing cases fell. Reversing the wind did not make placement detectably worse. Use daily and separated cases before selecting a forecast. Review `$J/unified/models/regional/{extra,fit}/shift-*/report.json` on Vibe.

### F04 to F12 rankings

[Short forecasts](../scripts/fart_unified/transition_short.py) cover 272 launches and 1,371 examples from 2025. When each network must select the same number of cells within the projected footprint, the spatial ranking improves for F04–09. The lowest probability error over all measured cells still comes from the original uncalibrated network. The two diagnostics answer different questions.

| 2025 arm | F04–09 hits of 50,144 calls | F04–09 FSS | F04–09 Brier | F10–12 hits | F10–12 FSS |
|---|---:|---:|---:|---:|---:|
| Raw | 11,771 | .14391 | .029638 | 2,356 | .04340 |
| Calibrated | 11,772 | .14391 | .029888 | 2,357 | .04339 |
| Static | 12,287 | .15186 | .029986 | 2,331 | .04286 |
| Advected | 12,022 | .15045 | .029986 | 2,283 | .04548 |
| Both | 12,102 | .15018 | .029892 | 2,348 | .04410 |
| Extra radar supervision | 12,176 | .15151 | .029909 | 2,330 | .04388 |
| Path | 12,128 | .15225 | .029941 | 2,287 | .04220 |
| Latent path | 12,092 | .15150 | .030007 | 2,327 | .04287 |

For the 882 earlier cases the placement gain over calibrated was +.00795 [.00271, .01348] for static history and +.00834 [.00295, .01398] for path. For 489 later cases both intervals included zero. Keep the F04–12 maps unchanged. A separate short-range development test could use these signals to rank the existing echo area for F04–09 only. The short reports under `$J/unified/models/{transition,transition-observed,transition-path}/short` have hashes `22aacab08195`, `1b058cb6a1fe` and `910149f042ef`.

### Recovery and storage at 13:22 UTC

- Vibe restarted around 13:12 UTC. All six core services returned, the public API still listed a complete 12Z F00–84 run, and the 13Z cycle began normally. Vibe resumed the private v3 forecasts after eight and six completed launches respectively. Verification resumed after eleven 2025 launches. M5 finished the remaining training and the M1 radar audit continued. No production code, units, weights or retention changes were made.
- A verified duplicate of the earlier, separate `$D/episodes/future/b*.npz` research cache was removed only from M5. The complete 1,500 files remain on Vibe with 4,863,908,838 bytes and a matching `$J/unified/cache-check/episodes-future.json` inventory on both machines (`6dad76be995d`). Free space on M5 did not immediately rebound. No system snapshots or backups were changed.
- Current practice is to score the smaller 12/24 development sets on Vibe when possible. After copying a forecast set, read each file's hash against the same receipt on both hosts before releasing just the experimental M5 map copies. Vibe retains the 3 km arrays, M5 retains the method, receipts and trained weights. To restore, copy the numbered NPZs to the same relative directory. The paired CPU replays on Vibe use independent copies of original inputs.
- Vibe passed 902 related tests with the existing NumPy import warning. Public r29a remains unchanged. The independent 2026 check has not been opened.

## Transition decision at 13:34 UTC

**Proceed with the simpler [half adjustment](#conditional-amount-results-at-1150-utc) as the sole finalist, subject to the CPU replay checks.** All ten original motion variants, all five variants using observed clearing as an extra training target, and all six path variants exceeded the one percentage point limit on two-hour lingering on separated 2025 cases. The simple rule passed this check on the same cases. Do not use the new motion fits for issuance. Keep r29a public. This decision was made without opening the independent radar.

| Adjustment vs r29a, F36–60 | 24 starts ΔFSS33 | 24 starts ΔFSS99 | Daily ΔFSS33 | Daily ΔFSS99 | Separated ΔFSS33 | Separated extra false per 1,000 | Separated 2h lingering, pp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Half adjustment | +.01529 | +.02793 | +.02625 | +.04367 | +.03264 | +1.452 | +.19 |
| Weather without history | +.02017 | +.03603 | +.03535 | +.05736 | +.04522 | +1.98 | +2.65 |
| Static and advected, by lead | +.02010 | +.03598 | +.03568 | +.05784 | +.04543 | +1.97 | +2.11 |
| Add observed transition supervision | +.02006 | +.03597 | +.03569 | +.05787 | +.04549 | +1.98 | +2.08 |
| Path | +.01937 | +.03513 | +.03524 | +.05731 | +.04526 | +1.94 | +1.61 |
| Latent path | +.02005 | +.03592 | +.03535 | +.05742 | +.04525 | +1.96 | +1.84 |

- [Direct comparisons](../scripts/fart_unified/component_effect.py) re-read both signed map sets and verify the published forecast counts. Paired intervals below use 8,000 resamples of weeks with replacement, by issue week for the starts and valid week for the daily sequences. These are separate diagnostics on related weather, without corrections for the number of variants tried.
- At fixed area **both histories helped on the daily sample**, gaining .000597 [.000291, .000884] over weather alone and .000405 [.000170, .000648] on separated cases. At 24 starts the change was −.000021 [−.000190, +.000176]. Against reversed motion, the correctly oriented flow improved matched-area FSS by .000421 [.000059, .000827] on separated cases. It lost .000006 on the 24 starts. This is weak evidence for learning the actual wind direction.
- Extra training labels for observed transitions changed raw FSS versus both histories by −.000036 [−.000127, +.000038] on 24 starts and +.000015 [−.000088, +.000120] on daily cases. Latent histories improved the 24-start raw FSS against explicit paths by .000680 [.000282, .001011] and cost .000246 at equal area on daily sequences. Against weather alone, latent paths reduced stale echoes among the same initial r29a hits in both series. The unmodified output still trails too often on the separated cases.
- [Joint initiation and persistence before drawing](../scripts/fart_unified/joint_support.py) passed on 2024. On 24 launches, weather / point / tail / rotated gained .01550 / .01521 / .01527 / .01529 FSS, with +1.306 / +1.290 / +1.292 / +1.295 false per thousand. All lost .00062–.00064 at equal area. Tail gained .000058 [.000005, .000146] versus point but **zero additional equal-count hits**. Rotating the native forcing gained one equal-count hit. Reject all four.
- [Timing skill before drawing](../scripts/fart_unified/timing_skill.py) ranks the final hour only at common initial hits on the centered maps with both endpoints observed. The number kept in each example is the number r29a forecast at the end. This is a diagnosis with a known initial hit, unavailable to the operational forecast. Every paired interval for these changes against r29a includes zero. No direction was consistent across the three 2025 groups.

| Locations retained correctly, two hours later | 2024 out of 4,018 | 24 starts out of 6,993 | Daily out of 4,898 | Separated out of 1,576 |
|---|---:|---:|---:|---:|
| r29a | 1,709 | 3,642 | 2,398 | 793 |
| Weather only | 1,844 | 3,879 | 2,422 | 712 |
| Static | 1,738 | 3,728 | 2,573 | 794 |
| Advected | 1,755 | 3,549 | 2,530 | 779 |
| Both | 1,830 | 3,688 | 2,530 | 745 |
| Observed supervision | 1,833 | 3,652 | 2,532 | 748 |
| Path | 1,819 | 3,785 | 2,503 | 737 |
| Latent | 1,825 | 3,852 | 2,470 | 728 |

On Vibe use `$J/unified/timing-skill/{extra,fit,triplets}` with filenames starting `408a849199`, `e9b5a6589a` and `7ad8d48ea7`. Direct tests are in `component-effects/{fit,triplets}` under `both-hist`, `true-advect`, `history-rosa` (half adjustment to weather), `direct-labels`, `path-probs`, `path-quality`, `path-flow`, and the 24-launch `joint-peaks` and `joint-location`. Complete scores are under `models/regional/{extra,fit}` and `models/pairs-matched/triplets` in the individual `shift-*` and `joint-*` directories, with daily scores under `timing`. Joint initiation was limited to 2024 and the 24 starts. The Vibe scorer resumed from the individual signed counts after interruption. The complete M5 daily comparisons moved to Vibe after digest checks, freeing the duplicate map copies.

### First complete CPU replay

The [paired Vibe replay](../scripts/fart_unified/portable_pairs.py) on 2024 completed all 4,032 forecasts and scored 3,955 with measured radar. Across the 66,060,288 forecast locations, r29a had 51,636 at ≥35 dBZ, each retained at its exact intensity in the candidate. The paired reissue is essential. Against the prior Mac archive, nine 20 dBZ and two 35 dBZ decisions differed for r29a, 16 and two for the candidate. Both 35 dBZ differences on r29a were within .0005 dBZ of threshold. All 20 absolute r29a changes larger than 1 dBZ were flips between the −32 clear sentinel and a 5.000–5.005 dBZ return. Four support flags differed. The test compares new unrounded CPU forecasts to one another.

Late FSS .132266 → .148618, gain .016352 [.004081, .036278]. Equal-area gain .002292 [.000820, .004433]. False-alarm ratio .837972 → .820358. Extra false per thousand +.195. All 16 development checks passed. See `$J/unified/portable-pairs-v3/extra`, paired receipt `6c739d1d2171`, [score](../scripts/fart_unified/portable_score.py) `908c18b7886c`. The 2025 replay is in progress.

### Independent launch inputs

[The isolated sensor collector](../scripts/fart_unified/blind_inputs.py) verified all 30 station drivers, their four pre-issue surface histories and the frozen schedule. All 30 pairs of water vapor and thermal infrared scenes are available. It requests 2,207 pairs of launch radar scans. Each pair ends by the nominal issue and the earlier scan ends by issue minus 20 minutes. Use only these as optional predictors. Keep missing sensors missing. Collection cannot change the sample. No verifying radar was opened. The older radar archive has 80 exact site-time opportunities overlapping the schedule. The previously registered sensitivity check removes every nearby opportunity and leaves 3,196 whole windows before missing observations.

## Quality sensitivity and next check at 13:41 UTC

**A new concern before spending the one independent comparison.** The M1 completed all 592 late 2025 volumes containing an exact hit for at least one forecast. All 4,088 scenes, including the zero-hit scenes, remain in the totals. Original 20 dBZ scores are unchanged. The calculation repeats the native maximum after screening individual range gates, preserves ≥50 dBZ gates and keeps missing correlation in the first two tests. The last row asks for a return on two tilts. Neither test identifies precipitation unambiguously.

| 24 starts, F36–60 | r29a hits | Candidate hits | New hits where originally unsupported | Change in false-alarm share, pp |
|---|---:|---:|---:|---:|
| Registered radar | 91,887 | 105,699 | 10,923 | −.017 |
| Correlation ≥.90 where present | 91,060 | 100,699 | 6,783 | +.732 |
| Correlation ≥.95 where present | 90,644 | 98,213 | 4,728 | +1.104 |
| Require a reported value ≥.95 | 90,372 | 97,950 | 4,727 | +1.095 |
| Two tilts ≥20 dBZ | 76,057 | 83,762 | 4,937 | +.676 |

For the .95 diagnostic, 1,227 of 3,324 original unsupported hits remained on 17 September and 392 of 1,843 on 17 October. In contrast 730 of 780 remained on 3 July. The [M1 report](../scripts/fart_unified/polar_hits.py) is `$J/unified/qc/hits-fit/report.json` (`efa2660f2cd8`). All 592 scan receipts and the combined digest verified on Vibe. This sensitivity would reverse the earlier narrow false-alarm improvement. The original candidate stays fixed for now. Before opening the reserve, repeat on 2024 and verify ground precipitation separately. This is a check on what the target represents.

- Examine the 2024 and 2025 ASOS reports for station pixels that are within the same measured radar area. Match station, hour and footprint, require actual reports in both bracketing hourly records and use the pre-existing monthly gauge completeness rule. Count distinct station-hours only once. Use 3 km cells and 15 and 33 km squares centered on the site. Show direct hits, new forecast echoes and actual radar overlap, and a separate ≥.01 inch gauge check. A radar echo can occur without measurable ground precipitation.
- Recover native quality masks for the F36–60 development observations in case a forecast did not initially have a hit. Use the same clocks and require the original composite to reproduce at every measured point. Preserve measured support. Recheck both 33 and 99 km, fixed-area skill, coverage and timing on 2024 and 2025. Use cases with no 20 dBZ cells as unchanged under the stricter masks. Keep only compact quality masks and scan metadata.
- The 30 independent launches now have a [sealed predictor inventory](../scripts/fart_unified/blind_inputs.py) `3317f04d2ba1` with 2,138 of 2,207 possible pairs of pre-issue sweeps. All 69 missing pairs are listed in `$J/unified/independent-inputs/coverage.json`. The [verification reader](../scripts/fart_unified/blind_score.py) reproduced every 2024 paired score on 3,955 measured frames in a temporary rehearsal. No independent forecast has been registered and the independent outcomes are untouched. The launch files contain no verification data.

## Station check at 13:48 UTC

**There is reason to distrust some of the new echoes as precipitation.** The [station check](../scripts/fart_unified/surface_witness.py) follows the 13:41 plan. For each side of the nominal radar time take the last ASOS report in its hour. Require both wet flags, both gauges and two hours passing the station-month completeness rule. “Wet” includes a trusted trace, a positive gauge or a precipitation code. “Measurable” requires at least .01 inch in either report. A hit means radar and forecast coincide at ≥20 dBZ in a common measured cell. New unsupported hits require zero original forecast ≥20 anywhere in the window and no original physical support at **every** new ≥20 cell. Three and 15 km results are different neighborhoods around many of the same stations.

| Sample | Window | Complete station-hours | Wet reports / r29a hits | Wet reports / candidate hits | Wet reports / new unsupported hits | Measurable / new unsupported hits |
|---|---|---:|---:|---:|---:|---:|
| 2024 | 3 km | 9,654 | 28 / 28 | 32 / 32 | 1 / 1 | 0 / 1 |
| 2024 | 15 km | 8,378 | 80 / 82 | 81 / 95 | 1 / 13 | 1 / 13 |
| 2024 | 33 km | 6,908 | 127 / 146 | 134 / 178 | 3 / 27 | 2 / 27 |
| 2025 | 3 km | 19,688 | 70 / 75 | 78 / 91 | 2 / 10 | 2 / 10 |
| 2025 | 15 km | 17,069 | 192 / 218 | 199 / 253 | 4 / 29 | 3 / 29 |
| 2025 | 33 km | 14,136 | 270 / 327 | 280 / 400 | 5 / 66 | 4 / 66 |

In 15 km squares, 22 of the 42 new unsupported hits had clear skies reported in both observations. Only five of those 42 had a wet report and four had measurable precipitation. For comparison 272 of 300 original radar hits had a wet report, 236 measurable. These are small, clustered samples and different populations. We cannot identify an individual echo type from this. A gauge can miss rain elsewhere in its square or precipitation that evaporates on the way down. The discrepancy in both years and the native correlation test together argue for testing the supervision target before more spatial changes.

M1 initially stopped on a duplicate station-hour in the third 2025 launch. Some valid hours have coverage from two windows. Select the closest sampled antenna pixel by squared distance and break ties by site ID before looking at forecast or intensities. Keep the same choice at all square sizes, requiring the whole square to be observed. This removed 12 duplicates in 2025 and zero in 2024. All 2024 counts reproduced. Files on Vibe and M1 are `$J/unified/qc/ground-v2-{extra,fit}.json`, digests `920787d16433` and `b5de5162d611`. The reports cover 410 and 415 stations.

## One training change registered at 13:48 UTC

The observed ground discrepancy and the sensitivity of 2025 unsupported hits justify checking one change before using the reserved launches. Keep the original candidate and all its scores fixed. Repeat the **three full observation experts** with the same training data, seeds, network, loss, early stopping and masks, changing only the radar training targets. Require correlation ≥.90 instead of ≥.78 for individual sub-50 dBZ gates where reported. Preserve very strong gates and missing correlation as in the base reader. Reconstruct the full vertical composite and original cleanup before aggregation. Treat .95 and two tilts strictly as sensitivity tests. No post-issue ASOS, radar, correlation or quality mask is a forecast feature. Do not supply independent time periods to fitting.

- Reuse each distinct 2020–24 Level II volume across all original launch leads. Verify all original projected values exactly. Check the expected 9,795 unique site-times and 26,977 within-year examples. A target below 5 everywhere cannot acquire an echo by tightening the screen. Training years 2020–23, stop on 2024. Compare the two networks on matched 2024 and 2025 hours. First measure raw and corrected probabilities before drawing. Hold the original location and area operator fixed to isolate what changes during echo generation.
- Preserve the original score requirements and run forecasts without labels. Check both the registered scores and sensitivity on late measured radar, plus ground corroboration. Stop if the change only removes hits or breaks protection without improving the evidence for the new echoes. The 30-launch independent comparison remains closed. This decision supersedes proceeding immediately with the half adjustment.

## 2024 quality check at 13:53 UTC

M1 finished all 267 qualifying Level II volumes. The [diagnostic](../scripts/fart_unified/polar_hits.py) retained all 2,032 late measured scenes. The false-alarm ratio improved throughout in 2024, though the improvement shrank with the correlation screen. Original results remain frozen.

| Diagnostic | r29a hits | Candidate hits | New hits on unsupported ground | False-alarm ratio change, pp |
|---|---:|---:|---:|---:|
| Original | 35,646 | 40,962 | 4,484 | −1.761 |
| .90 | 35,491 | 39,462 | 3,146 | −1.174 |
| .95 | 35,322 | 38,559 | 2,417 | −.855 |
| .95 reported | 35,191 | 38,429 | 2,415 | −.857 |
| Two tilts | 29,001 | 32,640 | 2,744 | −1.132 |

The strongest single contribution again came from September. On 17 September, 1,052 of 2,452 unsupported hits remained under the .95 screen. The corresponding numbers on 3 May were 596 of 616. The Vibe and M1 report `$J/unified/qc/hits-extra/report.json` is `802c5798fa15`. Verified all 267 contributing files. The [full late fields](../scripts/fart_unified/polar_fields.py) are being reconstructed on the M5, including radar wet areas neither method forecast, to test neighborhood scores. [Training targets](../scripts/fart_unified/polar_targets.py) began on the M1. Target records only hold the four class counts and provenance. The independent test remains closed.

### Test and recovery notes

- On Vibe, 919 tests passed, including [issuance and verification isolation](../tests/test_plains_storm_blind.py) and [quality masks, station pairing and calendar boundaries](../tests/test_plains_storm_corroboration.py). The existing NumPy import warning remains. No platform code or services changed.
- The [single candidate issuer](../scripts/fart_unified/blind_run.py) is for the existing half adjustment only. Do not run it while comparing supervision targets. It validates the predictor inventory, forecast components and four development comparisons and takes a file lock. The [reader](../scripts/fart_unified/blind_score.py) also checks the CPU replays before precommit, binds the full radar inventory, then verifies again before scoring. Both use explicit SHA-256 receipts. These local checks protect against accidental mixing or reuse.
- If resuming, check `$J/unified/independent-inputs/inventory.json`, `$J/unified/independent-pairs`, and `$J/storm/reserve/{truth,locked,labels}` before any attempt. If the last three folders exist, never start a different forecast on the same observations. Keep all 30 launches and all attempts, including missing observations. The 2024 rehearsal ran only in a temporary directory with old 2024 labels.

## Target-only comparison and rehearsal at 14:08 UTC

The [retraining program](../scripts/fart_unified/polar_fit.py) reads the three existing full-observation configurations with seeds 60281, 60283 and 60289 from the original signed run. It inherits the input receipt, masks, optimizer, loss, batches, epoch limit, stopping rule and PyTorch version. It checks each training site and valid clock against the original four intensity counts and refuses increases in any exceedance count or changes in measured area. Only those counts can change. The earlier region model, initial generator, simulated history and amount rule stay fixed. This isolates the full branch. A second change to the regional loss or its calibration would confound this comparison.

Before examining new scores, use the following diagnostics.

- [Forecast probabilities](../scripts/fart_unified/polar_predict.py) come from the M5 on the same launch inputs. Reproduce every original full-branch probability and store both sets of 20 dBZ probabilities. Bind all six output channels of the new branch for the [map replay](../scripts/fart_unified/polar_maps.py). Forecast steps read no verifying station or radar values.
- [Pre-drawing check](../scripts/fart_unified/polar_probability.py) for F36–60 on 2024 and 2025 uses each measured 3 km return under a 12 km probability. Compare Brier error, mean probability, observed fraction and within-scene ordering. Rank all wet versus clear pairs from the same site, launch and hour, with half credit for ties. Report all measured cells, originally unsupported cells and permitted cells separately. Use 8,000 paired week draws. These checks diagnose the signal before drawing. Keep the original promotion criteria on the actual fields.
- [Quality sensitivity](../scripts/fart_unified/polar_rescore.py) uses exactly the original missing-data footprint in each of five diagnostic screens. Reproduce the signed 20 dBZ report, full 15 km station table, and prior direct-hit counts before interpreting changes. Include both stale and retained echoes at one and two hours, both neighborhood sizes, equal-area placement, hits and false alarms. Only original radar and .90 were specified as training target comparisons. The two .95 variants and the two-tilt check are sensitivity tests.
- In a rehearsal the M5 reproduced all six probabilities and the unadjusted map exactly on the first launch of each sample. Replaying the adjustment on **all 20,601 frames** (4,032 plus 8,064 plus 8,505) gave a maximum absolute difference of 0.00000191 dBZ with zero changes at 5, 20 or 35 dBZ. This measures numerical reproducibility. It provides no evidence of improved skill. The log is `$U/logs/replay-half-check.log`, with `U=$J/unified` on the M5.
- Vibe reproduced the first 138 late 2024 frames and 138 one- and two-hour comparisons using the binary 20 dBZ observation transformation. Sixteen focused tests passed including [nine new tests](../tests/test_plains_storm_supervision.py) on training clocks, label coverage, forecast checksums, proper scores, tied ranks and missing observations. Vibe's one low-priority CPU replay was paused at 14:02 UTC to give the live 13Z forecast more room to finish. No service settings changed.

### First completed label year and public status at 14:11 UTC

M1 finished all 1,504 unique 2020 site-hours. Vibe matched every file checksum. On M5 the training join matched all 4,185 original examples. The 2020 receipt `2b534bee1a00` is under `$U/polar-training/2020` on all three hosts. The new screen left all 10,756,583 measured cells in the unique observations and reduced ≥5 dBZ by 20.19%, ≥20 dBZ by 8.85% (499,477 to 455,279) and ≥35 dBZ by .93%. Launch-weighted training counts were 1,375,949 to 1,251,676 at 20 dBZ. No forecast was fitted on this partial year.

The existing Vibe research replay resumed at 14:10 UTC. The public API showed six complete r29a runs through 13Z, 85 frames each. Vibe logged the 13Z completion in 3,268.2 s and retired 07Z, leaving 166 GiB available. The 928 FART tests passed including the nine new target-change tests. The existing NumPy import warning appeared. The public forecast, services and retention settings are unchanged.

## Cross-check on more dates registered at 14:13 UTC

Check the 15 km station evidence on the existing daily 2025 timing sample. This addresses the small denominator of 42 newly matched station-hours on the two earlier calendars. Use the signed original development radar and F36–60 only, including all valid opportunities whether or not a forecast is wet. Keep the existing separate subset whose three-hour windows are more than 72 hours away from the 24-launch sample. Select the nearest antenna pixel among measured station centers by squared distance and site ID. When several forecasts verify at the same station clock on the same site, keep the shorter lead. Require full radar coverage over the 5×5 square and the same two complete station reports as before. Count each station clock once per sample. Publish the station totals and weekly uncertainty as a diagnostic. They cannot replace the radar decision rule or be used to adjust a forecast. No new satellite downloads or independent radar are needed for this check.

### Station evidence on the 2025 daily sequences at 14:15 UTC

The [daily station check](../scripts/fart_unified/polar_daily.py) reproduced all late registered radar counts, both across the full calendar and on the separated windows. On 357 issuance dates there were **16,783 complete station-hours** meeting the rules above. The separate sample of 8,162 is a subset. Do not add these figures to one another or to the 24-launch study.

| Sample | Wet reports near r29a hits | Wet reports near all candidate hits | Wet reports near new unsupported hits | ≥.01 inch near those new hits | Both skies clear near those new hits |
|---|---:|---:|---:|---:|---:|
| Daily, 369 stations | 100/115 | 115/154 | 6/28 | 4/28 | 13/28 |
| Separated, 366 stations | 48/54 | 54/69 | 4/12 | 2/12 | 3/12 |

Comparing a ≥20 dBZ forecast anywhere in the square to **station reports alone**, the critical success index for any precipitation rose from .08112 to .08466 on daily cases, Δ+.00354 [−.00164, +.00927]. For measurable rain it fell from .09461 to .09164, Δ−.00297 [−.01062, +.00579]. On the separate sample the changes were +.00574 [−.00137, +.01440] and −.00450 [−.01459, +.00522] respectively. All four intervals include zero. A station report samples the ground in only one part of the square and broadens the radar time to the two neighboring hourly reports. None of these outcomes proves whether an individual return is meteorological.

Reproduce on Vibe with `$P -m scripts.fart_unified.polar_daily "$J"`. The signed report is `$U/qc/station-daily-survival-constant.json`, SHA-256 `e42a2e78f1c8`. The two new tests cover tie resolution before reading candidate results and complete-case union counts. Keep the one target comparison and original radar criteria unchanged.

## Same number of storms on daily cases registered at 14:24 UTC

The 24-start test found many more matches with more predicted storms, and little evidence for better positions at the same number of forecasts. Repeat this diagnostic on the 2025 daily windows and their separated subset using the original [object definition](../scripts/fart_unified/storm_objects.py) and [forecast-only ordering](../scripts/fart_unified/storm_shortlist.py). Prioritize ≥9 connected 3 km pixels at 20 dBZ, 33 km centroid matching, F36–60. Compare the maps as issued, equal predicted area, equal object counts and both fixed together. Use area first and peak intensity as a sensitivity. Retain 99 km and ≥121 cells as secondary checks. Use the existing timing end clocks and 8,000 week resamples. No forecast change or new selection criterion.

### Daily object results at 14:26 UTC

The [M1 object comparison](../scripts/fart_unified/storm_daily_objects.py) used the [same original and candidate maps, radar and verification clocks](../scripts/fart_unified/storm_daily_frames.py) as the timing scores. All 4,840 late frames and the separate subset of 2,334 reproduced the original 20 dBZ counts. Each observed component can receive at most one match. Forecasts listed below are r29a then the regional candidate. Counts refer to connected echo areas in individual frames, not unique storms tracked through time.

| ≥9 cells, ≥20 dBZ | Forecast objects | Daily matches | Change and 95% interval | Separated matches | Change and 95% interval |
|---|---:|---:|---:|---:|---:|
| Issued, 33 km | 2,348 → 3,133 | 355 → 581 | +226 [+131, +336] | 134 → 277 | +143 [+69, +237] |
| Equal wet area, 33 km | 2,229 → 2,378 | 345 → 370 | +25 [+5, +47] | 130 → 146 | +16 [+6, +28] |
| Equal count, 33 km | 2,159 each | 337 → 348 | +11 [−4, +26] | 128 → 138 | +10 [+3, +19] |
| Equal area and count, 33 km | 2,133 each | 334 → 337 | +3 [−13, +20] | 128 → 129 | +1 [−8, +11] |
| Equal area and count, 99 km | 2,133 each | 867 → 888 | +21 [+10, +33] | 309 → 315 | +6 [+1, +12] |

The forecast object column covers the daily sample. There were 8,060 observed components in that sample and 3,705 in the separated subset. With both constraints, ranking by peak instead of area gave +9 [−7, +26] matches within 33 km. At ≥121 cells with both constraints the result was −2 [−7, +3]. At 33 km much of the raw improvement can be explained by making more forecasts. The 99 km signal is more promising but secondary to the registered 33 km test. This does not establish better individual storm positions. The signed report `$U/objects/daily-survival-constant/report.json` is `449ac7e17017` on M1 and Vibe.

## Complete native screen comparison at 14:30 UTC

The M5 rechecked every qualifying volume in the two earlier development calendars, including radar echoes both forecasts missed. Vibe scored 2024 and M1 scored 2025. Every original count and all reported 20 dBZ scores reproduced, including the ground corroboration totals. The 2024 sample has 2,032 measured frames out of 2,064 and 1,712 wet frames. The 2025 sample has 4,088 measured out of 4,176 and 3,512 wet frames.

The forecasts are frozen. Only the 20 dBZ event used in the diagnostic changes. Changes compare `survival-constant` with the same r29a reference. FSS33 and FSS99 use 33 km and 99 km squares. Equal is 33 km at equal predicted area. FAR is the change in false-alarm share in percentage points, false is the change per 1,000 radar-clear locations. The last column is the number of wet station reports near **any** retained 20 dBZ radar echo, out of all complete station-hours with an echo in the 15 km square. It does not depend on either forecast.

| Year | Gate test | ΔFSS33 and 95% interval | ΔFSS99 | Equal | FAR, pp | False | Wet / radar |
|---|---|---:|---:|---:|---:|---:|---:|
| 2024 | Original | +.01636 [+.0041, +.0363] | +.02603 | +.00229 | −1.761 | +.195 | 619/1,117 |
| 2024 | ≥.90 | +.01263 [+.0033, +.0276] | +.02069 | +.00211 | −1.174 | +.291 | 618/981 |
| 2024 | ≥.95 | +.01102 [+.0027, +.0243] | +.01833 | +.00199 | −.855 | +.343 | 613/881 |
| 2024 | Require ≥.95 | +.01105 [+.0027, +.0244] | +.01835 | +.00201 | −.857 | +.343 | 613/877 |
| 2024 | Two tilts | +.01430 [+.0043, +.0314] | +.02220 | +.00224 | −1.132 | +.312 | 524/693 |
| 2025 | Original | +.01529 [+.0069, +.0259] | +.02793 | +.00122 | −.017 | +2.044 | 1,474/2,494 |
| 2025 | ≥.90 | +.01027 [+.0041, +.0178] | +.01970 | +.00111 | +.732 | +2.189 | 1,467/2,264 |
| 2025 | ≥.95 | +.00791 [+.0023, +.0146] | +.01565 | +.00106 | +1.104 | +2.260 | 1,457/2,045 |
| 2025 | Require ≥.95 | +.00794 [+.0024, +.0146] | +.01565 | +.00106 | +1.095 | +2.259 | 1,457/2,040 |
| 2025 | Two tilts | +.00910 [+.0028, +.0163] | +.01691 | +.00131 | +.676 | +2.230 | 1,245/1,603 |

On the two samples together, the .90 gate screen removed 366 of the original 3,611 radar-positive station-hours. Only 8 of the 366 had any nearby report of precipitation. Four had measurable accumulation and 231 had two clear reports. Of 2,093 station-hours with both a wet report and a radar echo, 2,085 remained. This supports the choice to check the training targets. Correlation is imperfect, particularly near mixed precipitation, and ground reports do not fully describe echoes aloft.

The regional gain at .90 is still positive in both years. In 2025 it barely exceeds .010, while the false-alarm fraction now increases. The .95 tests and the two-tilt condition put the 2025 gain below .010. Nothing here changes the signed original results. The new training run was already restricted to the .90 condition. The original limit of three additional false cells and the requirement for a non-increasing false-alarm fraction remain.

- Quality masks on Vibe and M5 are `$U/qc/fields-{extra,fit}/receipt.json`, digests `f372b4eb0fe9` and `74788bd1f23b`. The 2025 masks were copied to M1 as well. The compact fields totaled 10.9 MB of file content, with no unfiltered volumes retained by this comparison.
- Rescored reports are `$U/qc/rescore-{extra,fit}-survival-constant/report.json`, digests `b6a931895c05` and `450bd81ce5f1`. The two rescored reports also contain timing diagnostics for all screens. No increase in two-hour lingering exceeded one point. All original 5 and 35 dBZ results remain separate from the binary 20 dBZ check.
- Vibe received and verified 2020 targets, and M5 validated the joins. On M1 the 2021 and 2022 targets are underway. The M5 is processing 2023 and 2024. The complete GPU fit waits for the five-year inventory.

### Second complete CPU replay at 14:38 UTC

Vibe issued the [paired 2025 forecasts](../scripts/fart_unified/portable_pairs.py) for all 24 starts. It scored 7,888 of 8,064 scheduled frames. Among 132,120,576 forecast cells, all 83,520 at or above 35 dBZ in the new CPU reference have the same positions and values in the new CPU candidate. The CPU reference differs from the old archive on 46 / 22 / 1 decisions at 5 / 20 / 35 dBZ. The 35 dBZ crossing is 34.99991 → 35.000404. Of 47 absolute changes larger than 1 dBZ in the reference, 46 involve the clear sentinel and a 5.00–6.20 dBZ return. The remaining one was 25.54 → 20.56. Candidate differences are 66 / 43 / 1. Three dry support flags changed. These cross-platform comparisons are separate from the paired scores.

| 2025 CPU pair at 20 dBZ, F36–60 | r29a | Half adjustment | Change [95% weekly interval] |
|---|---:|---:|---:|
| 33 km FSS | .137632 | .152925 | +.015293 [+.006894, +.025937] |
| Equal-area FSS | .249472 | .250700 | +.001228 [−.000170, +.002458] |
| False-alarm share | .804575 | .804403 | −.000172 [−.013367, +.012071] |
| False per 1,000 clear | 13.714 | 15.758 | +2.044 [+.917, +3.316] |

[Receipt validator](../scripts/fart_unified/blind_score.py) reproduced both CPU decisions and all 16 original checks passed in each. Map and score SHA-256 under `$U/portable-pairs-v3/fit` are `8bc244ec00813d23f5820ec6987d9bead12d0f084cec2e5f74dade075fda4758` and `1b8e54de1e91d13ea29d04a1e2b190b6bdf894768a92a0f02a9685c2da9345e0`. The reserve remained unopened. The original radar precision caveat stands. Vibe also verified the 2021 corrected training files from M1 and copied them to M5. No operational change.

### Replicate the radar check on more dates at 14:44 UTC

**Question** · Is the apparent precision loss with the .90 correlation screen confined to the 24 starts, or does it persist across the 2025 daily sample? Replay on both the full and separated daily calendars. Measure original and .90 scores at 20 dBZ for F36–60, including the same one- and two-hour transitions. The other correlation masks are secondary diagnostics. Keep all original release checks intact. No forecast choice can change the dates or measured support.

[Development inventory](../scripts/fart_unified/daily_targets.py) · There are 4,840 measured late frames and 4,080 distinct radar site-hours. Of these, 3,420 site-hours have a 20 dBZ or stronger echo. A transition ending at F36 can start at F34. The first spatial inventory `de79f64825cf` omitted those earlier endpoints. Before collecting any volumes I added all 85 distinct qualifying earlier site-hours for complete windows ending at F36–60. Verify each against the original archive. A reused site and time must have the identical field. Only flag masks leave the measurement step.

**Separate HRRR comparison** · After a FART-only decision is recorded, [export](../scripts/fart_scorecard/daily_export.py) the previously scored 2025 daily pairs into `data/performance/fart-scorecard-20261228/late`. Compare the same issue and lead on identical radar support with the [one-way verifier](../scripts/fart_scorecard/daily.py). The daily schedule gives 449 exposures at F13–18, 1,104 at F19–35 and 902 at F36–48. The 2,455 exposures cover 2,228 distinct site-hours. Keep repeats together by verification week and report 8,000 paired resamples. No F49–60 HRRR map is available on this schedule. No data from this comparison go to FART. At this point only simulated fields in unit tests have exercised the new comparison reader.

The complete window inventory is `$U/qc/daily-windows/receipt.json`, SHA-256 `433334655c9816ad1c4f00a3e91daae3bb851c302ca01f78418472c0c1b27782`. Vibe checked all original maps and scores, then M1 verified the 3,505-entry inventory and method. [Evaluator](../scripts/fart_unified/daily_rescore.py) requires exact reproduction of the official daily results at 20 dBZ. [Nine additional tests](../tests/test_plains_storm_daily_radar.py) including [benchmark isolation](../tests/test_plains_storm_daily_scorecard.py) bring the checked total to 942, all passed with the existing NumPy binary-size import warning.

### Before examining the new weights or the daily masks at 14:53 UTC

The original pooled 16 checks and the owner's limits stand. Compare the .90 target fit on the two launch samples first. If the new fit breaks a required check, stop it there. Otherwise require the daily and separated daily checks and a paired CPU replay on both launch samples. To replace the original finalist it should fix the false-share reversal on the .90 screen on the 24 starts, preserve better late 33 km and equal-area placement under that screen, stay within the false coverage allowance and retain evidence of improved placement without worse precision on the wider daily sample. Removing discredited hits alone does not count as an improvement. No threshold tuning. Use the .95 and vertical consistency checks to describe uncertainty.

The original half adjustment passed the registered tests and its second CPU replay. If it remains the only eligible method, compare once to r29a on the untouched calendar, provided the larger .90 comparison still shows real placement skill. Treat the 24-start concern explicitly. If the apparent gain disappears at equal coverage or precision degrades on both larger daily checks as well, preserve the fresh calendar and investigate the signal first. Publish no candidate on the strength of the development score alone. If issued, score the exact same frozen forecasts a second way against .90 as a check after the official independent result. Never fit or rerank based on either independent score. A failed or unreliable result stays private.

**Delivery check in progress** · The [sparse replay](../scripts/fart_unified/sparse_replay.py) repeats the private 10Z experiment. Skip only generator work that cannot contribute to either positive blend. Keep every conditioning field, source noise and tile overlap unchanged in contributing areas. Include an eleven-pixel margin around each possible contribution for the original eight-connected, 12-pixel cleanup. Require equality before rounding at the blended generator output and exact matches to the original final viewer hashes. Switch the order of the two timing measurements every hour. No forecast method or delivery changes from this test.

### Weight each observed station-hour once at 14:58 UTC

Repeated FART starts can target the same volume. Check sensitivity to how much the repetition matters by weighting each forecast by the reciprocal of the number of exposures of its site and valid hour, then resampling whole valid weeks. Recompute the weights after excluding nearby windows. This is a separate check on spatial metrics. The official score and timing groups stay unchanged. Using the previously signed *original* daily counts gave the following changes versus r29a.

| Late calendar | Exposures / site-hours | 33 km FSS change [95% interval] | Equal area | False share, pp | False per 1,000 |
|---|---:|---:|---:|---:|---:|
| All 51 weeks | 4,840 / 4,080 | +.02542 [+.01439, +.03838] | +.00589 | −1.340 | +1.233 |
| Separated, 43 weeks | 2,334 / 1,986 | +.03412 [+.01444, +.06013] | +.00586 | −2.664 | +1.493 |

[Balanced counts](../scripts/fart_unified/daily_rescore.py) preserve the regional result when each measurement gets one vote. Their exact 3 km detection on the full sample is still only 4.24% for r29a and 5.36% for the candidate. This is a demanding exact-pixel, exact-hour measure with sparse forecasts. It is distinct from neighborhood or storm matching. Check the same analysis with the native screens.

### First coverage optimization at 15:02 UTC

[Timing and verification](../scripts/fart_unified/sparse_replay.py) on Vibe used the same r29a issue, inputs and forecast noise at every hour from F16 to F60. It reduced the extra generator from 4,287 to 2,059 active tiles. Cumulative elapsed time inside that drawing step was 168.24 → 113.07 seconds. CPU time was 165.66 → 112.53 seconds. This excludes the 126.59 seconds of preparation and later processing, the original r29a computation and archive overhead. The combined two-path benchmark peaked at 5,385 MiB RSS.

**Rejected for exact delivery.** All 45 maps matched the original at viewer precision, but 11 had one or more changes in the unrounded intermediate field. There were 1,952 such differences, at most .00000763 dBZ each. No exposure to outcome data. Audit at `$U/continental/2026122810/sparse/audit.json` with SHA-256 `005d2a0330ae00e6b683b1aa341538820a78d77101df5231dac77e59427f06f8`. [Next check](../scripts/fart_unified/sparse_batches.py) keeps the original per-tile batch dimensions and includes some extra evaluations to fill complete batches. Use the same strict equality test.

The 2022 targets also reached Vibe, passed the content checks and went to M5. Four years complete. The M1 began streaming the 3,505 qualifying native daily volumes at 15:00 UTC. The M5 was over three quarters through 2024.

### All five target years verified at 15:06 UTC

Vibe verified the signed methods, file inventories and every digest from M1 (2020–22) and M5 (2023–24). Each changed volume reproduces the old values at all measured grid points before applying the stricter correlation rule. The training reader checks the station and valid hour for every occurrence before replacing the target. Measured area remains fixed. The table counts each distinct site and valid hour once, even if several forecast leads used it. Percentages are reductions in the number above each reflectivity threshold.

| Year | Forecast examples | Site-hours | Original 20 dBZ cells | .90 cells | Δ≥5 | Δ≥20 | Δ≥35 | Receipt prefix |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2020 | 4,185 | 1,504 | 499,477 | 455,279 | −20.19% | −8.85% | −.93% | `2b534bee1a00` |
| 2021 | 5,668 | 2,058 | 727,675 | 683,763 | −16.26% | −6.03% | −.66% | `99bb1353fa28` |
| 2022 | 5,681 | 2,065 | 657,931 | 615,374 | −18.18% | −6.47% | −.63% | `33d8fc85cc4e` |
| 2023 | 5,679 | 2,070 | 728,211 | 680,947 | −16.40% | −6.49% | −.70% | `0f7d6124d56b` |
| 2024 | 5,764 | 2,098 | 724,600 | 672,216 | −17.27% | −7.23% | −.50% | `a12855d35252` |
| All | 26,977 | 9,795 | 3,337,894 | 3,107,579 | −17.52% | −6.90% | −.66% | |

Forecast accuracy still requires a separate comparison against radar. The forecast comparison still protects every ≥35 dBZ location and value of the paired reference. The 70,059,952 measured cells include 638,415 original and 634,189 corrected strong returns. M5 launched [polar_fit](../scripts/fart_unified/polar_fit.py) at 15:06 UTC, MPS enabled, automatic fallback disabled, 21,213 examples for fitting and 5,764 for stopping. See `$U/polar-training/{year}` on Vibe and M5. Only 9,517 distinct hours require raw radar. A clear frame cannot gain a return from stricter screening.

### Secondary measurement and operating checkpoint at 15:08 UTC

The [post-score diagnostic](../scripts/fart_unified/blind_quality.py) checks for a completed official report, the original lock, complete sensor and verification receipts and reproducible aggregate results first. It can then check the same late frames at .90 by reading the exact native volume matching each previously recorded hash. It reports the original and the restricted calendars, preserves unmeasured cells and makes no forecast decisions. Tested on the two already verified 2025 examples APX-482240 and FDX-482241. Native decoding in one pass gave exactly the recorded 43 → 43 and 113 → 111 positive cells respectively. Tests also verify rejection of incomplete results, changed identifiers and invalid coverage. No independent weather was accessed.

Vibe published the unchanged public 14Z through F84 in 3,074.7 seconds and retired 08Z. The public runs API showed six complete runs of 85 hours. Filesystem use returned from 87% during processing to 83% after routine cleanup. 954 forecast and research tests passed with the existing NumPy import warning. No live deployment.

### Exact batching and the service budget at 15:12 UTC

[Keeping the original batch size](../scripts/fart_unified/sparse_batches.py) worked in the 10Z replay. All 45 unrounded blend fields matched element by element. All 45 final viewer hashes also matched. The second paired test on Vibe ran 2,241 of 4,287 tile evaluations including padding. In the extra generator, elapsed time fell from 145.22 to 109.11 seconds and CPU time from 144.82 to 108.76 seconds. Audit SHA-256 `1aec6561659cc3ec8de6e9d9c68225a1d2eaadfc2b3210939a2674cecddab4e1` in `$U/continental/2026122810/sparse-batches/audit.json`. Scope is one issue. The first attempt, which allowed a different batch size, stays rejected.

**Scheduling constraint.** [The publisher](../pipeline/plains/service.py) reserves one heartbeat and two minutes before the next regular start. Its resulting deadline is about 73 minutes 40 seconds from nominal issue. In the last 24 successful F84 publications through 14Z, time between publication and that deadline was 114 to 525 seconds, median 308 seconds. This sample excludes failures. Add the earlier 126.59 seconds for preparation and finishing to this replay's 109.11 seconds for drawing for a rough 236-second incremental cost. Seven of those 24 issues would have lacked that much time if everything ran sequentially without further savings. A successful skill result would still need operational work and testing during overlapping workloads.

### Stricter training targets and paired probabilities at 15:12 UTC

The three [M5 fits](../scripts/fart_unified/polar_fit.py) finished at 15:08 UTC with weights from epochs 4, 4 and 2. The receipt at `$U/models/label90/receipt.json` has SHA-256 `dcf346ce30e61eb78036582b78527020a4e29365043382f165d19328cd92eacd`. [Paired prediction](../scripts/fart_unified/polar_predict.py) reproduced the original inputs to drawing on all 36 launches. [Probability checks](../scripts/fart_unified/polar_probability.py) below compare *retrained minus original networks* for F36–60, before rendering. Lower Brier score is better. A larger area under the ROC curve (AUC) means better ordering of echo and clear locations within each forecast scene. Each 12 km probability is evaluated at the measured native cells.

| Development start years | Target | Mean probability change, pp | Brier change [95% paired interval] | Within-scene AUC change |
|---|---|---:|---:|---:|
| 2024 | Original | −.245 | +.000239 [−.000086, +.000582] | −.00418 |
| 2024 | .90 | −.245 | −.000049 [−.000320, +.000272] | −.00177 |
| 2025 | Original | −.109 | +.000041 [−.000256, +.000397] | −.00413 |
| 2025 | .90 | −.109 | −.000285 [−.000562, +.000023] | −.00203 |

At previously unsupported locations in 2025, the .90 Brier change was −.000424 [−.000604, −.000247]. Mean probability fell from 3.60% to 3.36% there. The observed rate was 3.87%. Within-scene AUC moved from .5961 to .5956 with an interval on the difference of [−.00645, +.00569]. The improvement in squared error does not establish better placement. At supported locations mean probability rose .817 percentage points. See `$U/models/label90/pre-{extra,fit}/probability.json` with SHA-256 prefixes `5a8e00967449` and `6866a009b7e9`.

### Stop the .90 retraining after paired maps at 15:15 UTC

The cleaner-target version, `label90`, failed primary placement on both calendars and separation of sustained and clearing rain on the second. Apply the decision agreed before the fits. Do not run it on the daily comparison or on independent observations. The generator controls agreed with the archive to a maximum discrepancy of .00000191 dBZ. Changes are against the paired r29a, F36–60 at 20 dBZ.

| Development sample | FSS33, reference → retrained | Change [95% interval] | Equal area | Extra false per 1,000 | Δ false share, pp | New hits / false on unsupported ground |
|---|---|---:|---:|---:|---:|---:|
| 2024 | .13227 → .14064 | +.00837 [+.00214, +.01736] | +.00274 | −.503 | −1.313 | 1,054 / 1,368 |
| 2025 | .13764 → .14724 | +.00960 [+.00209, +.02074] | +.00055 | +1.170 | −.013 | 3,768 / 17,124 |

For a [direct paired test](../scripts/fart_unified/component_effect.py), holding all else fixed, replacing the original targets with .90 changed FSS by −.00799 [−.02104, +.00059] in 2024 and −.00568 [−.01523, +.00285] in 2025. The equal-area changes were +.00024 and −.00069. Neither difference is decisive with these sample sizes. Evidence in `$U/models/regional/{extra,fit}/label90/report.json` (`ff1ca55fed61`, `6a4edd86c71b`) and `$U/component-effects/{extra,fit}/clean-and-raw.json` (`102518dcdc5b`, `90d1cf0db6cd`). Reducing false coverage alone was insufficient.

### Separate location and timing from amount at 15:15 UTC

Diagnostic only for the signed `survival-constant` and r29a maps. Keep the original trial decision and score. On the 2024 and 2025 development starts and the 2025 daily windows, decompose 20 dBZ FSS into the amount explained by scene means and the excess due to agreement about locations within that scene. The first term is the expected score after randomly pairing the observed and forecast wet fractions among the eligible box centers of that exact scene. Compute it algebraically without changing missing coverage, the amount drawn or the distribution of neighborhood fractions. Break it down at both 33 and 99 km and at 33 km after the usual equal-area cut. Reproduce the original scores before interpreting the components.

For the time check, reverse only the two endpoint forecasts on the intersection of measured support and compare correct order to reversed order for one and two hours. Again separate change in the mean from redistribution within the scene. Positive values mean that the actual order was more informative. This is a diagnostic of timing resolution and may include growth, decay and movement, with no implication of exact storm tracks. Use 8,000 paired resamples by week. Report original and .90 radar. No changes to forecast state or criteria and no use of protected outcomes.

### Stricter training under other radar checks at 15:19 UTC

The [alternate radar evaluator](../scripts/fart_unified/polar_rescore.py) reproduced all original scores. With .90 at verification, retraining also on .90 reduced the false-share problem on the 24 launches from +.732 to +.033 percentage points. That is still above zero. Of the newly hit, previously unsupported 15 km radar squares with a nearby ASOS, 5 of 9 on that calendar and 0 of 1 in 2024 reported precipitation. The small numbers preclude estimating reliability. The rejection stands. Scores below are against r29a, 20 dBZ at F36–60.

| Year | Radar check | Δ FSS33 [95% interval] | Δ FSS99 | Δ equal area | False share, pp | Extra false per 1,000 | Paired wet weather / radar station-hours |
|---|---|---:|---:|---:|---:|---:|---:|
| 2024 | Original | +.00837 [+.0021, +.0174] | +.01314 | +.00274 | −1.313 | −.503 | 619/1,117 |
| 2024 | ≥.90 | +.00849 [+.0020, +.0186] | +.01347 | +.00260 | −1.280 | −.497 | 618/981 |
| 2024 | ≥.95 | +.00850 [+.0020, +.0189] | +.01351 | +.00251 | −1.260 | −.493 | 613/881 |
| 2024 | Require ≥.95 | +.00853 [+.0020, +.0189] | +.01353 | +.00252 | −1.260 | −.493 | 613/877 |
| 2024 | Two tilts | +.00936 [+.0027, +.0194] | +.01424 | +.00269 | −1.116 | −.477 | 524/693 |
| 2025 | Original | +.00960 [+.0021, +.0207] | +.01401 | +.00055 | −.013 | +1.170 | 1,474/2,494 |
| 2025 | ≥.90 | +.00937 [+.0018, +.0208] | +.01358 | +.00048 | +.033 | +1.177 | 1,467/2,264 |
| 2025 | ≥.95 | +.00932 [+.0017, +.0209] | +.01341 | +.00045 | +.048 | +1.179 | 1,457/2,045 |
| 2025 | Require ≥.95 | +.00935 [+.0017, +.0209] | +.01341 | +.00044 | +.042 | +1.179 | 1,457/2,040 |
| 2025 | Two tilts | +.00940 [+.0013, +.0219] | +.01279 | +.00068 | −.032 | +1.196 | 1,245/1,603 |

Receipts in `$U/qc/rescore-{extra,fit}-label90/report.json`, prefixes `28a382852abb` and `d9db6a43403b`.

### National overlap test registered at 15:20 UTC

In a private 10Z replay, time the public generator operator on the same reconstructed F16–60 inputs alone and while a second CPU evaluates the candidate. The new branch may compute the conservative tile set before r29a finishes because the only use of the original map for skipping work is to exclude protected ≥35 dBZ pixels. Postpone that exclusion and calculate any extra tiles. Both branches use identical conditioning weather, noise and their original batch sizes. Keep the two models in separate memory and join before performing the allocation. Alternate the measurement order between hours, counting both threads' CPU. Recheck the historical final hashes and compare standalone and concurrent generator inputs and outputs. Maintain one-hour history and two-hour history from the same source. Full, unrounded weather is unavailable for this historical run. These are operator timings on two CPUs outside the production service. This exercise does not change the forecasts or establish that live delivery will fit.

### Area, location and time on 36 launches at 15:26 UTC

[Decomposition](../scripts/fart_unified/time_order.py) · The original regional forecast and r29a reproduced the registered raw and equal-area scores, intervals and sample sizes for both radar treatments. Within each measured frame, take the total of twice the products of the forecast and observed neighborhood fractions. Rearranging one set at random inside the same frame would give an expected numerator of twice the number of boxes times the two frame means. Divide this and the remaining numerator by the *same pooled sum of squares* as FSS. Report the changes in these two components. The local part is the normalized covariance, which still depends on spatial contrast. Equalizing counts at 20 dBZ does not equalize box means or denominators near boundaries and under different degrees of clustering.

| Sample | Radar | Δ FSS33 | Mean component | Local component [95%] | Local at equal area [95%] | Local at 99 km |
|---|---|---:|---:|---:|---:|---:|
| 2024 | Original | +.01636 | +.00770 | +.00866 [+.00248, +.02088] | +.00098 [+.00004, +.00236] | +.00583 |
| 2024 | .90 | +.01263 | +.00686 | +.00577 [+.00215, +.01285] | +.00081 [−.00008, +.00203] | +.00389 |
| 2025 | Original | +.01529 | +.01026 | +.00503 [+.00095, +.01017] | −.00092 [−.00233, +.00063] | +.00331 |
| 2025 | .90 | +.01027 | +.00818 | +.00209 [−.00035, +.00495] | −.00100 [−.00243, +.00053] | +.00125 |

In 2025, .01026 of the original .01529 gain was explained by the scene means. At .90 the local contribution was +.00209 with a 95% interval crossing zero. Equalizing 20 dBZ area also removes a clear local advantage that year. Avoid describing the result as more precise individual storm placement.

**Temporal discrimination.** Each method predicts both endpoints from the same initialization. The table gives its 33 km FSS in the correct order minus its FSS after exchanging those two forecasts. Both orders use the same centers with at least 90% of each square measured at both times. Positive values favor the correct order. The difference is the candidate's order advantage minus the reference's. A positive difference by itself does not imply a positive score against reversal.

| Sample | Radar | Span | Pairs | r29a | Candidate [95%] | Difference [95%] |
|---|---|---|---:|---:|---:|---:|
| 2024 | Original | 1h | 1,350 | −.00336 | −.00235 [−.00694, +.00283] | +.00101 [+.00006, +.00244] |
| 2024 | Original | 2h | 676 | −.00894 | −.00442 [−.01715, +.00989] | +.00453 [+.00043, +.01111] |
| 2024 | .90 | 1h | 1,350 | −.00342 | −.00257 [−.00723, +.00278] | +.00085 [−.00004, +.00228] |
| 2024 | .90 | 2h | 676 | −.00926 | −.00572 [−.01815, +.00869] | +.00354 [−.00013, +.00994] |
| 2025 | Original | 1h | 2,717 | +.00393 | +.00394 [+.00099, +.00693] | +.00002 [−.00095, +.00119] |
| 2025 | Original | 2h | 1,352 | +.00828 | +.00912 [+.00159, +.01675] | +.00083 [−.00159, +.00393] |
| 2025 | .90 | 1h | 2,717 | +.00400 | +.00369 [+.00069, +.00680] | −.00031 [−.00114, +.00055] |
| 2025 | .90 | 2h | 1,352 | +.00850 | +.00821 [+.00046, +.01611] | −.00028 [−.00220, +.00208] |

The 2024 windows favor a smaller deficit with the candidate. Both models still have intervals crossing zero against reversed timing in those windows. In 2025 the correct order helps, with no clear difference between models. This test excludes no perfectly static forecasts and never feeds radar measurements to a prediction. Receipts in `$U/qc/time-order-{extra,fit}/report.json` (`9c26f4b5069a`, `c04971c7e006`). [Tests](../tests/test_plains_storm_time_order.py) include a literal frame swap, missing coverage, ordering when only the mean changes, no entries in the common budget and an exhaustive permutation check.

The [decision recorder](../scripts/fart_unified/trial_decision.py) accepts only a private trial or rejection, authenticates the earlier launches and the broader daily results, checks that the alternative failed, replays both paired CPU scores and rejects a late choice. It cannot launch a test or release. Daily observations are still being verified on M1.

### Revisit small and large echo patterns at 15:27 UTC

The [initial 9–99 km concern](fart-spatial-share-20261228.md) concerned an older version of the forecast. Reuse the same [clustering diagnostic](../scripts/fart_unified/structure.py) on the one remaining candidate relative to r29a and measured radar. At 20 dBZ, given a wet center, how often are *other* points in a 9, 15, 33, 63 or 99 km square also wet? Adjust for expected agreement at the scene's wet fraction. To compare organization across similar amounts of precipitation, share the same wet-area-bin weights across observations, r29a and the candidate. Compare changes in the absolute gap to radar by paired week resampling. Check both the original and .90 screens. A common bin distribution permits comparison across methods within each screen. The weights can differ between screens. This measures shape statistics, and does not determine where or when a storm occurs. Keep the selection and forecast rules fixed.

### Clustering on the signed development starts at 15:29 UTC

[Repeat analysis](../scripts/fart_unified/structure_audit.py) on the remaining candidate. The signed number of measured cells and echoes was recovered for each screen. Entries below are **percentage points of excess clustering relative to radar**, r29a → regional candidate. Positive numbers indicate too much clustering at that scale. Each square excludes the center and requires at least 90% measured coverage. The values account for chance agreement with the same wet fraction. Use raw forecasts without changing their area.

| Sample | Radar | 9 km | 15 km | 33 km | 63 km | 99 km |
|---|---|---:|---:|---:|---:|---:|
| 2024 | Original | +4.69 → +4.50 | +3.20 → +2.85 | +0.53 → −0.15 | −1.27 → −1.96 | −2.37 → −2.74 |
| 2024 | .90 | +3.31 → +3.11 | +2.04 → +1.69 | −0.24 → −0.92 | −1.71 → −2.40 | −2.22 → −2.60 |
| 2025 | Original | +3.55 → +3.97 | +2.23 → +2.48 | −0.08 → −0.40 | −1.78 → −2.44 | −2.55 → −2.73 |
| 2025 | .90 | +2.59 → +3.01 | +1.44 → +1.69 | −0.59 → −0.91 | −2.06 → −2.73 | −2.49 → −2.66 |

The original pattern persists. On 2025 starts under original radar, the change in absolute error was +.42 percentage points at 9 km [−.21, +1.15], +.25 at 15 km [−.37, +1.03] and +.18 at 99 km [−.62, +.76]. In 2024, the 9 and 15 km point estimates improved a little. None of the 20 paired weekly intervals on changes in absolute error excluded zero. The wider, stricter radar filter shrinks the apparent 9 km excess. It does not resolve the 99 km problem. Files `$U/qc/structure-{extra,fit}/report.json` with prefixes `0d460e911094` and `3a222de80bdc`. [Synthetic checks](../tests/test_plains_storm_organization.py) cover an equal number of clumped and dispersed pixels, unmeasured ground and disjoint coverage bins.

### Overlapped rendering cost at 15:32 UTC

[Runner](../scripts/fart_unified/overlap_replay.py) and [tests](../tests/test_plains_storm_overlap.py). The first timing attempt stopped at F16 before an audit was written. The reader looked for a count of unpadded tiles absent in the earlier audit. The rerun compares actual padded tile counts and verifies that increasing the eligible set cannot reduce the number in a batch. Results file `$U/continental/2026122810/overlap-v2/audit.json`, SHA-256 `6f0d2c80890c06171c180821920e7c997290787ceaca337e9f2b084b215e1326`.

| 45 hours, F16–60 | Wall seconds | CPU seconds | Tiles |
|---|---:|---:|---:|
| r29a tile operator on reconstructed inputs | 79.63 | 79.16 | 2,968 |
| Same operator plus overlapping branch and final placement | 242.02 | 321.47 | 2,968 + 2,241 |
| Added | 162.39 | 242.31 | 2,241 |

The original generator with concurrent calculations reproduced its standalone results both before and after rounding, every hour. Applying the same candidate fields to the archived original maps matched all 45 earlier viewer results after serialization, including the 35 dBZ protection. The reconstructed control itself differs from the actual historical publication on 49,356 20 dBZ decisions across 45 hours due to incomplete input reconstruction. The first two history frames have to come from the archive. Hold conclusions about operational reproducibility until checking actual full-precision inputs.

Median cost added per hour was 3.49 s, range 2.78 to 4.74 s. Even-hour and odd-hour means were 3.49 and 3.74 s, with opposite test order. Waiting for the second branch cost 125.00 s and the final placement and serialization took 27.61 s. Peak RSS **6,260 MiB** includes replay data, two sets of weights and both calculations. This is outside the live service. Neither acquisition nor input reconstruction is in the table. The observation, CPU load and memory estimates are insufficient to approve a deployment. Of the same 24 successful national issues through 14Z, four lacked even the measured 162.39 s of headroom. With both branches still on the critical path, overlap alone is insufficient.

### M5 temporary training cache at 15:34 UTC

Vibe and M5 each rehashed all 19,497 earlier **development-training** radar files, 2020–24 only. The two manifests differed at exactly one site-hour, `FFC-465532`. That file's metadata, measured cells, coordinates and first target column were identical. Two finite values in the second column differed by at most .0078125, with no change in ≥5, ≥20 or ≥35 dBZ decisions. Both versions remain available. Vibe also holds the exact M5 copy and receipt in `$U/qc/archives-m5/{FFC-465532.npz,transition-training-receipt.json}`, hashes `6e9340cd5c15` and `89b58a42edd0`. Keep the two receipts distinct.

The M5 had about 70 MiB above its 24 GiB scratch limit. Released only the 19,496 byte-identical temporary observation copies on the M5 (1,565,885,273 bytes of files) after verifying both complete manifests and every file, then rechecking each local identity. Vibe retains all observations. No active training depended on the copies, and no code, user files, weights or system snapshots were removed. The filesystem still showed about 24.05 GiB free afterward. Local snapshots exist. Never assume the host immediately releases those blocks. See M5 `$U/transition-training/audit/cache-20261228.json` (`c8700c07bdb3`).

To rerun that historical transition fit on M5, copy **only missing** files in `$U/transition-training/radar/observed/` from Vibe to M5 first. Use `rsync --ignore-existing` on that subdirectory. Preserve `FFC/465532.npz` on M5 or restore it from Vibe's `$U/qc/archives-m5/FFC-465532.npz`. Check all files against M5's original `radar/receipt.json`. Do not overwrite that receipt with Vibe's. The GPU models and ordinary ongoing learning have no dependency on this one-off experiment cache.

### Checkpoint at 15:36 UTC

Vibe passed **978 tests** covering the FART analysis, moisture, lifetime, echo and storm modules. The pre-existing NumPy binary-size warning occurred on import. The [timing and location control](../scripts/fart_unified/time_order.py), [shape diagnostic](../scripts/fart_unified/structure_audit.py), [delivery study](../scripts/fart_unified/overlap_replay.py) and [selection checks](../scripts/fart_unified/trial_decision.py) are offline only. The unchanged 15Z issue had reached F18. The next step remains the predeclared daily radar sensitivity on the original candidate.

### Single-core forecasts on two dates at a time at 15:42 UTC

[Worker rehearsal](../scripts/fart_unified/check_workers.py) on Vibe, before registration. One process per development calendar issued the earliest launch in that calendar. Each process ran with one CPU thread at low priority, with no shared neural state. On starts 473402 and 482202, the issue time, site and lead arrays, both maps, footprint and dry masks matched the existing CPU replays exactly for all **672 frames**. Elapsed times were 261.86 and 264.28 seconds, 264.46 seconds for both together. Peak resident sizes were 1,637 and 1,607 MiB respectively, including shared pages. `$U/qc/worker-check.json`, SHA-256 `9d578bd483c80c334826edf554fc554d0e05c4ca725c50cce7b51666f0ede061`.

If the daily evidence earns one independent comparison, the [issue program](../scripts/fart_unified/blind_run.py) will require the signed decision. Register the parallel proof before using `--workers 2`. The assignment alternates complete as-yet-unissued dates in the existing deterministic order. A single exclusive lock remains in effect for the whole forecast set. No clocks, sites, weather inputs, models, score thresholds or comparison rules changed. A single worker can resume without changing a completed forecast. See [tests](../tests/test_plains_storm_workers.py). Historical comparisons of other forecast systems remain isolated.

**Fixed a validation error before scoring.** Each development calendar has 16 checks. An independent result has **17**, including a positive lower 95% limit on the primary gain. The [secondary reader](../scripts/fart_unified/blind_quality.py) had expected 16 and would have rejected a completed report. It now requires exactly all 17 named checks with boolean outcomes and a consistent failure list, and recomputes the signed score before rechecking any radar. Both failed and successful reports are valid inputs. Neither the official evaluation nor its conditions changed. Tested against the key set produced from both *development* calendars in memory and on synthetic successes, failures and malformed reports. All 985 related tests passed, with the pre-existing NumPy import warning. No independent verifying radar was loaded.

### Independent comparison earned at 15:49 UTC

The M1 finished the 3,505 selected radar site-hours. The input inventory and each returned mask were validated on Vibe. The [daily comparison](../scripts/fart_unified/daily_rescore.py) rechecked all 357 starts, reproducing the earlier scores on the original measurements. The additional screens only change the verifying radar. [Decision rules recorded before results](#before-examining-the-new-weights-or-the-daily-masks-at-1453-utc) apply unchanged.

| Sample | Filter | Δ FSS33 [95%] | Δ FSS99 | Equal area [95%] | Extra false per 1,000 | Δ FAR in pp [95%] | Δ FSS33 once per site-hour |
|---|---|---:|---:|---:|---:|---:|---:|
| Daily | original | +0.02625 [+0.01453, +0.04075] | +0.04367 | +0.00536 [+0.00311, +0.00830] | +1.266 | −1.353 [−2.851, −0.038] | +0.02542 |
| Daily | rho90 | +0.01696 [+0.00905, +0.02652] | +0.02987 | +0.00511 [+0.00291, +0.00803] | +1.434 | +0.126 [−0.967, +1.417] | +0.01695 |
| Daily | rho95 | +0.01298 [+0.00626, +0.02111] | +0.02330 | +0.00498 [+0.00279, +0.00789] | +1.511 | +0.809 [−0.426, +2.341] | +0.01308 |
| Daily | two_levels | +0.01860 [+0.00973, +0.02979] | +0.03185 | +0.00500 [+0.00277, +0.00784] | +1.445 | −0.165 [−1.261, +1.025] | +0.01804 |
| Separated | original | +0.03264 [+0.01380, +0.05787] | +0.05421 | +0.00542 [+0.00237, +0.00978] | +1.452 | −2.567 [−5.405, −0.287] | +0.03412 |
| Separated | rho90 | +0.02381 [+0.00973, +0.04351] | +0.04072 | +0.00532 [+0.00224, +0.00970] | +1.613 | −0.948 [−2.893, +1.474] | +0.02525 |
| Separated | rho95 | +0.01909 [+0.00720, +0.03563] | +0.03271 | +0.00529 [+0.00222, +0.00968] | +1.697 | −0.091 [−1.804, +2.749] | +0.02043 |
| Separated | two_levels | +0.02406 [+0.00916, +0.04481] | +0.04076 | +0.00570 [+0.00227, +0.01064] | +1.655 | −0.883 [−2.726, +1.412] | +0.02578 |

All differences compare `survival-constant` with r29a for 20 dBZ at F36–60. The full sample has 4,840 frames across 4,080 distinct site-hours. Its separated subset has 2,334 frames across 1,986 site-hours. The last column gives a total weight of one to each distinct site-hour. The .90 and .95 screens use the correlation measurement on weaker echoes. The two-level check looks for vertical confirmation. The separated dates are a subset, so these are related tests.

**Decision.** Gains at equal area and in the full score persisted under .90 in both samples. Excess false coverage remained below three per 1,000 measured clear cells. The share of forecast echoes that were false rose by 0.126 percentage points on all dates and fell by 0.948 on separated dates. Both uncertainty intervals include zero. Giving each measured site-hour the same weight changed these to +0.003 and −1.133 points. Precision is still a risk, especially given the earlier 24-start result. Both larger samples would have had to lose precision to trigger the added stop rule. The stricter training arm had already failed. These results justify **one** comparison against the withheld calendar. No change to the requirement on false-alarm share for release. No candidate is approved for publication.

Receipts in `$U/qc` cover the radar masks (`b5d76cc733cdb1a89275ef8291b339f0f170b5e0de60334122acb8a3ff707c48`) and `daily-rescore-survival-constant/report.json` (`69c7e4ffbcaee963b4322600dc70a4e79aa91d9db492be5ce48e272f237afa62`). The [decision program](../scripts/fart_unified/trial_decision.py) returned an empty list of concerns. Checks through 15:45 included 985 FART tests, 88 backend tests and 94 frontend tests. The prior NumPy import warning remained.

### Frozen forecasts and comparison plan at 15:50 UTC

Development closed with `$U/selection-20261228.json` (`b3b83dcafab462d9878bec28279109050940ab99ed310d3e7cf56c9649f13487`). The [forecast registration](../scripts/fart_unified/blind_run.py) in `$U/independent-pairs/method.json` has digest `307fd7e49a3ce7d92bb39ed1ff993b0396f4f212d09b514acc69f9fa1dcb9f96`. It binds the pre-issue weather, schedule, code and weights, the development decision and the successful CPU concurrency proof. Vibe started issuing 30 historical launches at 15:49:54 UTC. Use two low-priority single-thread workers to keep the exact CPU implementation previously verified. Forecast all 3,360 three-hour windows before retrieving the radar to score them. Recheck the comparison excluding the 164 windows near older radar exposures. Repeat the .90 measurement check only after recording the official result.

**External comparison plan.** After FART scores and the accuracy decision are recorded, extend the [separate 2025 comparison](#secondary-measurement-and-operating-checkpoint-at-1508-utc) to the exact 2026 paired forecasts and measured radar. Freeze exports and run in a separate `data/performance/fart-scorecard-20261228/independent` directory. The schedule alone yields 311 eligible issue/lead combinations across 28 launches. Before missing radar this gives 976 frames at F13–18, 1,984 at F19–35 and 2,016 at F36–48. The last band covers 19 launches. Include all qualifying sites from each combination with any measured radar. Retain the exact same grid cells for all three forecasts and report missing observations. Use paired resampling by launch and the predeclared exposure sensitivity. No comparison at F49–60. Never use these results or any other forecast system for inputs, tuning, decisions on the candidate, or verification truth.

### Location and timing across 357 dates at 15:51 UTC

Reused the [same decomposition and exchange of endpoints](#area-location-and-time-on-36-launches-at-1526-utc) on the larger 2025 set. Totals rechecked against both fixed scores. These are descriptive diagnostics.

| Sample | Radar | Δ FSS33 | Mean component | Local component [95%] | Local at equal area [95%] | Local at 99 km |
|---|---|---:|---:|---:|---:|---:|
| Daily | Original | +.02625 | +.01292 | +.01332 [+.00683, +.02167] | +.00297 [+.00099, +.00563] | +.00950 |
| Daily | .90 | +.01696 | +.00953 | +.00742 [+.00401, +.01187] | +.00274 [+.00076, +.00537] | +.00602 |
| Separated | Original | +.03264 | +.01925 | +.01339 [+.00501, +.02482] | +.00265 [−.00009, +.00673] | +.00900 |
| Separated | .90 | +.02381 | +.01593 | +.00788 [+.00288, +.01476] | +.00256 [−.00022, +.00666] | +.00578 |

The .90 screen still gives +.00742 of the +.01696 gain from local agreement. Fixing the total coverage reduces that local gain to +.00274. Its interval excludes zero here, unlike the smaller 24-launch sample and the separated subset. This supports modest improvement within a scene, with substantial calendar dependence.

| Sample | Radar | Span | Pairs | r29a | Candidate [95%] | Difference [95%] |
|---|---|---|---:|---:|---:|---:|
| Daily | Original | 1h | 3,308 | −.00134 | −.00007 [−.00360, +.00379] | +.00128 [+.00014, +.00270] |
| Daily | Original | 2h | 1,684 | +.00415 | +.00669 [−.00395, +.02110] | +.00255 [−.00086, +.00665] |
| Daily | .90 | 1h | 3,308 | −.00103 | −.00018 [−.00375, +.00375] | +.00086 [−.00016, +.00213] |
| Daily | .90 | 2h | 1,684 | +.00526 | +.00603 [−.00510, +.02114] | +.00077 [−.00227, +.00442] |
| Separated | Original | 1h | 1,592 | −.00284 | −.00124 [−.00522, +.00213] | +.00160 [+.00024, +.00359] |
| Separated | Original | 2h | 806 | +.00054 | +.00421 [−.00590, +.01410] | +.00367 [−.00077, +.00924] |
| Separated | .90 | 1h | 1,592 | −.00306 | −.00166 [−.00571, +.00178] | +.00140 [+.00015, +.00321] |
| Separated | .90 | 2h | 806 | +.00026 | +.00310 [−.00672, +.01277] | +.00284 [−.00077, +.00755] |

Positive scores mean the true order beats exchanging the endpoint hours. The candidate weakens the one-hour reversal seen with r29a but even its own one-hour point estimates remain just below zero. The two-hour differences all have intervals spanning zero. Do not claim success predicting exact storm timing. Receipt `$U/qc/time-order-triplets/report.json`, `837329987e3dbdb14ea00d94539e904f9df12ea81ade1613593097b11ae7c170`.

### Clustering on daily scenes at 15:51 UTC

[Definition and launch samples](#clustering-on-the-signed-development-starts-at-1529-utc). Differences from measured radar in percentage points, r29a → regional candidate.

| Sample | Radar | 9 km | 15 km | 33 km | 63 km | 99 km |
|---|---|---:|---:|---:|---:|---:|
| Daily | Original | +4.71 → +4.92 | +2.87 → +2.85 | −0.53 → −1.22 | −2.77 → −3.75 | −3.65 → −4.04 |
| Daily | .90 | +3.55 → +3.75 | +1.94 → +1.93 | −1.11 → −1.79 | −3.13 → −4.11 | −3.43 → −3.83 |
| Separated | Original | +5.97 → +5.97 | +4.03 → +3.64 | +0.45 → −0.96 | −2.36 → −4.09 | −3.35 → −4.19 |
| Separated | .90 | +4.37 → +4.37 | +2.68 → +2.30 | −0.48 → −1.89 | −3.02 → −4.75 | −3.37 → −4.21 |

Both versions still cluster echoes too tightly at 9–15 km. The candidate worsens the shortfall at 63 and 99 km on every daily comparison. Better agreement on regional amounts does not by itself solve the organization problem. Receipt `$U/qc/structure-triplets/report.json`, `e7041fb7c853a071f841e84608a02b403f4e5822b8bf314d3b44429b8170c602`.

### Matched comparison preparation at 16:01 UTC

The [one-way 2025 export](../scripts/fart_scorecard/daily_export.py) verified all 357 earlier daily launches and sealed 508 issue and lead pairs from 126 starts. Receipt `data/performance/fart-scorecard-20261228/late/cases/receipt.json`, SHA-256 `0e8369e55d997260e51b4f2f148b818b72d876d1218bea564f9eb1bba84f2f45`. These files contain the two FART forecast maps, radar and verification counts only. The 2026 forecast comparison remains in progress.

The [2026 schedule](../scripts/fart_scorecard/held_schedule.py) fixes the identity and earlier exposure flags of each of 4,976 opportunities before observations. The sensitivity subset allows 924 / 1,874 / 1,931 before missing radar. Geometric coverage was checked over all 106 radar sites without accessing any other forecasts. [The exporter](../scripts/fart_scorecard/blind_export.py) requires the complete official verification, reproduces the scores and checks every exported 20 dBZ contingency table. [The comparison program](../scripts/fart_scorecard/independent.py) uses a separate directory, shares the same [decoder and validation](../scripts/fart_scorecard/daily.py) as the daily comparison, and saves only totals and provenance from the external forecast. It uses paired resampling of the same launches for all forecast systems. The original daily comparison continues to use valid weeks. No ranking or fitting program imports this comparison code.

Synthetic tests included shifted forecast times, altered detections, weak and strong echoes, a completely quiet scene, a missing radar volume, unavailable lead hours, and earlier exposures. All 991 related tests passed. The existing NumPy warning remains. **No external maps have been fetched for either comparison.**

**Illustrations and recount.** As planned in [the storm study](fart-storm-network-20261228.md#how-to-inspect-all-three-hours-without-cherry-picking-a-storm), after the official score recheck the F13–35 and F36–60 counts, FSS33 and one- and two-hour transitions with independent arithmetic. Run the check on both schedules. Use the unchanged [example selector](../scripts/fart_storm/evidence.py) on the full schedule for the median, best and worst changes on active windows plus the largest false increase on a quiet window. Use the same measured footprint for all panels. No examples selected from the external comparison.

### Rehearsal of the independent recount at 16:06 UTC

[Independent recount](../scripts/fart_unified/blind_review.py) for the untouched comparison, [report builder](../scripts/fart_unified/blind_report.py) and [offline browser tests](../tests/fart-review.browser.cjs). Arithmetic and example selection are fixed before opening the independent radar. The 2025 rehearsal matched the reported counts and scores on 7,888 measured frames from 8,064 scheduled frames. Leaving out each of the 24 dates in turn left the late 20 dBZ FSS33 improvement positive, +.01220 to +.01728. There were 1,352 eligible three-hour scenes, 651 active and 99 quiet. The active lower median change was zero and the extremes were +.75022 and −.11895. The selected dry example added 209 echoes. These examples illustrate variability. Do not infer an average gain from the best example.

On Vibe the rehearsal examples receipt is `$U/qc/illustrations-fit/examples.json`, SHA-256 `147f6de14e0dbe66383d63dccbe0b125a948c3dd63d22c9388dfd1ac992a1355`. The offline desktop rehearsal exercised 36 views, keyboard, animation and seven browser widths. Generate the corresponding independent report only after the official decision. No public pages changed.

### The F03 to F04 transition at 16:35 UTC

[Method, evidence and file locations](fart-reflectivity-handoff-20261228.md). On Vibe, measured the rendered numeric fields from six completed launches, replayed the median filter using the private December 27 snapshots, compared the delivered and tracked forecasts, and matched radar for two periods. Comparing F03 versus F04 for the same valid time gives F03 an extra hour of observations. At equal forecast area F03 found more 20 dBZ echo at all 12 times. Of 12,220 correct F03 strong-echo cells lost at F04, 11,275 still had a forecast echo of 20 to under 35 dBZ. The median filter is only part of the change. Among five valid hours the full generator improved F06 strong-echo skill and harmed F06 moderate-echo skill.

The M1 kept the issue weather and tracked source fixed on 715 development cases. Using the early indicator alone at F04 added 6.68 false returns per 1,000 clear cells at 20 dBZ on the radar branch. The F03 calibration alone added 9.64. Do not substitute either one. A single private 16Z directory recorded the nine F04–12 intermediate fields using the existing opt-in publisher feature. It has no influence on the forecast. Verify against the completed issue before relying on the snapshot.

[Hourly LLM proposal](fart-llm-forecast-trial.md). Separate the ability to write and run numerical code from the hypothesis that weather-specific LLM decisions improve skill. The current physical water solver prescribes FART winds and pressure. A fully independent atmosphere needs a separate solution for both. The Markdown is an experimental design. No new service, paid requests or public products.

### Operational check at 16:36 UTC

The 15Z issue finished all 85 frames. The public 16Z issue started normally. Twenty of the 30 independent replay launches finished by 16:33 UTC. The live 16Z F12 temperature map was ready 1,934 seconds after initialization compared with 1,810 on the 15Z run. Cause is uncertain. Gave the two private replay workers idle scheduling at 16:33 UTC and one shared CPU at 16:34 UTC to protect live processing. No change to their per-issue threads, to forecast logic or to any service. The related Vibe suite passed 1,001 tests, with the existing NumPy size warning on import.

### Private demonstration registered at 16:55 UTC

The [Northeast plan and rehearsal](fart-llm-northeast-20261228.md) use four hours in a 576 km square selected by active radar at 16Z. [The recorded program and criteria](fart-llm-northeast-plan-20261228.json) bind an observation-only water calculation with and without weather-specific decisions by the coding agent. Both use the same program. No other forecasts, paid calls or public changes. The 16Z dress rehearsal exposed empty map cells from converging particle motion. Separating its transport from vapor flux removed all 109 holes. Both branches with the revised solver passed the budget and delivery checks. The 17Z run must be received on Vibe before 17:50 UTC. The primary endpoint is F04 20 dBZ 33 km neighborhood skill against the fixed solver. The comparison to r29a is downstream of issuance.

**Live processing first.** At 16:50 UTC, after 24 of the 30 independent runs had finished, temporarily paused the two Vibe research workers during peak live rendering. This is a pause between CPU instructions, with no change to the forecast data or code. The 17Z demonstration uses the M5.

### Verification and graphics at 17:08 UTC

The [private demonstration](fart-llm-northeast-20261228.md#review-and-verification-tools) has a renderer, a portable archive and an independent comparison against the operational run, radar and ASOS. One check exposed a rounding error in the new snow and QPF legends at exactly one inch. Comparing in the underlying field units preserves the boundary even at float32 precision. The new trials pass 20 tests. A rehearsal copy passed all archive checks and rejected a deliberately corrupted panel. No changes to the locked weather calculations.

### Live timing and matched forecast area at 17:12 UTC

The two replay workers resumed at 17:09:52 UTC under idle scheduling, on the normal 12-CPU affinity. Vibe completed 16Z at 17:11:43 UTC. The run had 116.9 seconds left from 3,442 seconds, 85 frames, 11,283 WebP files, six complete public runs and a clean retention result. The weather-plains cgroup used 8,208.13 CPU seconds between idle samples, with no OOM kills. This interval includes the whole operation, not just echo calculations. Files under `$U/qc/issue-16-budget`. The completed issue’s 16Z F04–12 stages were also checked against the published grids. Follow-up receipt `c27d32a982f9903c9aed737f4304511522802cd9d85b769b0cd05c8439dd4dfd`, stage comparison `d4f215da01feb0f3e0714f80afa83de64f70d5d33f189ad6275f08f4f16d9486`. Keep these separate from the prospective trial.

Before the 17Z observed packet, [specified three diagnostics](fart-llm-northeast-20261228.md#what-explains-any-difference) alongside the fixed forecast score. Inspect the hits and false echoes gained and lost, repeat the comparison at equal areas, and report the regions with weak upstream radar separately. No changes to the F04 endpoint, forecasts, thresholds or promotion policy. All 23 trial tests passed.

### Decision instructions at 17:17 UTC

[The four-hour Markdown instructions](fart-llm-storm-instructions.md) describe the subset of the national design that can be tested today. They specify the packet, permitted decisions and reasons, grid orientation, water limits, missing data and issue boundary. They implement the earlier locked contract for this session. A [second-host replay](../scripts/fart_agent/replay.py) can independently recompute a sealed result and record timing, peak memory, numerical differences and threshold crossings without replacing it. Twenty-four unit tests passed.

### Seals and first maps at 17:26 UTC

**Long range.** All 30 pairs finished and passed the forecast check at 17:22 UTC. In `$U/independent-pairs`, receipt `f7f772aee57426ab57f8a2bb0f2883b5652331fda67b426b3baa87b26b212ffb` and precommit `c287586561ac5410d0ad62b194eee168ecd25793b42a5b7de05de260d3e0e16d`. Only after that second receipt did the 10,080 reserved radar windows become accessible to the measuring program. The first three-worker gathering process exited with status 143 after 137 saved volumes. No cause established. Restarted on two idle-priority workers, resuming from the same files, with unchanged thresholds, window and code. Never restart the forecasting side on the reserved calendar.

**Short range.** The [private 17Z trial](fart-llm-northeast-20261228.md#forecast-made-before-verification) was sealed at 17:24:45 UTC before the operational comparison was accessed. The [88 maps](fart-northeast-2026122817/README.md) and four-band decisions are available for inspection. Receipt `5b4e5c9787824248d2fb49987e16ccfdf540c4ce590530f5f8ca0297262fb24f`. Separate r29a capture `af7f1c90d965a5b44948d90138ddbf393da89561aacec2a7a60a665be6e2a451` on Vibe. M1 and M5 each reproduced all fields exactly on three replays, `repeat-m1-3.json` and `repeat-m5-3.json` beside `issued.json`. Unobserved source regions leave offshore streaks. Keep all measured targets in the primary scores. No release or external LLM service.

### Vibe interruptions, Mac handoff and window costs at 17:38 UTC

The second Vibe reserve reader also terminated with status 143, after 235 stored scans in total. No OOM event appeared in the command cgroup. Cause unknown. Revalidated both precommit and pairs, then copied that plan, both receipts and the 235 files to the M5 in `$U/qc/postseal-2026`. The Mac checked the 10,080-item roster and the same software hashes before resuming the original observation reader at 17:30 UTC. No change in date selection or scoring. Early cross-checks found identical composite arrays in three newly decoded files. One interpolated 1 km point differed by .0078125 dBZ. The long-range target uses only the composite. The M1 is separately checking all 235 Vibe scans.

[National timing](fart-llm-national-20261228.md). A four-hour numerical pass in 60 sections on the M5 took 26.52 seconds. It disagreed on 29.2% of the wet overlap area by F04 at 20 dBZ. Reject simple independent stitching. A shared calculation needs a single spatially continuous motion and water budget before any map is made. No scores from this exercise enter the two registered tests.

### National registration and radar reproducibility at 17:48 UTC

[National comparison](fart-llm-national-20261228.md#national-trial-registered-at-1747-utc) locked at 17:47:51 UTC. M5 and Vibe agreed on the 15 checked files. A single continuous calculation, including the strongest corrections, ran in 29.52 s and covered the active grid. M5 timing and conservation receipt `76b8e35f18a43cd4327ab59fdf9a81c1a2ac48e80e8a85d140d33f96da07a128`. Hold the 17Z scores and all other forecasts for the new cycle until both sets of national maps are fixed.

**Separate long-range evaluation.** The M1 independently rechecked the 235 Vibe files in the interrupted 2026 reserve reader. All 2,927,657 composite samples matched exactly. The separate 1 km diagnostic differed on 18 of 1,331,210 samples including one threshold crossing and a maximum 37 dBZ difference. Only composites are used in the registered long-range evaluation. The 1 km branch is not bit-reproducible across these platforms. Retain the Vibe originals and complete the identical composite reader on M5. Recheck file `$U/qc/reserve-m1-rechecked.json`, SHA-256 `4f2b0e9abc95b49fca2d1facd2650ca92df6e45e2eaaedeaf276495d3c0a9f07`. No weather selection or change to the original release criteria.

### National check before observations at 17:57 UTC

The [summary, scoring and map tools](fart-llm-national-20261228.md#how-to-inspect-the-weather-and-judge-the-decisions) run separately from the registered forecast program. Forty-five agent tests passed. A synthetic M1 test with uncorrelated 40% missing observations had zero 33 km windows meeting the 109-cell support requirement. The equal-area check correctly refused to score it. With contiguous gaps, the M1 scored a synthetic national four-hour case in 11.42 seconds at 1,098 MiB process peak. This is a runtime check with no weather result. Checked the map projection against the 17Z observations. M1 also verified the national registration. No live changes.

### Tools for inspection at 18:06 UTC

[National swipe comparison](fart-llm-national-20261228.md#offline-comparison-and-replay). Checked the before and after formats against synthetic inputs in offline Chromium at widths from 320 to 1,210 px, including switching products, maintaining the same region, swapping sides, moving the divider and animating all four hours. Enlarged mobile city labels and preserved the 20 dBZ tick on small screens. Forty-six trial checks passed. The operational website remains unchanged. A missing MSG5 warning in a separate M5 observation log concerns nominal tilt angles. The existing volume decoder uses the measured elevation of each ray and checks the spread of a tilt. Do not overwrite or resample the registered observations.

### Live run and next matched hours at 18:10 UTC

Vibe finished the 17Z r29a run at 18:07:02 UTC after 3,059.12 s of its 3,457 s budget. All 85 frames and 11,283 WebP files were present. The website listed six complete runs. Retention removed 11Z with no failures, 157 GiB free at 18:07. The weather-plains service used 7,860.12 CPU seconds between idle samples without an OOM kill (`$U/qc/issue-17-budget`). The extended suite passed 1,047 tests with the existing NumPy import warning.

[The follow-up](fart-reflectivity-handoff-20261228.md#same-hour-follow-up-specified-before-20z) adds three same-valid-hour comparisons and four comparisons within the same issue. At 18:08 UTC, before operational publication, reserved `data/plains/experiments/tracked/2026122818` for the existing private sampling hook. It can save F04–12 only for this cycle, about 192 MiB, if disk space permits. No switch, restart or change to a public product. The 17Z tracked field was never reserved. Do not infer it from final reflectivity. The new reader refuses to access delivered maps without the national seal. Thirteen focused handoff checks passed.

### National forecast and first radar score at 18:28 UTC

[National forecasts sealed at 18:25:43](fart-llm-national-20261228.md#forecast-sealed-at-182543-utc) on Vibe before the 18Z r29a comparison was read. [Forecast panels and offline review](fart-national-2026122818/README.md). All 13 fields were calculated at every active location through four hours. The two runs and saving on M5 took 67.06 s. Notice the coastal rings and rapid loss of stronger returns. Retain all cells in the comparison. National reference receipt `1c3597d0ca8c8168e0aa5dc0d048bd996882df14af62837303c4a5995933bc8f`.

The [17Z Northeast trial at F01](fart-llm-northeast-20261228.md#first-northeast-observation-at-18-utc) had a .0001 lower 33 km score with the decisions than without. More strong hits and more false returns at 35 dBZ. A validation stopped the first read before scoring due to sorted keys. Ordering by name in the reader corrected this without editing either trial or its formulas. Sixty checks passed. First report `9bfdf211d821c146f1a74c610e87382dbaf698d64b8da2ce3348444ec347947f`. Use the final revised station reports for the final table.

### Second Mac and coastal arc test at 18:33 UTC

[Exact four-hour replay and separate coastal experiment](fart-llm-national-20261228.md#checking-the-coastal-arcs). The original M5 agent/control pair stayed fixed. The second set uses identical initial reports, advection and decision list. Only the initial marker in missing radar regions changes. Plan `a195d4745fb4fc2a9d73bc367514792a167b109c17475a12450556668156d0ec`, stored in `$U/qc/national-18/edge/plan.json` on M1 and Vibe. Of the initial estimates at or above 20 dBZ, 2,203 detached cells are removed by construction. Require future measured verification. This test was proposed after seeing one of the original forecast artifacts. No public or model training changes.

### Second method of filling missing radar at 18:36 UTC

[Unchanged inputs and results before verification](fart-llm-national-20261228.md#independent-check-of-the-extra-forecasts-at-1836-utc). Additional forecasts reached Vibe before 19Z. Receipt `4e061d4ee488c11aa09c0e90512f06fc14c2b4e8bb6d22cc50e7a50deb50025b`, counts and map `b8a22b35ec33e558faffd342b89b10d83ed083e534f502641e34d51f7d40397d`. The West Coast ring shrank while a smooth eastern halo remains. Check actual hits and false alarms separately from missing observations. All 67 agent, radar-extension and handoff checks passed. The SSH wrapper for the M5 collection ended with status 143. The worker survived, so no second reader was started.

### Split the effect of the national decisions at 18:40 UTC

[Attribution protocol](fart-llm-national-20261228.md#how-much-came-from-storm-placement) `11318ca5070be83d3ea7718b19d5d416733d10bd15dd3fab676f3e4459c75559`. M1 uses the original 18Z observations and decisions to separate motion from condensation. Do not change the forecasts or use these explanatory replays as additional candidates.

### Individual storm locations and timing at 18:45 UTC

[Secondary protocol](fart-llm-national-20261228.md#did-individual-storms-arrive-at-the-right-time-and-place) frozen on Vibe before 19 UTC at `24b7ee6feeb96d484882960c395adf968c0994deb497e3c86910d8b75d59922b`. The M1 [diagnostic replays](fart-llm-national-20261228.md#how-much-came-from-storm-placement) completed and were received on Vibe at 18:42:24 UTC, receipt `9ea498184b0e777370d760782ba6edfcc31fe416134f988fa9ad09987b49db19`. The net reduction in strong forecast area at F04 came mainly from the condensation decisions. Need radar to check skill. All 74 focused tests passed. No changes to published weather or forecast selection.

### Verified independent radar archive at 18:52 UTC

The collection finished on M5 at 18:50:16 UTC after 4,815 seconds. The existing 235 scans plus 9,548 additional scans gave 9,783 unique measured volumes on a 10,080-frame schedule. The other 297 are missing. No substitutions. The M5 reader continued after the SSH session closed and Vibe matched its final receipt. The locked method, inventory and the exact aligned scans were checked in separate steps.

| Private evidence relative to the analysis directory | SHA-256 |
|---|---|
| `unified/independent-pairs/precommit.json` | `c287586561ac5410d0ad62b194eee168ecd25793b42a5b7de05de260d3e0e16d` |
| `storm/reserve/truth/receipt.json` | `568f2d80b4e28ecd0688dffd680a724bc6e306c34954fc98ef22fcd16b65a5ab` |
| `storm/reserve/locked/receipt.json` | `211fa3a2cb44bb504362995c9a8978c6e6da27c6d7ee81e168392c5ed6e843f3` |
| `storm/reserve/labels/receipt.json` | `38e8e7b68f2b8a6f383641e159cdda2884967cfad194c0e646f5a4273b6f65b7` |

The full analysis, lifetime, moisture, echo and storm regression suite passed 1,065 tests on Vibe. The previously observed NumPy binary-size warning appeared during the full suite. The national forecast, evaluation, object, attribution and independent comparison modules all imported successfully with this warning promoted to an error. Live FART kept rendering on Vibe during verification.

### Independent decision at 18:54 UTC

**Hold. Keep r29a live.** [Report and diagnostics](fart-independent-20261228/README.md). The precommitted `survival-constant` challenger passed 16 of 17 checks on both calendars. All 9,783 measured frames were counted. F36–60 20 dBZ FSS33 .16154 → .17955, change +.01801 [+.00327,+.04200]. Equal area +.00221. Detection +1.020 points, critical success +.00649, false per thousand clear +2.213. One-hour lingering −1.173 points and retention −.777. Two-hour lingering −.576 and retention −.468. False share rose .473 points [−2.971,+2.302]. Its point estimate failed, as did the +.376 points on the reduced sample. Keep the original rules. Do not select a new hour range or refit against this reserve.

Official receipt `5608cf7ca64679af1aa25c51e3f02f342af434c1f935543cb29a0935805d0137` in `$U/independent-pairs/report.json`. Independent recount checked FSS, hits, false calls and transitions on both schedules, example receipt `a72cbe35115151f9a16e9f0886ec544f3143d047a302fbe3ad9f962a9155967b`. The [review](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-independent-20261228/review/review.html) passed Chromium checks across 27 views and seven widths plus keyboard and playback. Review receipt `92116f5ae60aa2d5f7cda5d90969a3a20f3b498e61d4e0951a66488b551762ef`. The stricter native radar screen is running after the recorded decision. The HRRR comparison is now eligible and remains outside all forecast or selection code.

### Independent surface and external checks at 19:15 UTC

The release decision was frozen at 18:54:27 UTC. The [ASOS diagnostic](fart-independent-20261228/README.md#surface-reports-after-the-decision) found wet reports for 10 of 33 additional 20 dBZ radar matches and 124 of 127 r29a matches. Nine of the 33 had a .01 inch gauge reading. The check retained 27,126 complete station-hours at F36–60. All 415 sites were collocated to the forecast grid with a common radar mask. Repeat after the stricter correlation filter.

The [external scoreboard and miss counts](fart-forecast-comparison-20261228.md) cover 4,836 valid 2026 scenes and 2,455 development scenes from 2025. For F36–48 in 2026, 4,440 of 5,771 strong radar peaks had no corresponding forecast peak anywhere in the measured scene. At 24 km the counts matched were 174 for r29a, 174 for the unchanged strong component of the candidate and 1,231 for HRRR. Even perfect in-scene rearrangement of the r29a peaks could only match 381. HRRR was used solely for an external scoreboard after the decision. The trial had no access to these forecasts. Do not use them to tune, learn or select a forecast. Seven station and counting checks passed.

Vibe delivered all 85 frames of the public 18Z forecast by 19:08 UTC. Its private resource samples begin 18:17:08, end 19:07:59, span 7,815.89 CPU seconds, and show zero out-of-memory events. No operational settings changed.

### Full Astra handoff at 19:18 UTC

[Registered comparison](fart-astra-versus-r29-20261228.md) and [forecast instructions](fart-astra-run-instructions.md). The dedicated GPT‑6.3 Astra medium process started in an isolated workspace on Vibe at 19:14 UTC. It has the 18Z observation packet and responsibility for the calculations and map production. The retrospective program test will use the previously opened 30 launches and paired radar archive. Keep the public r29a service unchanged. No comparison data or other forecast can enter the forecast workspace.

The first 18Z program includes tracks specific to this issue. Preserve them for that run. As recorded in the plan before scoring, require Astra to regenerate placements from the observations for the archive and report the distinction. Do not transplant the 18Z tracks to other weather.

### Complete dedicated forecast at 19:21 UTC

[Forecasts, code and checks](fart-astra-2026122818/README.md) · [Run and limitations](fart-astra-versus-r29-20261228.md#first-complete-forecast-at-1921-utc). Seven minutes thirteen seconds elapsed including weather decisions and coding. Numerical pass 42.75 seconds on Vibe. All 85 hours, 13 fields and nine map sheets verified for numerical integrity. Weather skill is a separate comparison. No release.

### Independent Astra runs at 19:48 UTC

[First provisional hour](fart-astra-versus-r29-20261228.md#first-matched-hour-at-19z). Both methods were measured against the same Level II cells. 20 dBZ neighborhood placement improved, 35 dBZ detection fell, and all six station errors increased. Vibe keeps the r29a control and measurements in `$U/qc/astra/18`. Reference receipt `fc0b80bf6b0f0bdd13087f8a92a057f88026f4b1ff53111a088aecd7052dbf6d`. First paired result `55a0b8dc5b40fa86a9bfae5bbd804c1cbb18fb61ae682b75c9940d2680ff03eb`. The F01 observation existed by the time Astra finished. It was excluded from the original workspace.

[Archive registration](fart-astra-archive-20261228/README.md). A separate GPT‑6.3 Astra medium call created the complete portable physics and weather decisions from a 2024 development packet, followed by an end-to-end rehearsal on M5. The method can be frozen because the fresh operator's choices use a bounded format. Decisions are retained, avoiding further calls on replay. Practice schedule `98616af80287bd0ede5aa5fa064effe639fc92836b08cc27f0ee86593ffd4e71`, independent decisions `6940efed1b181110983769ddc33f5e143a1279235dde05b64f17e945360a7691`. M5 run receipts `554484da703fd095684640c98b1b3461d22a1a1b5d0d2df17136bbfc3b3a71fd` and `924785e12cbe4b39b7ed04782085628d5c3e242503e15b0f2b4c31337ce323b4`. The test uses no launch from the registered archive study. No public changes.

### Stricter verification completed at 20:01 UTC

[Original candidate compared on the same 5,775 late scans with a stricter radar screen](fart-independent-20261228/README.md#stricter-radar-check-after-the-decision). The check replayed 5,029 native scans with potential 20 dBZ returns, including two azimuth ordering differences between the M5 and Vibe. Recovered only after matching all original values in both layers. Yuma reader in commit `e5503d2`. Tucson additionally used scalar NumPy sorting, giving the same order as the M5 on that sweep. [Sensitivity report](fart-independent-20261228/sensitivity90/report.json) `9a7d7adde768d494595f4b3e228970ca563e3baaa7d55857de06be35b3c5fe49`. [Matched station report](fart-independent-20261228/surface90.json) `710e8cc68581285a50d7287eea245dcc89668f63e3c3733cf5939072e3cf16f1`. The stricter screen removes 14 weakly supported added hits, lowers the neighborhood gain to .00814 and increases false share by 1.84 points. No change to the rejection.

### Astra archive finished at 20:04 UTC

**Retain r29a.** [Complete results](fart-astra-archive-20261228/README.md). 60 national forecasts, 5,100 hourly field sets, 9,783 paired radar frames. 20 dBZ FSS at 33 km over F13–60 was .22292 for FART, .05116 for the autonomous program, .05581 with fresh decisions. The incremental decision gain of .00465 was small and faded to .00078 in the later band. Detection and false share failed, as did the surface fields and F60 total precipitation. The lower mean absolute error for single-hour rain came with 7.1% detection of measurable gauge reports versus FART's 46.9%. The [integer recount](fart-astra-archive-20261228/diagnosis.json) indicates that 86.7% of observed 20 dBZ cells for the operator were in scenes with no such forecast anywhere in that radar's coverage. For FART this figure was 57.0%. Major missing systems merit attention before trying to shift individual cells.

**Reproduction on Vibe.** Use the project root, `WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1` and one thread per numerical library. No live data writes. `J=data/performance/fart-moisture-20261227/analysis-20261227`, `U=$J/unified`, `B=$U/qc/astra/batch`, `P=data/plains/env/bin/python`. $B on M5 is the same path under its research `results/analysis-20261227/unified` tree. The M5 ran four concurrent single-thread replays. The caller program and decision format are immutable for this test. Pre-issue radar receipt `bff8098978cc8aa80db2c6dc5789c1dcaf034ab13a2cbd6ac21d94e79bdb3eb0`, earlier ABI receipt `c07e7ec1f4c0491852ff3b80296804c809e53bdc0d6d8f3f03e584bec981d537`, case table `e7cc949995c1c106171bc7a29a94f4304c88c10c68ff72ee5f350f6ca5dac995`. Use the [recorded decisions](fart-astra-archive-20261228/decisions/README.md). Do not rerun inference to obtain a different decision. The fresh operator used Codex GPT‑6.3 Astra medium without access to tools or privileged files. Per-hour checksums are backend-specific.

```bash
# Run the frozen programs on the same M5 only if regeneration is needed.
spec=f05dd4efadc288459d0a302ca9a01fc50988593a8128a3046039cd06f956a9a7
decisions=46da387b93a36cabd730d69bf2e5e39bca3b29a7ec3a015324f49e5b673bb88f
"$P" -I -B "$B/runner.py" "$B" "$spec" auto --workers 4
"$P" -I -B "$B/runner.py" "$B" "$spec" operator --workers 4 --decisions "$decisions"

# Use the sealed grids on Vibe for the following checks.
prediction=9b6d100b1ec956f55caaba03da587a1d0794986c44aeb626827466c267356798
"$P" -B -m scripts.fart_astra.verify "$J" "$prediction" --workers 2
"$P" -B -m scripts.fart_astra.station_compare "$J" "$prediction"
"$P" -B -m scripts.fart_astra.report "$J" 4c89197b729ba5bbac62f2052c5d77eec3213b66d6f4d15b3e31f5e36690ed25 3404ae920fcb25805715dd30d83589028f1341950b3dcbb7d303b1a8ccccc14a
"$P" -B -m scripts.fart_astra.diagnosis "$J" a4ef2aab7f8ddfd3364d9c84a32ae694e2aff6ceec6410932a58952bedca5b3f
```

Checksums of the summary and independent recount are `a4ef2aab7f8ddfd3364d9c84a32ae694e2aff6ceec6410932a58952bedca5b3f` and `9abafd3b434eea0a7d0fbe21327ba6e20fabae0c99a9e382d5619eeffdd81335`. The direct 18Z forecast and archive programs differ. They must remain separate in reports. [20Z plan](fart-astra-versus-r29-20261228.md#prospective-check-registered-at-2005-utc) aims to finish the second direct forecast before observations at +1 hour. No changes to public forecasts, inputs, training, retrieval or hosting.

### Offline comparison at 20:10 UTC

[Archive review](fart-astra-archive-20261228/README.md). Every date has three measured hours for its largest middle-hour radar echo. Where possible the viewer also shows the largest forecast echo and largest operator decision impact. The [producer](../scripts/fart_astra/review.py) uses identical radar coverage, threshold-preserving bins and no image smoothing. 82 selectable examples, 74 distinct sequences. [Offline Chromium test](../tests/fart-astra.browser.cjs) matched counts across all 984 panel selections, checked 320, 390, 736 and 1,240 pixel widths, the 20 and 35 dBZ agreement views and the absence of network requests. No site changes.

### Before the prospective 20Z issue at 20:16 UTC

The [second direct trial](fart-astra-versus-r29-20261228.md#scoring-plan-before-the-second-direct-run) uses separate launch, forecast and control receipts. The monitor and site keep r29a. The shared scorer now rejects a mismatch between the reference grid folder and the forecast issue. Reopening the old 18Z delivery reproduced its first-hour radar counts, scores and surface results exactly before the next station refresh. The original F01 score records the scorer at commit `70132cd`. All 25 Astra checks and all 1,097 analysis, lifetime, moisture, echo and storm tests passed. The broader tests still show the existing NumPy binary-size warning during import.

### Additional diagnostic registered at 20:18 UTC

[Persistence and transition plan](fart-astra-versus-r29-20261228.md#supplementary-question-about-the-sharp-loss-after-three-hours). Determine whether the two direct forecasts add useful information beyond the latest radar image on equal coverage, especially at the F03 to F04 transition. Do not mix these counts with the original all-measured-cell scores.

### First-hour persistence at 20:21 UTC

[Direct 18Z check](fart-astra-versus-r29-20261228.md#one-hour-cross-check-at-2020-utc). `scripts.fart_astra.direct` re-read both sealed numerical fields and the paired sensor images. Recount matched the published 20 dBZ statistics exactly. Zero-motion placement .9061 beat both models in the first hour. Unchanged echoes dominate. Receipt `f0c682a36c7530b116adab82111c7240e1c3b44d6d80b0377f131b12148229c9`. The 29 focused tests passed including the new missing-coverage and transition checks. No changes to the two forecasts.

### Archived 24-hour precipitation and snow at 20:38 UTC

[Per-date counts, uncertainty, and original report checks](fart-astra-archive-20261228/precipitation.md). Vibe built the sample list in `$J/unified/qc/astra/batch/daily`. The final date is outside the available observer archive. M5 ran 58 unchanged forecasts over the other 29 dates, in `results/analysis-20261227/unified/qc/astra/batch/daily` in its existing research checkout. No further LLM inference. The first control attempt needed the static HADS registry. Including the station registries in the isolated Python source copy fixed it. The previous archive station path on Vibe agrees with the recovered M5 control to within 0.000006 mm over 1,139,700 hourly values. Original annual GHCN measurements, station coordinates and local civil times confirmed every interval.

For reproduction, use the project's single-thread numerical environment. Run `scripts.fart_astra.daily_plan "$J"` on Vibe, copy the plan and locations to the existing M5 batch under `daily/` with `daily_extract.py`, then run `"$P" -I -B "$B/daily/daily_extract.py" "$B" "$PLAN" --workers 4` on the M5. Here `B=$J/unified/qc/astra/batch` on each host, with `J` set to that machine's analysis folder. Run `scripts.fart_astra.daily_control "$J" "$PLAN" --workers 3` on the M5 using the matching source snapshot and 60-hour archive configuration. Bring back only `daily/sample` and `daily/control`. Use Vibe modules `daily_check "$J" "$PLAN" "$CONTROL" "$SAMPLE"`, `daily_score "$J" "$DELIVERY"` and `daily_raw "$J" "$SUMMARY"` with the same module prefix. Each output names its predecessor by SHA-256.

| Record | SHA-256 |
|---|---|
| PLAN | `b858394862352e0aebbc6f8259cc9b9bfc22ecfefc7f16f44902f498dad8ac1a` |
| CONTROL | `4a5756567be348042d0ff71948510c3761a8ea8113696bb9db2486bc7df7e7ab` |
| SAMPLE | `6da697cdad3d4b33d05858ab61a2f938a21ff68f07f8314c8f0e8e739fc12705` |
| DELIVERY | `880f62a3e89424830af4954c8a18c0bdee9a85e46479e7f4578b42e573e5adcc` |
| SUMMARY | `b21be4ff2113b08f2971718987bd899217c85f27ad579f84b47e6b2ef353f582` |
| RAW | `2bb3789541ca8796f9830363863c2bd2797c1d0fb83ccedc6e4f41804ec68f01` |

The precipitation comparison favors the archived FART reference. Much of the apparent Astra improvement in average absolute snow error disappears once reports of measurable snow are scored separately. No forecast or service changes.

The 38 focused Astra checks and all 1,110 analysis, lifetime, moisture, echo and storm tests passed. The existing NumPy binary-size warning at import remains.

### Prospective Astra delivery at 20:42 UTC

[Run and clock](fart-astra-versus-r29-20261228.md#second-direct-delivery-at-2039-utc). [Map sheets and program](fart-astra-2026122820/README.md). On Vibe the issue directories are `/home/main/wx-trial.O8c1gMxM` and `/home/main/wx-replay.cFb7BpJy` for 18Z and 20Z, respectively. Each has a read-only input for the forecaster at `raw/<issue>/` and its delivery in `lab/out/`. Keep execution traces private. The scored cases use `$J/unified/qc/astra/{18,20}`. Leave issued code and inputs untouched.

The new program used a 15 km internal circulation, 3 km output and explicitly chosen paths for December 28. The agent wrote all forecasting and graphics code for this issue. It completed at 20:39:35 UTC. The 20:39:43 delivery was fixed before verification and the independent review passed at 20:42:08 after a single interrupted readback. The issue starts prospectively at F01. Manifest `96474a659885ddf1a3db06f2b3ba21e79085e0586315096c4e7b73cf35d49ef2`, audit `84f40991a249a58c8ad697e93c6a365b37b4ba98a335c2385e510fe64a7043f2`. The numerical issue occupies 4,329,083,712 bytes on Vibe. All work is off the public forecast path.

### Do the two forecasts add different information at 20:45 UTC?

[Contingency table](fart-astra-archive-20261228/README.md#when-the-forecasts-disagreed). The read-only four-way count reproduced all forecast and observation counts across 5, 20, 35 and 45 dBZ on the archive. The 20 dBZ Astra-only signals caught 68,769 measured echoes in r29a misses, with 514,817 additional false calls. Keep them separate. Receipt `4cb88ed356ad0cbe5c6241d5967132d86882f93eb9150db95df95cd71ae461d9` from `scripts.fart_astra.agreement "$J" a4ef2aab7f8ddfd3364d9c84a32ae694e2aff6ceec6410932a58952bedca5b3f`. 41 focused tests passed. No fitting or promotion.

### Timing precipitation at the ground at 21:16 UTC

**28 December · 21:16 UTC.** [Ground precipitation timing](fart-precipitation-windows-20261228.md). The 2025 adjustment of existing FART wet chances reduced 2026 Brier error relative to station climatology by 16.68% across 297,874 late three-hour windows. Improvement over a flat 12-hour period was 1.37%, just 0.60% at F37–60. Use a probability timeline for the next private check. No new forecast service or release. The [20Z forecast and FART evidence](fart-astra-versus-r29-20261228.md#control-and-first-station-checks-at-2115-utc) passed all 276 comparisons with the early inventory.

The M5 produced 144 diagnostic station replays for 2025 and 30 on the previously opened dates of the Astra study, using the archived observation-only FART drivers. Vibe reproduced the score and independently checked three-hour timing against annual ASOS reports. The initial M5 reader stopped at the linked station catalog and later at the extra 00 UTC endpoint. Resolve the fixed catalog target, verify its original digest and discard the overlap hour of each annual file. Neither failure produced a score. Private data are in `unified/qc/windows` under the existing analysis directory on each host. Vibe has the public-ready JSON in `docs/fart-precipitation-windows-20261228`. Do not publish forecast probabilities from this retrospective test. Next check an independent reporting network and how early an arrival or clearing window is reliable.

The prior question about delegating everything to an LLM remains a separate numerical comparison. The 18Z replay won only F01 so far at 20 dBZ. At F02 FART won by .0187. Holding the starting radar still beat both. Only common launch and valid time cells are eligible for the three-way check. The new comparison renderer and supplementary station and direction check run in the private verification area. All 60 focused tests passed.

At 21:16 UTC the 1,132-test analysis, lifetime, moisture, echo and storm suite passed. The existing NumPy compiled-extension import warning appeared. The separate gallery check at F01 and F02 passed 24 threshold and panel comparisons at seven viewport widths with no external requests. The precipitation window and direct forecast tests run outside production.

### Independent gauges at 21:19 UTC

[USCRN timing verification](fart-precipitation-windows-20261228.md#independent-gauge-result-at-2119-utc). The M5 made the forecast at 132 locations using the original fit and Vibe found complete comparisons at 129. At F13–60 the error reduction was 15.10% vs the nearest ASOS seasonal probabilities and 1.51% vs flat timing. At F37–60 the timing gain was just 0.65%. Confirm the wider view on different dates before offering a new product. No live change. 62 focused tests passed.

### Private station timeline at 21:38 UTC

[Download](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-precipitation-windows-20261228/preview/review.html) · [Design and scores](fart-precipitation-windows-20261228.md#corrected-odds-in-the-point-preview-at-2138-utc). Coherent hourly, three-hour and six-hour chances preserved the ground signal. F13–60 Brier skill 16.71% and 15.16% vs seasonal station reference on ASOS and USCRN. Slight F01–12 ASOS loss. Both networks found fewer consecutive wet periods than the odds imply. Do not present precise onset, duration or phase. The initial equality guard rejected overlapping cases and stopped before writing. It was corrected and tested. Two Boston dates tested in Chromium after catching a transcription mistake about the month in an update. Verified every probability pair, totals, absent gauges and eight viewport widths. 69 focused Python checks passed. No deployment.

### Timing freezing and cooling at 21:46 UTC

[Matched results](fart-temperature-timing-20261228.md). The 30 archived starts favored FART for freeze timing. FART also timed 40.8% of 10 °F drops within three hours but the difference from repeating the prior day was uncertain. The freeze check included 15,100 complete starts above freezing. Two successive reports required. Just 74 of 418 freezes starting F37–59 met the ±3 h goal. All 32,400 hourly verification totals rechecked and the complete freeze counts agreed with a separate Fahrenheit scan. 75 focused Python tests passed. [Additional calendar](fart-station-replay-20261228.md) selected using the clocks alone. No change to live fields.

### Additional dates and a different approach to air temperature at 21:57 UTC

[Results, verification and reproduction](fart-station-replay-20261228.md). M5 generated 164 weather starts across 34 days, separated from all 30 Astra dates. A second test of three-hour station probabilities returned F13–60 skill versus local seasonal odds of 16.12% at ASOS and 15.22% at USCRN. The F37–60 timing gains were only 0.42% and 0.38%. The private [timeline](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-precipitation-windows-20261228/preview/review.html) uses wider periods from hour 37. Keep it private pending calibration. Mean hourly recalibration had a negligible benefit, with more false freeze forecasts on both networks. A separate direct 24-hour minimum forecast lowered first-day absolute error by about 0.18 and 0.19 °F. A simpler fixed error correction captured most of the gain, and the nominal 80% range covered only 61.8% of independent first-day lows. No deployment.

Vibe reproduced every M5 adjustment and quantile exactly and repeated loss counts. Private files on each host reside under `$J/unified/qc/windows/extra/{training,separate}`, with observation labels and scores on Vibe only. 84 targeted tests passed. No holds lifted, training weights changed or public fields replaced.

### Wet-spell check at 22:08 UTC

[31 launches on additional dates](fart-wet-spells-20261228.md). Reproduced 2,200,800 values before the M5 ran the observation-only surface calculation. A 2025 regression conditional on any wet hour kept FART's 6 h chance unchanged. It improved the joint score of the four possible outcomes by 0.44% at ASOS and 0.40% at USCRN. The separate 3 h benefit was uncertain. At the 50% probability cutoff the new estimate missed 219 more ASOS wet periods and 53 more USCRN wet periods. Equal counts did not indicate a placement gain. No promotion. 94 focused and 1,166 broader tests passed with the existing NumPy extension warning.

[Secondary forward check](fart-precipitation-windows-20261228.md#forward-check-planned-at-2158-utc) is ready in [forward.py](../scripts/fart_windows/forward.py). Use the original probability timeline through complete windows beginning at F04 on the 20Z forecast, distinct from the newer duration method. The earliest complete future window ends at 02Z on Dec 29. Preserve original and revised score receipts separately. No new background jobs.

## A choice of drier periods at 22:15 UTC

[Full results](fart-dry-window-20261228.md) · [Paired decisions](fart-precipitation-windows-20261228/choices.json). Replay the timeline choices people can actually see, keeping ties and all-dry days. At F13–36 the lower displayed three-hour chance reduced exposure to measurable liquid by 2.29 percentage points at airports (1.72–2.92) and 2.20 points at independent gauges (1.71–2.74) against random choice. On 31 different starts the reduction was 2.00 and 2.26 points. Compared with using the better six-hour period, the change was smaller at 0.66 and 0.68 points in the larger sample. The full-precision maximum of the hourly odds did about as well at ranking periods. This question was defined after examining earlier scores. No new fit, site change or operational jobs. All 98 focused checks passed.

The production 21Z cycle finished F84 at 22:09:51 UTC. Elapsed 3,215 of 3,444 seconds with about 229 to spare. Public /wx/api/runs confirmed all 85 hours. Six-run retention recorded the removal of 15Z without errors. The host showed 152 GiB available at the check.

## Northeast decision at 22:17 UTC

[Review the four-hour forecasts and actual radar](fart-northeast-2026122817/README.md#four-hour-radar-check) · [Scores and reasons](fart-llm-northeast-20261228.md#four-hour-decision-at-2217-utc). Finalize after the 22:16 UTC station refresh. All radar scores and all eight comparison images checked against their receipts. Weather-specific changes to the regional solver fell short of physics alone at F04, losing 183 detections and adding 377 false calls at 20 dBZ, or 27.50 per thousand clear. Equal-area FSS also decreased. r29a was worse on broad placement in this region but kept more of the strong echoes. Four-hour precipitation errors at 38 complete sites were within 0.05 mm across the three methods. One regional issue is insufficient to change anything live.

## Pause and restart notes at 22:22 UTC

The owner requested a stop. Research and manual observation collection stopped. No unattended follow-up was created. Normal FART publication and existing learning were left alone. At the handoff check the 22Z publisher reported running. The preceding 21Z cycle was the last checked complete release. No new public product or model was deployed.

### Evidence saved

* [Daytime decisions](fart-dry-window-20261228.md#daytime-results-at-2219-utc) and [interactive station archive](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-precipitation-windows-20261228/preview/review.html) cover different calendars. The display has 30 replays plus the 20Z snapshot. The two decision studies used 164 and 31 starts. The three-hour choice uses only the frozen forecasts. The selectable daytime view preserved all prior numerical data. The 102 focused checks and the offline browser checks at eight widths passed before the pause. The earlier broad test run of 1,166 checks preceded this last view change.
* [Regional decision and maps](fart-northeast-2026122817/README.md#four-hour-radar-check) are complete. The [earlier national experiment](fart-llm-national-20261228.md) and the [direct Astra trials](fart-astra-versus-r29-20261228.md#pause-at-2222-utc) have separate methods and receipts.
* Both provisional direct score files completed before the interruption. Their hashes agree with their job logs, model receipts, control manifests and radar sources. The matching revisions of the station inputs were retained locally by hash. Leave those files intact when reading revised reports. Keep raw inputs, working directories and machine logs off GitHub.

### Where to resume if requested

On Vibe, work from `/home/main/weather-viewer` with `data/plains/env/bin/python`. The following folders are relative to `data/performance/fart-moisture-20261227/analysis-20261227/unified/qc/` unless an absolute path is given.

1. **Check observation availability first.** The preserved files in `handoff-20261228/radar/` cover 14Z through 22Z on December 28. The last file is `radar-2026122822.npz`, SHA-256 `e5195de76044c5bd39f0ac0070e3bac41951bd1096adc3aed530a0a5d969cc05`. Later observations may age out of the live cache. If resuming, use matching primary Level II observations with the original time and coverage rules or mark missing periods unavailable. Do not substitute a later scan, a model field or a dry grid.
2. **Direct comparisons.** Keep the 18Z replay in `/home/main/wx-trial.O8c1gMxM/lab` and the prospective 20Z case under `/home/main/wx-replay.cFb7BpJy`. The local reference, sealed inputs and paired scores are under `astra/18/` and `astra/20/`. Use [score.py](../scripts/fart_astra/score.py) for the first and [prospective.py](../scripts/fart_astra/prospective.py) for the second. Separate revised station reports from the provisional records. The [stationary radar check](../scripts/fart_astra/direct.py) and [expanded gauge checks](../scripts/fart_astra/direct_surface.py) still lack the last 22Z observation. Existing inputs are under `astra/surface/<sha256>.npy`. No new language model call is needed for these saved forecasts.
3. **Station probabilities.** The [planned forward check](fart-precipitation-windows-20261228.md#forward-check-planned-at-2158-utc) starts with F04–06 of the 20Z issue, ending at 02Z December 29. No such period was complete at the pause. The frozen files are in `windows/current/` and `windows/aligned/`. Use [forward.py](../scripts/fart_windows/forward.py) only on complete matching observations. Do not include F01–03 or substitute the later duration experiment.
4. **Separate four-hour experiment.** `national-18/through-3/` contains the last scored national control and decision comparison. The F04 radar is available. Final F04 reports, revised station checks and scored gallery were pending. See [national evaluation](../scripts/fart_agent/national_evaluate.py), [the F03–04 diagnosis](fart-reflectivity-handoff-20261228.md) and [matched follow-up](../scripts/fart_unified/handoff_followup.py). The matched follow-up through 22Z was also pending. No pending experiment authorizes promotion.
