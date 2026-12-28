# Storm development before FART reflectivity

**[Stopped early on 28 December](#decision-at-0111-utc--stop-early-and-keep-r29a).** The 12-launch pilot missed the false-coverage limit and same-area placement check. r29a remains public. Research workers stopped and the independent 2026 radar comparison remains available. [Numerical results](fart-storm-check12-20261228.json).

**Private experiment, begun 27 December 2026 at 23:17 UTC.** The public run remains r29a. All experiment paths live outside the viewer and the production release tree. The [earlier input study](fart-moist-precursor-20261227.md#what-the-generator-can-learn-from-the-6-km-fields) found that point sampling passed only 36.0% of native 6 km columns directly into the coarse predictor. The old adapter preserved zero rain probability and the generator prohibited echoes over 69.9% of missed late 20 dBZ pixels. Turning off weather support everywhere caused too many false returns.

## Question and decision before verification

Do native, evolving 6 km fields add useful information about where echoes develop, grow, persist and clear? Use them **before** the 3 km generator samples precipitation. Forecast inputs may use only the issue's FART station and sounding forecasts driven by observations, fixed geography, FART's own weights, physical equations and FART's seeded noise. No forecast, analysis or derived product from an external model may enter this experiment. No later observations, launch or radar target in the input tensor. The physics is guided by three-hourly forecasts of the same launch. It is not an independent free-running NWP model. Training uses direct NEXRAD Level II observations as labels. The radar archive is never a predictor.

Use four paired arms with the same baseline atmosphere and noise.

1. Reconstruct the unchanged public r29a late-echo algorithm. Its generator is the same as r29. Require an independent check against the existing replay on 3,159 overlapping 2025 maps.
2. Train a weather-only control with the same architecture and training procedure. Zero out the extra physical inputs.
3. Train the storm network on the full, aligned 6 km physics and the same weather. This is the decision arm.
4. Break the location correspondence of the physics at inference while retaining the same weights and weather. Measure whether the true positions matter.

Use 2024 and 2025 for fitting and development. Keep every target from a launch day together. Use a single locked comparison on new 2026 valid times. Follow the [release criteria](fart-echo-lifetime-20261227.md#release-criteria) and [owner's false-cover limit](fart-reflectivity-decision.md#decision-rule). Freeze code, configuration, weights, predictions, scoring and radar inventory before the join. No threshold or variant chosen on the 2026 outcomes can qualify. A miss keeps the challenger private.

- Primary F36–60, 20 dBZ in 33 km squares. Require at least +.010 FSS with the paired 95% interval above zero over 8,000 week-block resamples. Require improved equal-area placement, critical success index and detection. Allow at most 3 additional false echoes per 1,000 measured clear cells. The fraction of forecast echoes that are false cannot rise.
- Preserve 5 dBZ skill and exact membership and intensity at or above 35 dBZ. Freeze F13–15 entirely. Protect pooled F13–35 skill and CSI. Report F13–23, F24–35, F36–47 and F48–60 separately, including timing and development. Check both the new support region and the existing supported region.
- At one and two hours, compare common initial hits. Allow at most one percentage point more lingering after dissipation or one point less retention of continuing echoes. Require evidence of improved development or clearing beyond a blanket change in coverage. Report entry, exit, changes in separation between retention and lingering, and behavior near the transition to updated fields.
- A gain against r29a alone cannot establish a contribution from physics. Check the matched weather-only and location controls. A private national transition, movement, seam, delivery, fallback and runtime check is also necessary for rollout. A patch replay cannot certify an operational switch.

## Schedule selected by clocks and geography

[Case selection](../scripts/fart_storm/cases.py) uses one launch per date and seven three-hour windows per launch, with 16 radars at least 320 km apart in each window. All 106 national sites appear in each cohort. Missing measurements stay missing, including missing pixels in a partially covered map. Never replace a site or day because of its weather. Measure with the [same site, time and range checks](../scripts/fart_moisture/following_verify.py) as the earlier studies. Count scan requests before availability checks.

| Group | Year | Launches | Integration hours | F13–23 | F24–35 | F36–47 | F48–60 | Total maps |
|---|---|---|---|---|---|---|---|---|
| fit | 2025 | 24 | 1,371 | 1,888 | 2,000 | 2,112 | 2,064 | 8,064 |
| extra | 2024 | 12 | 689 | 960 | 1,008 | 1,008 | 1,056 | 4,032 |
| reserve | 2026 | 30 | 1,734 | 1,872 | 2,256 | 2,880 | 3,072 | 10,080 |

The [reserve](../scripts/fart_storm/reserve.py) uses 630 distinct verification hours. It excludes 3,518 earlier radar verification hours, including [short-range studies](../scripts/fart_storm/earlier.py), and avoids their sites and sites within 320 km for six hours either side. The 30 launches span all months, at least 172 hours apart. Weather systems can still recur across samples. All leads F13 through F60 are represented. The initial geographic selection found too few eligible stations on a proposed window. Feasibility is now checked before the calendar draw. No radar values or quality scores informed the selection.

The [M5 station path](../scripts/fart_storm/station.py) uses the same frozen core and air companions as earlier replays. Only the requested dates change. The additional 30 launches have full air support to F60. The [r29a replay](../scripts/fart_storm/reference.py) uses original patch weather, weather-derived prior and support, 700 mb wind-advected noise, fixed network, random seed and small-echo cleanup. It does not reconstruct every live adjustment or the precise noise field on the entire country. The comparison is against a matched r29a retrospective control.

## Integration and verification

- [National solver](../scripts/fart_storm/physics.py) · National 466,870-column grid at 6 km with 12 terrain-following layers, eight CPU workers. No drawing or radar labels. Save the 80 × 80 native neighborhood before any decimation, with five states h−2 through h+2 per three-hour sequence. Each prediction uses only the states through its own lead. Positive wind components point to increasing column and row. Per-site coordinates use the native stagger relative to the output, including even and odd center positions.
- The 18-second test failed stability before F01 at cell 250320. Discarded. The 12-second trial ran through F06 in 116.86 seconds, with peak rain .915 versus .911 at 9 seconds. The solver checks water closure within .01 mm, finite state and maximum transport Courant number below one every hour. If a launch fails, discard the entire trajectory and restart it at 9 seconds.
- [M5 weather](../scripts/fart_storm/weather.py) · The 3 km baseline inputs remain unchanged. The network receives a separate aligned history. Hide temperature, humidity, wind, motion and shear where a required level lies below the surface. Check geometry, clocks, hashes, pressure inputs and masks independently.
- [Radar](../scripts/fart_storm/radar.py) · The initial M5 decoder import lacked optional netCDF4. No scans from that failed pass entered the experiment. Reuse the existing isolated Level II decoder initialization. Check receipt and individual file digests, actual times and locations. Require separate sealed forecasts before preparing the reserve labels.

## Evidence and locations

Vibe workspace `/home/main/weather-viewer`. For scripts use `python -m scripts.fart_storm.<module> J ...` with the project environment, `WX_PLAINS_DOMAIN=conus`, `WX_PLAINS_EXTENDED=1` and the **60-hour core**. Limit numerical library thread counts to one. Do not run this test against public output directories.

| Machine | J |
|---|---|
| Vibe | `data/performance/fart-moisture-20261227/analysis-20261227` |
| M1 | `/Users/steve/plains-ai/research/fart-moisture-20261227/results/analysis-20261227` |
| M5 | `/Users/steveblum/plains-m5/research/fart-moisture-20261227/results/analysis-20261227` |

Each Mac uses the research project's `.venv/bin/python` and its private FART observation archive. The test resides in `J/storm` with logs under `logs/`, calendars under `rosters/` and separate group folders. Each method is bound to its sources and calendar. Preserve all receipts. The trial does not add a timer, public fields or retention rules.

| Record | SHA-256 |
|---|---|
| Public r29a | `9ef280c7bd81b3769af742d161588aace04a8dd779cb82436a0be9dd7b8f2af2` |
| Generator source | `ca94dad85ab42577a550962c8dd10e12487fa94c7b11b7f4a642aab938938287` |
| [Roster fit](fart-storm-rosters-20261228/fit.json) | `571529bfbbb4899fe9cfc303d056b303b63f72ff802884ec194b4f9d1b710bb3` |
| [Roster extra](fart-storm-rosters-20261228/extra.json) | `37cccd0aa9040e532a9dee7f3864bd8fec10d3e0f2bb8f6ac47b5f68dffd4280` |
| [Roster reserve](fart-storm-rosters-20261228/reserve.json) | `e18c65fbc0541cd3a28a83f05622260c4bf5243058f574aa08854536de168083` |
| Reference station method | `aa1fd2392edfbd82e02b9ec0fbc6dc57d36b33574ac752a44a31dfbc02df5fc3` |
| Reserve station receipt | `40fcc35a3ced34e70deead7968140b6bfe6b6ba7be19adf51525028d08666e12` |

## Initial checks on 27 December

The first national case (486166) reached F58 in 996.4 seconds of integration, 1,051.0 seconds total on the M1. Maximum water residual .000429 mm, maximum Courant number .1125. Output was 126.8 MB for 112 three-hour patches. All masks agreed between native 6 km centers and the matching 3 km points. This tests computational stability. It says nothing about how many storms the network can place.

[Baseline check](../scripts/fart_storm/parity.py) · The 24 reconstructed 2025 issues yielded 8,064 baseline maps. The first-pass control took 20.2 seconds to sample and validate on the M5 after the weather projections. Of those maps, 3,159 were previously computed. All weather inputs, noise and masks matched. Across the shared maps 1,119,110 float values differed at numerical precision with a peak absolute difference of .00003052 dBZ. Exactly zero 5, 20 or 35 dBZ classifications changed. Matched control receipt `623d538ac912b630aeb60aa21fdea773e0ce5ca704b51ad0e771ce1a2ba610c5`. Comparison receipt `55c96e821d8a7bb95c0996923b7435f0f2f832f4ca454ad93ca7d94df7f6e9c3`.

### Network design

[119 forecast features](../scripts/fart_storm/signals.py) at 64 × 64 native 6 km points include the baseline atmosphere and its recent evolution, plus optional FART physics. Traced changes follow the available above-ground winds back one and two hours, stopping at the domain edge. A 17 × 17 native neighborhood brings in wider weather and the 8-cell halo. The forecast supplies 59 weather and clock channels to both versions. The other 60 channels contain the physical state and history. Turning these channels off preserves the network dimensions, initial parameter counts and training schedule. The location control exchanges complete physics vectors at valid points opposite one another across the patch center. It preserves the distribution of each physical field. Missing points stay missing.

[Development network](../scripts/fart_storm/network.py) · 121,640 trainable parameters at width 24. Convolutions at three scales feed a direct occurrence prediction, a weaker category, the probability of a core given an echo and conditional mean intensity with the excess over 20 dBZ capped at 25 dBZ. The model predicts two distributions over prior clear, weak and active conditions plus the chance of a current echo for each prior state. One uses the same location. The other uses the forecast steering flow. The earlier probabilities come from weather alone. The operational model would never know which prior radar event verified. Current P20 is half direct and one quarter from each transition calculation. P5, P20 and P35 are nested by construction.

[Training targets](../scripts/fart_storm/targets.py) · Integrate the overlapping areas of the original 3 km radar pixels on the actual 6 km grid. For coinciding centers, area overlap along either axis is one quarter, one half, one quarter. Area sums for every measured frame and the 5, 20 and 35 dBZ categories must be conserved. A missing observation carries no weight. There is no filter for precipitation potential. Previous radar labels exist for the second and third frames of a triplet only. The motion table uses the same forecast wind in both arms to avoid a change in targets.

### End-to-end checks before choosing a treatment

The first M5-only [sanity check](../scripts/fart_storm/sanity.py) used 334 available training scans, 2,388,641 measured cells, 142,717 cells at 20 dBZ or higher and 80,614 such cells where the old weather envelope forced clear. None was filtered from the training targets. On this one date weather-only training loss fell from .86675 to .76271 and physics loss from .87631 to .76368 over four epochs. The fitted weights were discarded. No claim of skill from these numbers. Evidence in `storm/fit/sanity/486166.json`, receipt `83769b19b109dd11ad20838a924cf2722d43700c4941420a5a694e2fb357e274`.

- Before formal training a transport unit test caught aliasing of one-hour and two-hour mask history at domain boundaries. Preserve each step's availability separately. An OpenCV remap initially rejected 64-bit coordinate arrays promoted by integer archive metadata. Force integer origins and test both 32- and 64-bit cases. Both changes precede the scored examples.
- With a **synthetic uniform signal** over 36 actual development maps, the default [generator conditioning](../scripts/fart_storm/render.py) was unchanged at P20=.10. Raising P20 to .25 yielded 20 dBZ echoes over 18.1% of formerly prohibited pixels. This is a response test only. It shows why calibration against the forecast false coverage allowance matters.
- The [training path](../scripts/fart_storm/fit.py) rejects 2026. Use temporally separated, seasonally interleaved folds of complete 2025 launches, with optional 2024 supplementation. The [inference path](../scripts/fart_storm/predict.py) checks the train and validation days of every weight file. Only final fits covering all 36 training launches can reach the comparison group.
- Occurrence and intensity drive a new local prior, chance, rate and support **before** the unchanged 3 km generator samples the common advected noise. A post-sampling safety blend restores isolated unaffected areas and original strong cores, smoothly limiting newly intensified returns under 35 dBZ. The [product checks](../scripts/fart_storm/product.py) cover every predicted pixel, including outside radar coverage. Actual weak and strong classifications still require separate scoring.

## Verification protocol

[Paired scoring](../scripts/fart_storm/score.py) computes the [existing lifetime tests](../scripts/fart_lifetime/scoring.py) for each candidate against r29a. For a matched three-arm test it also compares the full model against the weather-only and displaced controls. The primary direction is always candidate minus reference. Weekly resampling uses launch times so that all sites and leads from one storm launch remain paired. A transition belongs to the lead where it ends. Fine sub-bands exclude transitions crossing their lower boundary. Measure same-area FSS at 20 dBZ on the smaller shared forecast area per map. Include a missed wet map in the main score even when same-area comparison is unavailable.

[Atmosphere and maps](../scripts/fart_storm/evaluation.py) separate probability quality from generated coverage. The radar-weighted Brier score covers P5, P20 and P35 plus transition probabilities given each previous state at a fixed position and along wind. Smaller is better. The probability histograms store measured area, observed wet area and predicted wet area. Count hits, misses and false alarms separately in the region the r29a weather support prohibited and in the region it allowed. Scene diagnostics use the largest contiguous observed 20 dBZ feature, with 121 grid cells as the split between small and organized echoes.

Independent scoring requires the fixed method, model, map, control, sample and raw radar digests. Write `storm/reserve/locked/receipt.json` with `score --seal` before creating `reserve/labels`. The label command verifies that digest. The score command rechecks the binding and rejects any change to the decision or code. A quick developmental screen can use 500 draws. The reserve always uses 8,000.

### Checkpoint at 23:53 UTC

The M5 completed 22,176 control maps and all their weather histories. M1 native physics and M5 radar processing were still running. The Vibe test command `data/plains/env/bin/python -B -m unittest -q tests/test_plains_{analysis*,lifetime*,moisture*,echo*,storm*}.py` passed 474 tests in 13.94 s. It emitted the existing NumPy ndarray size warning during import. No production library changed. Log in `J/storm/logs/tests-initial.log`.

| Group | 3 km weather receipt | r29a map receipt |
|---|---|---|
| fit | `d76ac3e705c641e8295bac7c5bb761742ca68dfc68fe89337e354c63b7c5ce6f` | `623d538ac912b630aeb60aa21fdea773e0ce5ca704b51ad0e771ce1a2ba610c5` |
| extra | `e2b4e8c48e36ac11af9f8ca79186ab02c71d50c9a6e8c73edd7b3c6322ca8ce4` | `87e3144565d9bbc345ab5b6b81edccc1bd322635667282a8933934a563149a62` |
| reserve | `234567466b4c97ab859133befc0a568fbc51eb9b53250a6ab9bd8e7545247182` | `011f566ba586e743c3936c9954b301cae1c786465244449544d67b00813d9389` |

### Additional archive check before opening 2026 verification

At 23:55 UTC I compared site and time keys against the older `radar_archive` library used in the [generator study](../pipeline/plains/train_refl_gen.py). That code uses 2020–24 for training, 2025 for selection, and 2026 for verification. The frozen generator and the parent station release can have seen some 2024 weather during fitting. For this reason 2024 is training only, with network selection on 2025 and the independent comparison on 2026.

Exactly 80 of 10,080 requested comparison site-hours are in the older radar library. This does not establish that those particular scans were selected for the older check. No 2026 radar was used to fit this network. Keep the full 30-launch primary test and also report a [more restrictive subset](fart-storm-rosters-20261228/legacy.json), selected entirely by station coordinates and timestamps. The [metadata reader](../scripts/fart_storm/legacy.py) first stopped at unexpected partial hours. For each HH:40 record it now conservatively includes both bounding hours. Omit the whole three-scan local sequence if any earlier library opportunity lies within six hours and 320 km. This leaves 3,196 triplets and 9,588 requested frames. Apply the identical weights, decision limits and maps. A poor primary result cannot be replaced by the subset. Selection SHA-256 `d0e1bf7e72191af5d8fa977e065f175a37d3f8ac6227c93dc9272d9e464464eb`. Forty targeted tests passed.

### Second arithmetic path and launch sensitivity

[Recount](../scripts/fart_storm/recount.py) runs only when a report already exists. It checks the report SHA-256 and, on the reserve, the forecast lock. It reopens candidate, control and measured arrays directly on the M5. It recomputes the 20 dBZ contingency tables and timing from individual cells. An integer summed-area table and float64 division provide an independent calculation of 33 km FSS. Include a box only if its center is measured and at least 109 of 121 pixels are measured. The permitted absolute difference is 0.0000002 for FSS, 1e−12 for the other rates, and zero for counts. Report the gain after leaving out each launch in turn as an influence diagnostic. Keep all launches for the decision. Added tests for asymmetric edge windows, missed radar, timing, deliberate count corruption and launch influence. At 00:03 UTC 43 targeted tests passed and all 25 study modules on M5 matched Vibe.

### Reproducing or resuming the private run

Keep the pinned [calendar files](fart-storm-rosters-20261228/) in `$J/storm/rosters`. Use the [earlier replay drivers](fart-moist-precursor-20261227.md) and matching private core and air weights. The 2024 and 2025 launches reuse those drivers. The 2026 station launches use `station` on M5 with the same configuration and also supply the matching driver archives to the M1 for its assigned dates. Keep their checksums intact. On M5 include the isolated radar reader in `PYTHONPATH`. On the M5, from the experiment project root use the following shell variables.

```bash
P=.venv/bin/python
J=results/analysis-20261227
export WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$J/modules:results/lifetime/national/modules:."
```

These are **individual commands for a fresh experiment**. Group `$G` is one of fit, extra, reserve and `$PLAN` is its published digest. Substitute the receipts from each stage. Existing sealed experiments are immutable. The radar collector intentionally refuses to replace a receipt. To resume a partially completed integration run the identical command against its existing experiment directory.

```bash
# M5, only once on the new station dates
"$P" -B -m scripts.fart_storm.station "$J" reserve --plan "$RESERVE_PLAN"

# M5, simple serial command for a complete group
"$P" -B -m scripts.fart_storm.physics "$J" "$G" --plan "$PLAN"

# M5, each group
"$P" -B -m scripts.fart_storm.weather "$J" "$G" --plan "$PLAN"
"$P" -B -m scripts.fart_storm.reference "$J" "$G" --plan "$PLAN" --weather "$WEATHER"
"$P" -B -m scripts.fart_storm.radar "$J" "$G" --plan "$PLAN"
# M5, 2025 control check
"$P" -B -m scripts.fart_storm.parity "$J" --plan "$FIT_PLAN" --control "$FIT_CONTROL"
```

Keep `storm/$G/physics` on the M5 with the method, per-issue JSON and NPZ files and final receipt. The examples are built from the two **training** groups only. The list in `$ISSUES` is a space-separated set of completed launch times in integer hours since the Unix epoch. The order for a limited pilot comes from `cases.launches`. Verify the group once all issues are present.

```bash
# M5 on fit and extra only
"$P" -B -m scripts.fart_storm.radar "$J" "$G" --plan "$PLAN" --labels "$TRUTH"
"$P" -B -m scripts.fart_storm.dataset "$J" "$G" --plan "$PLAN" --labels "$LABELS" --issues $ISSUES
"$P" -B -m scripts.fart_storm.dataset "$J" "$G" --plan "$PLAN" --labels "$LABELS" --seal --weather "$WEATHER" --physics "$PHYSICS"
```

Check all digests against the named receipts before continuing. Results belong to this version of the software and these labels. A new weather calendar or newly trained network needs its own experiment and independent decision.

### M5 assignment, 00:11 UTC on 28 December

At 00:13 UTC the owner clarified that the M5 should lead this training run, with the M1 available to help. Use both CPUs for different historical launch dates. Keep all neural training on the M5. The M1 remains the planned host for day-to-day physics if the component qualifies. No change to public r29a, the operational hosts or unrelated training schedules. The M5 CPU uses the same 8-thread solver per launch. The GPU uses Metal for training and generating trial maps.

The [subset runner](../scripts/fart_storm/portion.py) applies the original `physics.process` to separate one-based positions of the original fixed launch order. Use disjoint groups. The first worker creates the group method with `physics --limit N`. Once the method exists a second worker can use `portion` on the remaining positions. Each subset has a separate provenance record. Once the files are complete, rerun the ordinary `physics` command with no limit to check every issue and create the only group receipt. A partial experiment cannot replace that receipt. The original three M1 runs were kept separate from the M5 timing check. The test scripts remain private to the replay tree.

### Fitting measurements collected at 00:14 UTC

The 2025 roster returned 7,888 of 8,064 scans on the M5. It covers all 24 launch dates, 106 radars and all 48 requested forecast leads. The per-launch count was 317 to 336 with a median of 330. F13–23 yielded 1,850 of 1,888. F24–35 yielded 1,950 of 2,000. F36–47 yielded 2,066 of 2,112. F48–60 yielded 2,022 of 2,064. Leave missing scans and pixels unscored. Inventory `cf287f8cfa42ad9188a316384c07a06bfd54afd44f4f94718ed8866c4730cd38`, labels `b51c8e8fa53e8899ab9ea8239ba5643090db1e3837a1308cb968d01d2a0b92d4`. No 2026 labels opened. All 480 local checks and 39 M5 network tests passed. Vibe emitted the previously noted NumPy import warning in the combined suite. Isolated imports of the scoring module on Vibe and M5 both succeeded without the warning.

### Three-date integration check · 00:17 UTC

The first three complete 2025 launches had 993 measured frames and 7,101,863 measured grid cells, of which 358,754 were at or above 20 dBZ. The M5 trained one pair of networks per omitted launch. Using seed 38, it made seven passes through each two-launch set and averaged probabilities at epochs 2, 4 and 7. One date observed for evaluation is completely absent from the two training dates in the corresponding fold. The M5 trained all six weights in 23.3 seconds of fitting. This is a wiring check on **three** weather systems, unfit for choosing a release.

| Pilot setting | Earlier FSS change | F36–60 FSS | Late hits added / removed | Change in false cells per 1,000 clear |
|---|---|---|---|---|
| r29a | 0 | .11115 | 0 / 0 | 0 |
| Default physical network and generator conditioning | +.02411 | .06883 | 42 / 3,413 | −3.078 |
| Weather-only network, same settings | +.01640 | .07691 | 560 / 3,093 | −1.867 |
| Displaced physics, same settings | +.02321 | .06884 | 29 / 3,388 | −3.144 |
| Growth only | +.02414 | .11005 | 39 / 0 | +.763 |
| Decay only | +.00001 | .06944 | 1 / 3,412 | −3.840 |
| Growth without a trend term | +.02414 | .11012 | 36 / 0 | +.720 |
| Milder decay with lower initiation threshold | +.02634 | .11023 | 139 / 6 | +1.294 |

Reject the default decay behavior in this pilot. It accounts for most of the late loss. Avoid interpreting small P20 by itself as evidence that an existing echo is dying. In the case with growth alone only 39 of 2,998 added late echo cells were correct. The potential to activate a new area through the generator passed the synthetic check, but none of these settings produced new late hits in formerly prohibited regions on these three dates. The default late Brier errors were .04825 with only weather, .04880 with physics, and .04882 after moving the physics. The two controls and the early gains give no reason to promote the new component. Keep the planned larger folds, inspect probability calibration conditional on existing echoes, and repeat with better protection for real rain. The second recount exactly matched the 20 dBZ counts. Its FSS agreed within .000000001. The leave-one-out late changes were all negative.

| Artifact | SHA-256 |
|---|---|
| M5 pilot03 training | `67c1a57b39b9990c470dd1be34c7898b043b01b0bb6cdb3c0e3052fe5be8140e` |
| Out-of-fold probabilities | `0dea5414888f6a19f95b64302ce0fd0be9e96d6776359917c5ca32192e97bc6b` |
| first03 report | `43d1e3d812ce828b7b5000878e12be546da079d2d7b52df299fb3ea5c597a01a` |
| first03 recount | `2c69c7d0e39ef247fbf9f51bc4643f2878b6603705aa3f4a703fdfe33f797490` |
| separate03 (four isolated changes) | `0cd1073bb34e364e8ea5889a192931c1f46f16b62860af50331da86a7e105a6c` |

The detailed records are in `J/storm/training/pilot03`, `J/storm/designs` and `J/storm/fit/products/{first03,separate03}/verification`. The smaller screen uses 500 draws. Both checks use only 2025.

### Matched M5 versus M1 check · 00:19 UTC

The M5 replayed the exact first F58 integration (486166) in isolation with respect to other physics runs, while radar work and the short training trial continued. It took 579.0 seconds in the solver and 612.07 seconds including input projection and writing. The same job on M1 took 996.4 and 1,050.97 seconds. This gives a 1.72× speedup in elapsed time for one run under the observed loads. All 11 stored arrays including **82,432,000 native physics values** and all diagnostics matched exactly. The two NPZ files have the same SHA-256. Evidence on both Vibe and M5 in `J/storm/checks/compare6.py` and `J/storm/checks/m5-6km/comparison.json`, result `65edf244f0f77c3c110d71ba79d0cf159afce8167a53be7fa0f6d0be27ad45f8`. Use the M1 copy for this case, counted once. M5 is working on the odd and even positions 11–24 of the fit roster in parallel. M1 covers the first ten.

[Development diagnostic](../scripts/fart_storm/diagnose.py) separates forecasts by existing support and measures how often higher estimated probability ranks an actual echo above a clear cell. In the three-date F36–60 pilot, the aligned mean P20 on 53,495 originally forecast 20 dBZ cells was 8.10% versus an observed rate of 15.60%. Its binned ranking score there was .406 (random ordering .5). On 3,663,232 blocked pixels this was .541, and P5 ranked slightly better at .595. Among previously correct wet forecasts, the tendency signal ranked continuation at .560. These are preliminary descriptive checks. No post-hoc indicator from later radar is supplied to the network. Diagnostic SHA-256 `60be4ca264f068953f7035422a197ac17ccd81398462b80f7c9b1618e08da546`. Continue checking these signals on complete 2025 dates.

### Limiting the influence of uncertain growth and decay

At 00:24 UTC, compared the initial adjustments with a conditional wet forecast on the same 993 frames. Wet forcing still enters before sampling. It uses predicted wet probability and conditional intensity to raise the local prior, chance, rate and support. The additional member may contribute only a portion of its increase in linear reflectivity Z, weighted by P20 and the strength of the activation. Permit a withdrawal only when both the local and along-wind heads give low conditional survival and P5 is also low. Even if that member goes completely clear it can remove at most 43% of the original Z, about 2.44 dBZ before the display floor. F13–15 and existing ≥35 dBZ cores remain protected. The original formula is still available when `power = 0`. On the replay its outputs matched all 16,515,072 original pixel values.

| power03 setting | F36–60 ΔFSS | Δ false/1,000 | False share change (points) | New 20 dBZ hits / false on blocked cells |
|---|---|---|---|---|
| Guarded, initial cutoffs | −.00162 | +.236 | +.40 | 0 / 0 |
| Joint growth and decay | +.00872 | +3.433 | +1.77 | 797 / 8,932 |
| Joint without decay | +.00907 | +3.448 | +1.74 | 797 / 8,932 |
| Broader growth | +.01895 | +7.709 | +3.14 | 1,955 / 24,917 |

**Reject all four on these dates.** Opening blocked cells is possible but the spatial selectivity is inadequate. The wider setting's equal-area gain was only .00080. The report is `27b6ed03258157f395edde8313db48e9064285f120f4315146a7b6d20e3f4f58`. Use the original `pilot03` weights and saved out-of-fold predictions (original code at `243615a`). The new pilot-only `--positions` option allows development checks on dates as the different processors finish. It cannot alter final fits. Use positions 1–4 and 11–12 for six launches, 1–6 and 11–16 for twelve. Network, labels and input fields are unchanged. The 486 combined Vibe tests and 45 tests of the new code on M5 passed. The previously described import warning appeared in the larger Vibe suite.

### How to inspect all three hours without cherry-picking a storm

The [illustration selector](../scripts/fart_storm/evidence.py) is fixed before the 2026 verification. It requires the completed report and matching independent recount. Use all late three-hour windows starting at F36 or later with at least 4,000 measured cells per hour. Classify a window as active when the three frames total 121 or more measured 20 dBZ echo cells and both scores are defined. Sort by the change in 33 km FSS over those three frames and then by launch, lead and site. Display the lower median, highest and lowest changes. Also show the largest increase in falsely wet cells among windows with no measured 20 dBZ echo, if positive. The illustrated windows do not determine the decision.

The [offline report](../scripts/fart_storm/review.py) uses the viewer's discrete reflectivity palette. Gray means no radar measurement on all three panels. Both algorithms are shown only where they can be checked. Use the arrow keys or forecast-hour buttons. The hit and miss display tests 20 dBZ. Its error counts are per cell. The FSS difference above the maps is for the entire illustrated three-hour sequence. Generated HTML makes no network requests and has no connection to the public viewer.

Run the first two commands on the M5 after the full score, then copy the hash-checked report, recount and both examples files to the matching Vibe experiment folder. Create the local viewer there. The first three-date offline example in `storm/fit/products/first03/verification/review.html` shows the original failed settings. Chrome exercised 27 combinations of case, time and presentation mode. The viewer was checked at desktop and phone sizes. The M5 and Vibe suites passed 47 and 488 checks respectively. The Vibe suite emitted the same NumPy import warning as before.

```bash
"$P" -B -m scripts.fart_storm.recount "$J" "$G" "$NAME" --report "$REPORT"
"$P" -B -m scripts.fart_storm.evidence "$J" "$G" "$NAME" --report "$REPORT"
# On Vibe use data/plains/env/bin/python and the Vibe path for J
"$P" -B -m scripts.fart_storm.review "$J/storm/$G/products/$NAME/verification" --examples "$EXAMPLES"
```

### Six-date development · 00:43 UTC

The M5 trained both networks with seeds 38 and 219, three excluded groups of two launches, 24 channels and dropout .08. Each launch used forecasts from training that excluded that launch. There were 1,968 observed frames, 14,075,864 measured cells and 752,037 echoes ≥20 dBZ. These are correlated cells on just six dates. F36–60 had 1,128 frames. The remaining 2025 dates and all 2026 outcomes stayed out of this development screen.

| Candidate using the same 6 launches | ΔFSS F36–60 | ΔFSS equal area | Δ false per 1,000 | Δ false share, points | Δ lingering 1h / 2h, points |
|---|---|---|---|---|---|
| Original direct conditioning | −.00152 | −.00072 | −.488 | −.354 | −.89 / −3.60 |
| Guarded, initial cutoffs | +.00467 | −.00038 | +.764 | −.024 | +.36 / +.74 |
| Joint, epochs 4, 7, 10 | +.01918 | −.00098 | +5.223 | +1.022 | +1.60 / +2.09 |
| Joint without decay | +.01948 | −.00089 | +5.291 | +1.034 | +1.61 / +2.08 |
| Broad growth | +.02919 | −.00063 | +7.829 | +1.305 | +1.78 / +2.31 |
| Joint, epochs 2, 4 | +.01517 | −.00269 | +4.185 | +.895 | +1.86 / +1.86 |

**Reject all six in this screen.** For joint at epochs 4, 7 and 10, late FSS rose .10264 → .12182 with gains on five dates. Controls scored .11529 with weather alone and .12486 after moving the physics fields. False coverage rose 1.880, 9.090, 3.369 and 6.935 per 1,000 in F13–23, F24–35, F36–47 and F48–60. The counts and late FSS were checked by an independent implementation. With epochs 2 and 4, the held-out late probability error improved from .048537 to .048275, but weather alone scored .048105 (lower is better). With the same conditioning, FSS remained below both controls. There is no demonstrated benefit from aligned physics on this calendar.

P20 ranked late wet cells in the originally blocked region with binned AUC .680 for the later mixture and .670 for the earlier one. In contrast, on existing wet forecasts the earlier mixture had AUC .517. The high-probability group on already supported areas included many false echoes. A pre-sampling check will attenuate the growth term continuously by the original weather support. Compare with no attenuation under the current and narrower confidence settings. Check whether any improvement persists on more days. This check does not use the drawn returns as an input.

| Development artifact | SHA-256 |
|---|---|
| pilot06 weights receipt | `9e8e4932e77d3374653e31c92106663c9109520f70599f228e69c01e542c4700` |
| joint06 complete score | `843928837a2b25118b9391edeb1f4f49f3eb4d16bc8b56f1a6dd6897bc0e8672` |
| joint06 recount | `6fb490a83cf70304fb875de0a362d6c2ad7ad8e9abf5de8f3dfa6b75c9e31290` |
| rule06 four supplementary settings | `5ec0c2601b213859bd23e46c167beb62207097433bdd673d26edebac6915d7f1` |
| early06 complete score | `61856317570e607076383a6010ebbef480dc8a7737ef2ad0c1f3e63ded6c6a7a` |
| early06 diagnosis | `c8e7bc7f8663633a353acb80e8cdd633b30f53bbbb8581a95951399322f98402` |

### Separating missed rain from growth over existing support · 00:46 UTC

In `gate06` each pair uses the same M5 weights, epochs 4, 7 and 10 and same seed field. The new option multiplies positive forcing by 1 − w × S, where S is continuous weather support from the original r29a channel calculation. It changes the candidate before sampling. Decay is unaffected. Narrower settings use rise .13, span .10, weak contribution .075 and no trend. A repeat with inhibition disabled matched all 33,030,144 original values exactly.

| Setting | Weight | ΔFSS F36–60 | Δ equal area | Δ false per 1,000 | Δ false share, points | Δ lingering 1h / 2h, points |
|---|---|---|---|---|---|---|
| Joint repeat | 0 | +.01918 | −.00098 | +5.223 | +1.022 | +1.60 / +2.09 |
| Same confidence, inhibit growth | 1 | +.01632 | −.00125 | +4.305 | +.937 | .00 / .00 |
| Narrower | 0 | +.01247 | −.00118 | +2.898 | +.529 | +1.20 / +1.62 |
| Narrower and inhibit growth | 1 | +.01076 | −.00137 | +2.131 | +.325 | −.02 / .00 |

The last setting recovered 2,029 late hits on formerly blocked pixels. It also introduced 15,912 false returns there. It failed equal-area placement, false share and separation between clearing and continuation. This 500-draw six-day screen cannot support a release. Report `ddf0edd375c219c8bc2b134941c59e9b6563ae8beca9bfeef1c79837ee85b748`. Vibe 490 checks passed with the same combined-suite import warning. M5 49 passed.

### Distinguishing local placement from recognition of a rainy day · 00:47 UTC

The [local check](../scripts/fart_storm/spatial.py) compares ≥20 dBZ to <20 dBZ only within the **same scan**, using weighted radar footprints at 6 km, with ties at .001 getting half credit. The statistic is the fraction of wet versus dry pairs ordered correctly. A station surrounded entirely by one class adds no pairs. A second check includes every measured cell and subtracts spatial Brier error from the error of that forecast’s own mean over the measured scene. The mean uses the coverage mask only during verification. Neither result can be used by the forecasting code. A constant forecast for each scan has zero gain, even if it correctly identifies every wet day.

| Six launches, F36–60 | Weather | Aligned | Displaced | Aligned P5 ranking 20 dBZ | Aligned spatial Brier gain |
|---|---|---|---|---|---|
| Epochs 4, 7, 10 | .556 | .562 | .549 | .575 | +.000144 |
| Epochs 2, 4 | .539 | .554 | .545 | .555 | +.000088 |

On pixels previously blocked by r29a, the later mixture ranks within-scan pairs correctly 57.4% of the time. The previous pooled binned value of 68.0% on the same dates also mixes different days and sites and uses a different grid. The local trend term alone yielded .472 across all late pairs. The later mixture improved spatial Brier error over both controls on two of six dates. The early one did so on three. No reliable incremental placement gain yet. Compare the full folds and a loss that emphasizes within-scene differences while retaining absolute calibration. Keep the same matched training procedure for both controls.

Spatial reports for `joint06` and `early06` use SHA-256 `9e4ae5c045f552ae0b54e4e5827b26be130777454685c91dd45939d1671327f0` and `807f27884a8e6a2451d6c14ecfd953d9012bf366e7179b08fc769f4691f4d3eb`. Vibe 493 tests passed including the same import warning, M5 52 passed, 30 module digests matched between Vibe and M5.

### Local placement training, precheck at 00:50 UTC

[Optional placement objective](../scripts/fart_storm/fit.py) · Average the covered fraction, measured wet fraction and forecast probability weighted by coverage over 5 × 5 native cells (30 km). For each scene, subtract the forecast's own covered mean from the local probability. Call this difference d. Let w and z be the pooled covered and wet fractions. Add `10 × sum(w × d² − 2 × z × d) / sum(w)` to the existing proper loss. This is the improvement term of a centered squared error with the constant observation component omitted. Minimize it. A uniform increase has no benefit. The 30 km boxes are a fitting approximation. Scoring still uses 33 km squares at 3 km. Tests include constant forecast changes, disjoint wet halves, unmeasured cells and gradients on both sides of a rain line. The original occurrence, state transition and strength losses remain in place. The M5 fits both versions against the same examples with the same seed sequences. Only the fitting objective changes. Initial Vibe 495 tests passed with the combined-suite warning. M5 54 passed.

Preserve the early tests. To regenerate the baseline pilots through `gate06` with the original training digest use Git `b3da506` and the earlier renderer as indicated by each method. The fit script there has SHA-256 `8f156ade250a188c4c9af7c25c7246541eed82f9e87bed6964894bd1d6a844cb`. After this change the new option defaults to zero for the baseline. The fit and prediction receipts enforce exact source checks. Do not repurpose a pre-change model for future predictions.

Compare the two objectives on development data. Prioritize all 24 withheld 2025 launches with 12 additional 2024 training launches, real wet and clear cases together. Check the 2025-only folds for transfer. Use the 2025 position diagnostic together with late Brier error, fraction skill, false share, stale returns and equal-area placement. The six- and twelve-launch pilots check feasibility and diagnose failure. The full verification still uses the original four arms and just one chosen configuration.

For example, after providing the plan, label, completed examples and model digests from each command, the M5 training and scoring sequence is as follows. `$NAME` is the new immutable design name. `$TAG` is the training identifier. The final comparison requires the actual chosen flags, epochs and receipts recorded below.

```bash
"$P" -B -m scripts.fart_storm.fit "$J" "$TAG" --plan "$FIT_PLAN" --labels "$FIT_LABELS" \
  --sealed "$FIT_EXAMPLES" --extra "$EXTRA_PLAN" "$EXTRA_LABELS" "$EXTRA_EXAMPLES" \
  --epochs 2 4 7 10 --seeds 38 219 --folds 3 --spatial-weight "$WEIGHT"
# Omit --extra for 2025-only folds. Use a new tag with --final for all 36 launches.
"$P" -B -m scripts.fart_storm.predict "$J" fit --plan "$FIT_PLAN" --tag "$TAG" \
  --models "$MODELS" --epochs 4 7 10
# For reserve, provide the group weather and physics digests and use the final weights.
"$P" -B -m scripts.fart_storm.product "$J" "$G" "$NAME" --design "$DESIGN"
# Development score with known training labels
"$P" -B -m scripts.fart_storm.score "$J" fit "$NAME" --design "$DESIGN" --maps "$MAPS" \
  --truth "$TRUTH" --labels "$FIT_LABELS" --workers 3
"$P" -B -m scripts.fart_storm.spatial "$J" "$NAME" --report "$REPORT"
```

### Early stop for the extra placement loss · 00:54 UTC

On the same six launches the 10× auxiliary loss increased the fraction of correctly ranked wet–dry pairs in each scan from .562 to .565, but decreased the late spatial Brier gain from .000144 to .000102. The physical probabilities beat both controls on that local gain on only one of six dates. The late probability error rose from .048537 to .049013. Weather alone scored .048400. Epochs, seeds, folds and forecast data were held fixed.

| Placement-weighted trial | Late ΔFSS | Δ equal area | Δ false per 1,000 | Δ false share, points | Δ retention 1h, points |
|---|---|---|---|---|---|
| Original joint | +.02812 | −.00059 | +8.111 | +1.446 | +.82 |
| Narrower and inhibit | +.01784 | −.00033 | +4.114 | +.642 | −.07 |
| Stronger clearing | +.01549 | −.00001 | +3.640 | +.623 | −1.32 |
| Stronger clearing plus local peaks | +.01571 | −.00019 | +3.727 | +.650 | −1.35 |

The last two settings use a cut of .10 and fade .80 in place of .055 and .33, keeping the linear power cap. The last uses inhibition .80 and local margin .45. These trials removed too many returns that should continue. Stop this objective. Do not continue it to the entire calendar. The owner approved stopping early if the results remain poor. M5 `local06` model receipt `74d2e84fa2bac55631c88521ad3c9d7268a8a2fb2cc0d9dbd4e97e28ab7d85bf`, `location06` report `00c27d5e3f521fce8f794575373bd747ca39727e213964cac35bc156523b210e`, spatial report `41a29cc96328475e65168bea770f085c621145041be518c55355da66998da10a`. The separate 2026 measurements are still unused.

### Smaller network and early-stop checkpoint · 00:56 UTC

Reduced width from 24 to 8, with dropout raised from .08 to .20. No added spatial loss. This used the same two seeds, three folds and epochs 4, 7 and 10. Late Brier error was .048720 with aligned physics, .048851 with only weather and .048722 with displaced physics. Within-scan location fell to .541 with physics, versus .559 using only weather. The smaller network's original joint recipe scored +.01365 late FSS but added 3.688 false per 1,000 and lost .00157 equal-area skill. Narrowing and inhibiting growth reduced that to .509 additional false, but gained only .00191 in FSS with −.00023 equal-area change. With stronger clearing the changes were +.00135, +.454 false and −.00040 equal area. Stronger clearing plus the local margin gave +.00145, +.492 and −.00043. All four raised the false share. **Stop the smaller variant too.** Training receipt `a3199f9c186a53f8baf4239169da6e8448c1ebbd7232caeff1e49eadfb172692`, `compact06` report `4e503b6a77b4ac1a2c359d7e3afb7fc6bb6a52cb2d1c403c1a50481059357c88`, spatial report `d52f5ba55de6377f90184f1452647752c86153012a8d1070f1e9e9682425fa5e`.

The owner approved stopping early if the network is unpromising. Finish the 12 already running development dates on the two Macs. Pause further integrations. Do not start reserve radar retrieval or reserve fitting. Preserve the 2024 radar inventory already under way. Keep Vibe publishing and the normal training services running.

**Decision before fitting the 12-day pilot**. Give the best six-date setting inside the false-coverage budget one larger matched test. Use `pilot12`, width 24, dropout .08, three interleaved folds, seeds 38 and 219, ten epochs, mean forecasts from epochs 4, 7 and 10. Test `check12` with the exact `gate06/combined` recipe. Use the same recipe for aligned, weather-only and displaced. Compare them against the unchanged r29a replay. Split the 2025 roster into the original pilot positions 1–4 and 11–12 and additional positions 5–6 and 13–16. Report the additional launches separately as a diagnostic. All 12 count in the development decision. They are cross-validated development dates and six have already informed this choice.

Proceed to more processing only if the 12 dates show credible evidence for the mechanism. Require at least .010 F36–60 FSS improvement at 20 dBZ, positive equal-area improvement, no increase in false share, at most 3 extra false per 1,000 clear, and aligned FSS above both controls. Check development, continuation and the earlier protection tests as before. If these basic signals fail, close this trial, keep the 2026 verification unused and document the specific failure. There is no release option from these pilots alone. The original independent decision still applies to any later release.

### Checkpoint evidence · 00:59 UTC

The original 2024 radar request completed. It returned 3,955 of 4,032 scheduled scans, across all 106 sites, all 12 dates and all 48 leads. F13–23 had 943 of 960, F24–35 had 980 of 1,008, F36–47 had 983 of 1,008 and F48–60 had 1,049 of 1,056. Inventory `52f104f9cb9e74a74df0a713335b03ec905904fbf99862c3a7cad0865e871d12`. None of these scans enter the 12-date pilot. The 2024 label conversion and integrations are on hold.

The offline viewer now shows the launch count and equal-area scores, plus an expandable table with each day's hit and false counts, late score change and the overall gain after removing that launch. It checks the day list against the independent recount. The updated three-launch test exercised 27 map choices, daily table expansion and phone and desktop widths. The new day grouping script on Vibe, `J/storm/checks/check_12day.py`, calls `score.join` and `evaluation.decision` on already scored per-launch count files. It verified that grouping all six `joint06` dates reproduced the original late statistics and intervals for all three arms. Checksum of the resulting `day-check.json` is `bddf6ded0d9e1d657f8bded8ac34eff395a1a37f27c9707f3bb27cfac7dbddd3`. This script is only for diagnosing the first six and additional six launches. The test against r29a still uses all 12.

### The 12 physics launches · 01:06 UTC

After the required launch files passed their checksum and clock checks, the three one-off CPU workers were interrupted during preparation of their **next** unused dates. The final `KeyboardInterrupt` entries in `native-fit`, `m5-fit-odd` and `m5-fit-even` are intentional. Checked there were no unfinished physics files or active workers. No scheduled service was changed. The original group commands can resume by checking the existing files. There is no complete 24-launch receipt. Do not use a pilot digest in its place.

Vibe, M5 and M1 generated the same independent inventory hash `e2aed64a474415d7edf77f5dddcb1b84aed8f0b607cef2cc87054c6467128da5` from the original method, launch metadata, per-file digests and worker assignments. See Vibe `J/storm/checks/physics-check12.json`. The 12 archives total 1,333,446,460 bytes. All used the 12-second step. Maximum recorded Courant number .19235 and water closure error .000475 mm. The M1 did 338 forecast hours in six launches and the M5 342 hours in six. Median total time was 1,026.24 s on M1 and 856.90 s on M5 with two such solvers running on M5. These cases differ. Use the earlier same-input run for a controlled timing comparison.

| Calendar position | Launch UTC in 2025 | Worker | Last lead | Radar scans | Omitted fold |
|---|---|---|---|---|---|
| 1 | Jun 17 22Z | M1 | 58 | 334 | 2 |
| 2 | Sep 03 02Z | M1 | 58 | 326 | 2 |
| 3 | Mar 17 22Z | M1 | 56 | 333 | 0 |
| 4 | Jan 17 02Z | M1 | 59 | 325 | 1 |
| 5 | May 17 22Z | M1 | 53 | 334 | 1 |
| 6 | Aug 17 22Z | M1 | 54 | 321 | 1 |
| 11 | Sep 17 02Z | M5 | 60 | 320 | 0 |
| 12 | Jul 03 22Z | M5 | 56 | 330 | 0 |
| 13 | Dec 03 06Z | M5 | 52 | 322 | 2 |
| 14 | Feb 17 22Z | M5 | 57 | 330 | 2 |
| 15 | Jan 03 18Z | M5 | 60 | 336 | 0 |
| 16 | Oct 17 18Z | M5 | 57 | 327 | 1 |

Each solver ran only to the last requested lead for that launch. The labels contain 3,938 scans, 28,165,422 measured 3 km cells and 1,605,031 returns ≥20 dBZ. Forecasts from each fold exclude the four listed launches with that fold number. The earlier six-date networks were never used to predict the 12-date assessment. Run from the M5 experiment root with new unused tags if repeating the procedure. Keep the archived tags intact.

```bash
"$P" -B -m scripts.fart_storm.fit "$J" pilot12 --plan "$FIT_PLAN" --labels "$FIT_LABELS" \
  --limit 12 --positions 1 2 3 4 5 6 11 12 13 14 15 16 \
  --folds 3 --seeds 38 219 --epochs 2 4 7 10
"$P" -B -m scripts.fart_storm.predict "$J" fit --plan "$FIT_PLAN" \
  --tag pilot12 --models "$MODELS" --epochs 4 7 10
```

The 12-date score follows the exact product, score, independent count and viewing commands above. The local index of receipt digests and designs on Vibe at `J/storm/research-digests.json` covers the private experiment only.

## Decision at 01:11 UTC · Stop early and keep r29a

[Machine-readable results](fart-storm-check12-20261228.json) · [Stopping decision made before this run](#smaller-network-and-early-stop-checkpoint--0056-utc) · Private 2025 development data. The 2026 reserve remains unused. No production forecast, station weight, app code, promotion, scheduler, power setting or daily learning change resulted from this trial.

**The additional coverage found real echoes, but did not establish better location at the same coverage.** The primary F36–60 score improved on all 12 dates. Every date also produced more false alarms. Among 2,117 late scans at 106 sites there were 15,141,945 measured 3 km cells and 861,434 radar returns at or above 20 dBZ. The number of forecast echo cells rose from 231,165 to 330,914. That added 15,648 net correct cells and 84,101 net false cells. These counts can include the same location on different scans. They are not counts of storms.

| F36–60 comparison, 20 dBZ | r29a replay | With 6 km physics | Paired change and 95% interval |
|---|---|---|---|
| 33 km fractions skill score | .11766 | .15075 | +.03309 [.02024, .04778] |
| Same-area FSS on 315 shared scans | .23235 | .23033 | −.00201 [−.01029, .00242] |
| Critical success index | .03752 | .04851 | +.01099 [.00662, .01589] |
| Detection | 4.59% | 6.40% | +1.82 points [1.04, 2.74] |
| False coverage per 1,000 measured clear cells | 13.421 | 19.310 | **+5.889** [2.992, 8.943] |
| Fraction of forecast echoes that were false | 82.91% | 83.33% | +.424 points [−2.04, 2.82] |

Use the owner's limit of **+3** on the paired point estimate. Do not interpret the uncertain same-area and false-share changes as established differences. Both point estimates went in the wrong direction. Equal-area placement takes the strongest 230,971 forecast cells per method across shared scans. The main score includes scans where only one forecast had echoes. Omitting a launch at a time left a full-area gain of +.02921 to +.03555. The second calculation matched the exact cell counts and the two FSS values to within .000000002. The evidence comes from 12 launch weeks and 8,000 paired resamples. The first six dates informed design choices. This comparison can reject a version but cannot qualify a release.

| Leads | Scans | r29a FSS | Trial FSS | Δ false per 1,000 clear | Δ false share in percentage points |
|---|---|---|---|---|---|
| F13–23 | 941 | .10465 | .11080 | +.831 | +.707 |
| F24–35 | 880 | .18698 | .21785 | +8.178 | +7.483 |
| F36–47 | 1,037 | .11714 | .14521 | +3.753 | −.779 |
| F48–60 | 1,080 | .11809 | .15510 | +7.965 | +2.378 |

F13–15 was unchanged over 204 measured frames. Every original core ≥35 dBZ retained both its membership and intensity, including off radar. Late 5 dBZ FSS increased from .16008 to .24168. F13–35 FSS and CSI passed their non-decrease checks. With both methods initially correct, one-hour lingering was 40.145% → 40.179% and retention 42.562% → 42.575%. At two hours lingering went from 28.636% to 28.829% and retention stayed at 30.920%. Neither hard timing tolerance failed. The difference between retaining continuing echoes and leaving stale ones fell at both intervals. This failed the clearing discrimination check despite better entry and exit CSI. The four failed tests were same-area placement, false share, false coverage and separation of continuing from clearing echoes.

### What did the physical positions contribute?

The weather-only control achieved late FSS .13695 with +4.031 extra false per 1,000. The displaced-physics control achieved .15038 with +5.695. Correctly aligned physics beat the weather-only control by .01380 [.00438, .02423], but aligned minus displaced was just .00037 [−.00426, .00437]. Retaining physical information elsewhere in the same patch is a test of spatial dependence. It does not rule out broad regional information. There is no credible evidence of incremental fine-scale placement from the alignment.

For the training curves, the physical network had higher average late Brier error than weather alone at each individual saved epoch. After averaging probabilities across two seeds and three checkpoints and weighting measured cells, late Brier errors were .053317 aligned, .053366 weather-only and .053366 displaced. The paired differences both include zero. Within the same radar scan the probabilities ranked wet and dry pairs correctly .576, .575 and .574 of the time respectively. Aligned spatial Brier gain exceeded both controls on only three dates.

Using the new fold predictions on the six earlier dates yielded +.03553 late FSS, −.00382 equal area and +6.479 false per 1,000. On the six additional dates, 1,970 scans including 989 late, the corresponding changes were +.03151, −.00063 and +5.208. The second group independently exhibits the same coverage problem in this development fit. No extra thresholds or selected subsets were used to reverse the decision.

### What is worth keeping?

| Radar observations after forecasting | F36–60 scans | Net extra correct cells | Net extra false cells |
|---|---|---|---|
| Largest contiguous 20 dBZ echo ≥121 cells | 547 | +14,720 | +37,288 |
| Only smaller echoes | 1,223 | +928 | +41,595 |
| No 20 dBZ echo | 347 | 0 | +5,218 |

94.1% of the added correct cells came from the large-echo scenes. Small and quiet scenes account for 55.7% of the added false cells. The regions where the baseline prevented all echoes accounted for 11,411 additional correct cells and 74,061 false cells. The remaining regions contributed another 4,237 correct and 10,040 false. **Treat all these partitions as diagnoses.** Only later radar establishes the actual size class. No observed future size, verification mask or prior observed label may be fed to a forecast.

If research resumes, first test whether same-launch observations, FART weather and physics can predict organized echo coverage on dates excluded from fitting. Compare with a weather-only and a displaced-physics control. Check the discrimination and calibration of that signal before drawing any new echoes. Keep the original generation thresholds and this experiment frozen. Avoid spending the unused radar test on more tuning of power, fade, network width or the same centered objective. Continue to treat direct reflectivity as an echo target. It does not certify precipitation at the surface. This experiment did not compare against HRRR.

### Evidence, recovery and public checks

- On Vibe, open `J/storm/fit/products/check12/verification/review.html` locally. Chrome exercised 36 combinations across four examples, three hours and three display modes. The launch table expands at desktop and phone widths. The examples include the median, largest gain, largest loss and greatest increase in false returns in quiet weather. Among 702 complete triplets, 341 met the active example rule and 70 the quiet rule. The median active example had zero change. The illustrated gray regions mask missing measurements in all panels.
- In the same folder see `report.json`, `recount.json`, `spatial.json`, `day-check.json`, `examples.json`, `examples.npz` and the per-day score components. On M5 the weights, fitting curves and forecasts are under `J/storm/training/pilot12`. The design is `J/storm/designs/check12.json` on Vibe and M5. Each of 12 fitted models had eight training and four excluded dates. A separate check confirmed disjoint date sets, paired frame counts and the same assignment for both seeds and both versions. Model fitting took 211.6 s total, prediction about 20 s and drawing the three new arms 44.8 s on M5.
- CPU workers and one-off training are stopped. The M5 study directory is about 31 GiB. Vibe and M1 each have about 1.3 GiB of private study files, including the 12 reusable physics archives. No orphan temporary projections remained. No 2024 label preparation, new reserve radar collection, 2026 score, daily installation or automatic restart was started. At closure the 496 combined Vibe tests and 55 M5 tests passed. The combined suite on Vibe still emitted the previously recorded NumPy import warning. All 30 Python modules matched Vibe on the M5.
- The mounted r29a manifest verified on Vibe with 240 files and 15 companions. At 01:09 UTC the public server published the 00Z run through F84 in 3,166.3 s and retired the old 18Z run. The HTTPS API confirmed six completed runs, 85 forecast times in 00Z and all 61 composite reflectivity times F00–60. No experimental fields were served.

| Record | SHA-256 |
|---|---|
| pilot12 models | `350d8bec62ff481d003c37db58b339b0bc622c1661040e20ff2bc4e3b30e9a14` |
| Held-out 2025 predictions | `88d7bccb3b69b73025fcd20077c8b80d8e0576f78d7b4bbc4ec2ec88c3031f6b` |
| check12 design | `34de2214335541f7fbf207e442da5790cf63b12880a0db6d1b198ab41d944b4c` |
| check12 maps | `a2e62aefa0084bd10991a22550b4de2dee145c719884e88bf0cd74b2fe3c0efa` |
| Measured radar comparison | `780e4aa296fb22c743522953a818457add354231c3596fb2ea80a2d20c64fab4` |
| Independent recount | `de28893468bd0c87aff89204f66efd400c93c02edeabf77d64575d954ff5e332` |
| Local placement | `ece28b184929bd4fca740814a17a05979c377eca8dfbb2932d7a5f5a3273330f` |
| First and additional groups | `ed6e84d221487dc4b39d5ca034d151c2c1554341c1aff47052787371d7085b94` |
| Example selection | `ab76e6f39a53abb0642cd934449eb173975a6c4bb4d91be0c2b08193dfa835af` |
| Offline review HTML | `08cc78718e77c8bf381c04b4e10f9335487d183b5c83df5dcb5c69d67a866786` |
