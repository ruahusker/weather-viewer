# One forecast with three lead ranges

**Private development protocol, 28 December 2026, 02:31 UTC.** [Code](../scripts/fart_unified/). The public release stays at **r29a**. The 2026 reserve remains closed. No public scheduler changes.

## What we want to learn

Would a shared description of the atmosphere with specialized short, middle and late guidance find more of the observed storms at the right time and location? The [placement study](fart-placement-protocol-20261228.md) found many completely empty forecasts. A time or motion correction alone could not recover those misses. Test whether the model can tell an area about to develop echoes apart from one that looks similar but stays quiet. Learn where existing precipitation is likely to dissipate as well. Resist the temptation to add realistic-looking random cells where confidence is low.

- Short range, around F01–06. Track existing storms, their growth and weakening. Keep F00 as the direct observation.
- Middle range, around F06–18. Identify fresh development, persistence and clearing.
- Longer range, around F18–60. Estimate timing, intensity and fractional coverage over an area before drawing a particular echo pattern. A high storm probability for an area does not justify confidence in an individual cell at F48.
- Train the parts together with a common spatial encoder and overlapping lead weights. Begin with smooth transitions across F04–08 and F15–21. Compare with a model using a single output head and with the observational inputs omitted. Keep a separate version of the output that leaves r29a unchanged through F15 for the late-range decision. No change at F61–84.

## Evidence boundary

Use only direct observations, geography, clocks, our own frozen FART atmospheric forecasts and mathematical transformations of those sources. No external forecasts, analyses, blends, model-derived products or HRRR tuning. The M5 builds the new training set and fits the models in its isolated research workspace. The M1 can remain available for other work. Vibe handles normal publication.

1. Use 2020–24 for fitting. For each available historical Level II composite, pair its valid time with eligible earlier starts from the same observation calendar, up to 60 hours earlier. Keep storm repetitions within a split. Each distinct launch and its independent observation clocks must be recoverable. Missing measurements have zero scoring weight. Include dry dates and failed developments. No site replacements based on weather.
2. Use launch-time NEXRAD low sweeps 20 minutes apart, GOES channels 13 and 9 at launch and 20 minutes earlier, surface history and FART atmospheric forecasts. Require observation and production times at or before launch for the radar and satellite predictors. Archived station reports follow FART's historical observation and sounding cutoffs. Actual network delays and later corrections to historical station reports cannot be reproduced perfectly.
3. Reuse the 12 extra 2024 launches as additional training or calibration dates, with radar labels independent of issuance. The 2025 daily sample and 24 previously studied 2025 r29a replays are for development. Hold 2025 outcomes out of training weights for the new network. Development conclusions must acknowledge prior work on those dates and the retrospective use of FART weights. Run paired tests with the same weather, sites, valid times and missing masks. Never treat each pixel, lead or repeated target as an independent storm.
4. Check the long leads first. Measure probabilistic reliability, regional and within-scene discrimination and equal-area placement. Evaluate the actual 3 km product against r29a with 20 dBZ FSS over 33 km squares, CSI, detection, false share, extra false cells per 1,000 clear, 5 and 35 dBZ, coverage, timing, trails and retention. Include results from quiet areas. Check both sides of each handoff. Compare all relevant leads, not only a favorable example.
5. Hold promotion to the [standing gates](fart-echo-lifetime-20261227.md#release-criteria) including the owner's **+3 per 1,000** maximum at 20 dBZ and no increase in the fraction of forecast echoes that are false. A promising screen still requires independent verification under a frozen protocol and national operational checks. A failed screen ends that variant. Protect r29a, exact strong cores, F13–15, and the independent reserve. Document null results.

## Files and provenance

Use the M5 research root `/Users/steveblum/plains-m5/research/fart-moisture-20261227`. Commands run with the private `.venv/bin/python` from that directory, `WX_PLAINS_DOMAIN=conus`, `WX_PLAINS_EXTENDED=1`, single-thread numerical libraries and the 60-hour core unless stated. Set `J=results/analysis-20261227`. Earlier geometry and forecast modules use `PYTHONPATH=$J/modules:results/lifetime/national/modules:.:$J/unified/deps`. The optional Level III decoder dependencies live only under `$J/unified/level3`.

- The [calendar](../scripts/fart_unified/calendar.py) and [36 replay starts](../scripts/fart_unified/satellite.py) are disjoint from the reserved 2026 experiment. Primary radar and satellite inputs live in `$J/unified/launch` and `$J/unified/abi` or the private pre-existing storm archive. Use `python -m scripts.fart_unified.satellite "$J"` and `python -m scripts.fart_unified.sweeps "$J" SECTION` where SECTION is replay, train or development. The initial ABI fetch lacked the optional NetCDF reader, then packaging. Both were isolated in the private research folder. All 36 verified paired satellite sets were recovered. The project environments and production installation were untouched.
- Use `WX_PLAINS_CORE_HOURS=84 python -m scripts.fart_unified.stations "$J"` for the extension boundary, then `python -m scripts.fart_unified.stations "$J"` with the 60-hour core for station forecasts. Only required leads are stored. Extension receipt `f86edf72a74d5ac7cbde3226f45487a835a04f1ed3e4aa83acd4bf18ff9e9de7`.
- Training subset of 12 three-hour-sequence launches in 2024. The [earlier Level II reader](../scripts/fart_storm/radar.py) verified 3,955 distinct valid scans out of 4,032 scheduled. Extra labels receipt `72232826323a8b64ffe713d2b342b98ae95ab4022dda623db14049469d88e617`. The reserve reader has separate precommitment requirements.

## First forecast and calibration through 03:13 UTC

The first fitted [network](../scripts/fart_unified/network.py) shares a 12, 24 and 48 km encoder. It produces one distribution over four intensity classes and three probabilities of organized rain, new development and continuation. For the auxiliary targets, an organized area has at least 10% coverage at 20 dBZ in a measured 36 km neighborhood. A known pre-issue low sweep separates the initially wet and dry neighborhoods. The main loss uses the measured fractions of each class, including partial observations. An unmeasured pixel contributes zero. Smooth cubic weights overlap at hours 4–8 and 15–21. The single-head comparison has 101,655 parameters against 101,669 for the three-head network. Both use the same launches and stopping criterion.

- The private M5 trial `preliminary` used the original historical launch radar only at hours 1–12. Beyond 12 the radar branch is zeroed consistently for training and prediction. All leads have FART weather, and the full arm adds direct station and GOES history where available. Fitting used 21,213 launch / site / lead pairs from 2020–23. Stopping used 5,764 in 2024. These come from a smaller number of distinct radar scans reused at multiple lead times. The initial year guard flagged 26 rows. They were then omitted before fitting so a target cannot cross a year split. One motion path needed a float32 conversion. I interrupted the first unsealed MPS pass after one epoch before the recorded experiment. No weights from it were used. Three fixed seeds in each of four configurations finished under receipt `e411487846a292715dd7e2a1347f79205297999bb7e5fd674c11ffb872d99d43`.
- Against the single head on the **2025 daily development set**, the first three-head forecast reduced 20 dBZ mean squared probability error by 2.41% at F01–06 and 1.09% at F07–18. Whole-week intervals exclude zero there. The late reduction of 0.27% was inconclusive. This comparison is between networks and does not establish an improvement over r29a. The 2025 development sample has 4,662 forecast cases from 1,720 distinct observed volumes.
- The separate **2024 calibration set** uses 3,955 valid 3 km maps on 12 launches. Baseline F36–60 FSS was .13227. Unconditionally fading marginal existing echoes under low confidence dropped it to .12705. The tighter and central recipes reached .15034 and .17107 but increased one-hour lingering by 1.26 and 2.15 percentage points. A wide ramp added 6.899 false cells per 1,000 and a version without fading added 4.182. All five failed. Giving existing rain credit with [a Gaussian estimate of forecast occupancy](../scripts/fart_unified/budget.py) reduced added false echoes to 1.698 on the main setting and raised skill to .16293. All five occupancy settings missed the continuing-versus-clearing separation check.
- In the calibration cases, real storms often remained active when conditions were improving despite low instantaneous network confidence. The [tendency rule](../scripts/fart_unified/tendency.py) uses the FART forecast change in rain potential, rate, dew point, 850 and 700 hPa moisture and ascent over the preceding two hours. It reduces the chance of fading a strengthening storm. It also gives more room to new echoes in an improving region. The modified 3 km field uses the same generator and moving texture as the r29a comparison. The adjustment ramps up after F15, reaches full weight at F21 and fades back to zero at F61. Strong echoes are immutable. The alternatives with a weaker or stronger local credit and with only the decay modification all passed the 2024 point checks. Calibration includes selection and cannot establish generalization.
- **Choice frozen for 2025 before scoring those maps** at 03:13 UTC. Compare only the primary `trend` rule, half credit on existing 20 dBZ density at 15 km sigma with both effects enabled, using `observed-3`. Do not select on the higher score of the looser alternative. Its primary 2024 counterpart had FSS .16988, equal-area gain .00351, +2.015 false per 1,000, a 2.59-point drop in false share, 0.15 points less one-hour lingering and 0.68 points more retention. Alternate field receipt for 2025 `842b89dd81f9cba473eeb8ea7e6b1072661edb20a1d83fb2d468ca59716d1604`. The 2025 maps use the **development** sample. The separate 2026 test remains closed.

## 2025 development result · hold the first candidate

[Compact results and hashes](fart-unified-preliminary-20261228.json) cover all 22 reports. They include the 14 calibration recipes. Full reports are under `$J/unified/models/preliminary` on the M5 and the same relative path in the Vibe research archive. Model inputs, model outputs and raw observations stay private. Run [forecast](../scripts/fart_unified/forecast.py) before [quality](../scripts/fart_unified/quality.py). For native maps use [draft](../scripts/fart_unified/draft.py), [tendency](../scripts/fart_unified/tendency.py) with `--draft`, then the same module with `--verify` pointing at the completed receipt. Use SHA-256 digests in the pin arguments. The [verification program](../scripts/fart_unified/verification.py) rechecks coordinates and order and uses the r29a evaluator.

The **24-launch** test used 7,888 measured maps. The forecasts and controls use identical weather, hours, sites and generation noise. The control is a matched retrospective r29a reconstruction. The live national map can differ, including because of the national texture. No HRRR input, training or scoring was used in this test.

| F36–60 metric | r29a | First network with trend |
|---|---:|---:|
| 33 km FSS at 20 dBZ | .13764 | .16679 |
| Correct 20 dBZ cells | 91,887 | 121,811 |
| Forecast wet but measured below 20 | 378,299 | 526,112 |
| Detection | 5.56% | 7.37% |
| False share | 80.46% | 81.20% |
| CSI | .04523 | .05590 |
| Equal-area FSS, eligible pairs | .24635 | .24684 |

The paired weekly 95% interval for the change in ordinary FSS was +.0124 to +.0532. The equal-area interval was −.00088 to +.00238. One-hour lingering increased by 0.09 points and retention by 0.45. Two-hour changes were +0.13 and +0.25 points. The original strong cores and F13–15 were identical. The variant **fails** the late false-coverage and false-share requirements. The 5.358 added false per 1,000 are measured against 27,584,815 radar-clear cells. Earlier F13–35 was also too wet at +7.105. F24–35 was worst at +11.241. F36–47 and F48–60 separately recorded +3.456 and +7.315. The 2026 reserve remains closed.

**Equal counts diagnostic.** A separate first-pass ranking script rejected three hours with two disjoint 16-site cohorts each. The [new ranking check](../scripts/fart_unified/ranking.py) reconstructs the expected sites and times and verifies uniqueness. All 8,064 scheduled identities remain distinct. It exactly reproduced 2024 and matched the original r29a score and counts on 2025. When allowed to move the same count across sites at the same hour, the neural ranking got 105,682 hits and FSS .14807 at F36–60. The change interval spans zero, −.02944 to +.04636. Requiring each site to keep its own area gave 94,498 hits and FSS .12894. The signal worth testing is which regions to emphasize. Drawing the highest probability cells inside each region by itself lost neighborhood skill.

### Is three too restrictive?

The [retrospective curve](../scripts/fart_unified/trade.py) holds all original 20 dBZ removals fixed. It ranks the additions by the issued probability before map generation. After verification, a single cutoff for the entire late sample is used to illustrate each limit. It cannot be applied as a live forecast policy. Earlier leads have a separate diagnostic. Both endpoints were checked against the registered 3 km result.

| Approximate extra false per 1,000 below 20 | Extra hits | Extra false | FSS | False share |
|---|---:|---:|---:|---:|
| 0 | 4,334 | −33 | .14247 | 79.72% |
| 1 | 10,204 | 27,504 | .14861 | 79.90% |
| 2 | 15,768 | 55,111 | .15422 | 80.10% |
| 3 | 20,870 | 82,573 | .15920 | 80.34% |
| 4 | 25,431 | 110,283 | .16342 | 80.64% |
| 5 | 28,901 | 137,906 | .16604 | 81.04% |

Keep the limit of 3. Both 4 and 5 lost the false-share test. The last step cost almost eight false alarms per additional hit. None of these rows is an independent forecast trial. Do not deploy a cutoff fitted on these labels. The next test will teach the network to distinguish genuine storms from similar environments that stayed dry in the training years. Isolate its contribution from any change in drawing. Hold the independent radar calendar closed.

### Initial checks

At 03:20 UTC Vibe passed 540 related tests including the 24 new checks, with the existing NumPy binary size warning on import. The M5 passed the 24 new checks. The production identity check verified all 240 files and 15 companions of r29a. The 03Z run started normally with six earlier cycles present. No public changes.
