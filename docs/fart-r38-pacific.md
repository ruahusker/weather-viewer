# FART r38 · Pacific rain bands

## Comparison design recorded before scoring

This is a private experiment. Vibe continues to run r37. The intended change is confined to simulated reflectivity over Pacific water in the first 18 hours. Keep F00 as measured radar. Preserve land, other ocean basins, subsequent hours, public precipitation amounts, soundings and the other published fields. No other forecast model may supply an input, training example, pseudo-label, target or fallback.

The motivating case is the 1 January 2027 system off California. In the same 41,320-cell box used for r37, the 15 UTC forecast at F04 has 96.96% of the area at 5 dBZ or above, 68.16% at 20 dBZ, and expected hourly amounts of at least 0.022 inches everywhere. These are model outputs, not verification. The new design tests two separate ideas.

1. Advance a private atmospheric column with the marine pressure and wind correction applied at each step. Use the evolving flow, moisture, temperature contrasts and other observed predictors to transport features. Test the effect of this coupling separately.
2. Estimate echo occurrence and intensity separately from smooth expected rainfall. Learn from the locations of observed gaps and echoes. Allow organized bands to emerge without prescribing their number, curvature or location.

## Sampling

- Train the coarse water-vapor and infrared evolution model on 2020–24. Use 2021–24 for new coastal radar training. Evaluate candidate settings on 2025. Use the frozen 2026 calendar for the final comparison only. Older releases have been evaluated on other 2026 observations. The January 2027 system is an inspected case study.
- The calendar uses one systematic launch every 96 hours, with an additional launch halfway between if the previous completed mooring observations show pressure below 1005 hPa or a 6-hour drop of at least 4 hPa to below 1012 hPa. Minimum spacing 48 hours. Include dry hours and quiet days. Specify the split by UTC origin and require all targets within the same year. The 2026 calendar has 108 possible starts, 34 meeting the pressure criterion. Actual matches can be fewer due to observation gaps.
- Use NEXRAD sites LGX, BHX, MUX, VBX and NKX. Preserve product names, time of volume and time of production. Single-site [NCR composite reflectivity](https://www.weather.gov/media/roc/Documentation/2620003N.pdf) is the vertical maximum from the radar. Require production and volume clocks before the target cutoff and a scan within 20 minutes. Use the encoded data level table for each scan. Aggregate the native 1 km raster by a 3 × 3 median. A missing scan or an unobserved offshore location is unknown. In clear-air mode the last bin may saturate at 28 dBZ. Exclude ambiguous bins when scoring 35 dBZ.
- Score only covered ocean cells in the release footprint, 24–135 km from the antenna. Keep held-out radar strictly separate from issued features. Compare observations at identical points, launches and valid times for all arms. Report missingness and inspect coverage by radar, including a closer-range sensitivity check. Beam blockage, beam height and category quantization remain limitations. No score can establish a precise open-ocean storm track.
- Use conventional issue-time surface reports and soundings, NDBC, GOES-West thermal channels with motion derived from observed images, measured ATMS brightness temperatures and radar. No NWP, reanalysis or blended precipitation retrievals. The archive has no exact historical receipt clock for most surface inputs. Keep a one-hour lag for NDBC and two-hour lag for soundings. Historical cold starts lack ships, the previous hourly analysis, exact live arrival patterns, and some daily corrections. Document the control replays separately from the saved January forecasts.

## Decisions

Measure F01–03, F04–12, F13–18 and total. Primary assessment is 20 dBZ placement at 33 km, hits, detection, false coverage and false share. Also measure 35 dBZ, narrower and wider neighborhoods, band separation, stale echoes and hour-to-hour changes. Check the low-pressure subset and calendar sample. Estimate uncertainty by resampling whole launches, not independent pixels. Keep negative results.

Before any release, require improvement in placement versus both controls with a particular check on F04–12, preserve detection and avoid an overall regression. At 20 dBZ allow no more than three extra false echoes per 1,000 clear cells (observed below 5 dBZ). Require the share of false echoes to stay flat or improve. Report both the legacy clear-cell convention and the usual false-alarm ratio including all observations below 20 dBZ. Examine significant losses of 35 dBZ structure, stale echoes, individual-region failures, latency and continuity before proceeding. A smaller forecast rain area alone is not a win. A failed comparison keeps r37 live. Further tuning after opening the final set will require a new evaluation sample.

## Evidence

Vibe scratch lives in `data/performance/fart-r38-20270101/`. Both Macs use a separate `r38-20270101/` folder in their existing training workspaces. The archived r37 verification results and original California replay in `data/performance/fart-r37-20270101/` remain unchanged.

## Development log

The exact text through the Evidence section above was saved as
`plan-before-scoring.md` (SHA-256
`ccf3058b8153af44afaf4b594c0796bd84a27e570bddb85a789800ab1f4d9126`).
The notes below record development after the plan was frozen. Pilot samples
grew during radar collection. Compare the three columns **within the same
row**. Rows from different calendar subsets cannot establish improvement.

### January 1, through 17:30 UTC

Vibe hosts the real publisher, radar archive and full-grid January replays.
Mac workspaces are separate from production. The M1 trained a two-scale cloud
motion and growth model, following an initial 12-hour GOES cloud model. The
M5 rebuilt the atmospheric columns and control inputs, then fit the satellite
and rain networks. All times below refer to UTC. Mac logs use Central time.

- The M1 12-hour cloud trial used 3,637 training and 729 development examples.
  The subsequent motion model selects locally among three pressure-layer
  paths and two measured cloud-motion paths. It predicts separate infrared
  and water-vapor changes. On the intermediate 289-issue packet, the selected
  checkpoint at epoch 16 reduced channel-13 mean absolute error from 7.93 K
  for transport alone to 7.20 K for corrected transport and 5.99 K after
  including growth. These are cloud errors. They cannot establish rain skill.
- A motion failure appeared in the January 08Z full replay. Mixing independent
  final coordinates folded about 9.7% of the sampled offshore paths at F18
  (negative determinant). Tightening the *velocity* field while preserving
  bulk rotation removed the negative determinants in a separate smoothing
  diagnostic. This alone did not improve the first nine hours of January
  radar. A smoothed, satellite-guided version lost many real echoes.
- The M5 coupled archive completed for 474 launches in 2021–25. There were
  2,719 usable later infrared / water-vapor pairs out of 2,844 opportunities.
  Later scans are training and development targets only. The paired marine
  variant integrates a second column with FART's buoy correction included.
  It has no direct path to the public surface fields.
- Added a separate **training-only** sample of 229 storm starts in 2021–24.
  Within each year, rank 00 and 12 UTC starts by the area of the issue-time
  observed composite exceeding 20 and 35 dBZ near the Pacific coast. Alternate
  northern and southern launch rankings. Keep at least 24 hours between these
  and any other training launch. Do not select on later radar. Keep the
  original development and comparison calendars intact. These are candidate
  starts before screening for missing inputs. The separate root is `storms/`.
- An incremental transfer brought in a missing issue-time scan for
  2022021600. The training consistency check rejected the mismatched cached
  feature input. Rebuilt the affected cache before training. Preserve this
  invariant and resynchronize complete inputs before any final fit.

| 2025 pilot and period | Starts | 20 dBZ FSS, 33 km (r36c / r37 / candidate) | Detection (same order) | False per 1,000 clear (same order) |
|---|---:|---|---|---|
| pilot3, cal3, F01–18 | 32 | .363 / .348 / .396 | .379 / .334 / .383 | 45.2 / 38.8 / 27.3 |
| pilot3, cal3, F04–12 | 32 | .379 / .364 / .393 | .508 / .453 / .428 | 58.2 / 51.9 / 31.3 |
| bandB, bandBfit, F01–18 | 35 | .353 / .342 / .437 | .364 / .318 / .426 | 44.8 / 37.3 / 27.8 |
| bandB, bandBfit, F04–12 | 35 | .368 / .360 / .408 | .498 / .442 / .428 | 57.5 / 49.6 / 30.2 |
| bandB, bandSmoothfit, F01–18 | 34 | .361 / .344 / .445 | .364 / .320 / .433 | 42.9 / 36.9 / 27.8 |
| bandB, bandSmoothfit, F04–12 | 34 | .378 / .362 / .421 | .497 / .443 / .442 | 55.2 / 49.2 / 30.3 |

The last two rows have poor 35 dBZ performance. In F04–12, FSS was
.134 / .192 / .041, with .099 / .093 / .020 detection. None of these pilots
was promoted. The January radar sample also exposes a cost hidden by the
overall improvement. In F04–09 the California box has 4,958 observed cells
of 41,320 each hour. The version with steadier motion recovered 8,325 hits
in that box against 5,012 and 6,786, but produced 939 false alarms per
1,000 actually clear cells against 774 and 918. Nearly all the previously
wet cells were being kept wet. The earlier, more conservative version got
just 1,963 hits. Both choices fail in different ways.

Two live r37 runs (15Z and 16Z) reached F78 or later and timed out at the
publisher boundary. The last completed r37 cycle before that took 3,423.6 s.
Treat runtime as a deployment constraint. The experiments have their own
directories and have not changed that service or its time limit.

### January 1, 17:30–18:08 UTC · anatomy of the shield

The M1 motion fit on 474 starts selected epoch 18. Channel 13 errors for
plain transport, corrected transport and transport plus growth were 8.004,
7.211 and 6.005 K. The M5 compiled 191 more qualified storm starts with
1,085 later cloud pairs. These supplement the training sample only.

The first moisture-aware ensemble (`wetMixA`) on 39 starts improved
F04–12 20 dBZ FSS to .395 against .348 / .342 and detection to .514
against .482 / .428. False coverage was 38.4 per 1,000 compared to
57.6 / 48.9. Reject this choice. The 35 dBZ score dropped from
.126 / .180 to .078. The January 08Z California F04–09 box produced 984
false echoes per 1,000 clear cells. An impressive aggregate gain can hide
an almost completely wet forecast for a particular storm.

The owner's review prompted two additional verification checks before the
reserved year. At 45 dBZ check both detection and location alongside
35 dBZ. At each level, also compute 33 km FSS for the highest-ranked
dBZ values over an area equal to the observed echo count *at that site
and hour*. Only this diagnostic uses that count. In a cutoff tie, the
verification code averages the numerator and denominator over equally
likely selections without replacement. It includes the exact sampling
variance in the denominator. Clear frames still count against the ordinary
scores. A radar mode topped out at 28 dBZ cannot resolve stronger returns.
The same censoring applies at both 35 and 45 dBZ.

The second M5 training phase used 255 training starts (22,186 valid site
hours) and 51 development starts. The `heavyC` checkpoint was selected at
epoch six. Five more epochs improved training loss while validation
worsened, triggering early stop. This trial added neighborhood placement
loss at 12 and 36 km, conditional echo heads, rotation and radar dropout.
The comparison grew to 67 matched development starts. The rows below are
**F04–12** on that common subset. Each score is r36c / r37 / experiment.

| Trial | dBZ | Observed cells | FSS 33 km | Equal-area FSS 33 km | Detection |
|---|---:|---:|---|---|---|
| Stepped column, same V4 decoder | 20 | 219,922 | .320 / .323 / .322 | .649 / .634 / .630 | .479 / .417 / .417 |
| Stepped column, same V4 decoder | 35 | 16,298 | .127 / .149 / .150 | .317 / .318 / .319 | .115 / .111 / .113 |
| Stepped column, same V4 decoder | 45 | 314 | .007 / .010 / .009 | .058 / .082 / .086 | .010 / 0 / 0 |
| heavyC, flat | 20 | 219,922 | .320 / .323 / .372 | .649 / .634 / .642 | .479 / .417 / .504 |
| heavyC, flat | 35 | 16,298 | .127 / .149 / .075 | .317 / .318 / .441 | .115 / .111 / .086 |
| heavyC, with GOES contrast | 20 | 219,922 | .320 / .323 / .392 | .649 / .634 / .642 | .479 / .417 / .486 |
| heavyC, with GOES contrast | 35 | 16,298 | .127 / .149 / .086 | .317 / .318 / .442 | .115 / .111 / .093 |
| heavyC, with GOES contrast | 45 | 314 | .007 / .010 / .030 | .058 / .082 / .237 | .010 / 0 / 0 |

The first three rows isolate the time stepping in `r38_fixed`. Both
arms used identical V4 weights, input surface maps, radar, noise seeds
and coastal blending. The unchanged r36c arm was required to match its
cached replay to 0.01 dBZ. Pressure/wind feedback on its own was nearly
neutral. The larger difference between ranked and actual 35 dBZ scores
motivates testing how much of a wet area should become a core. Five
storms account for 53% of the moderate-lead 35 dBZ positive cells.
At 45 dBZ the new decoder had no exact hits. No version cleared the gate.

The existing publisher already uses wind-profile corrections from Level II
at 925/850/700 hPa for up to six hours. The older storm archive separately
requests reflectivity only. The new `r38_doppler_archive` retains binned radial
velocity, Nyquist speed, beam geometry, scan clocks and quality. It reads a
complete preceding volume and discards the original payload. The Doppler
trial tests a direct steering increment. [NWS defines the measured
component](https://forecast.weather.gov/glossary.php?word=Doppler+Radar).
The [HRRR system description](https://repository.library.noaa.gov/view/noaa/53029/noaa_53029_DS1.pdf)
discusses cycling and radar-based latent heating. HRRR provided no fields.
Initial radar transport alone on 24 cases dropped from .627 to .595 F01–03
20 dBZ FSS after applying a Doppler correction. Use a common source mask.
This result concerns transport only.

In r37, `pacific_refl.condition` smooths the adjustment signal, scales
probability by a factor and scales expected rate by its square. V4 provides
the 3 km detail. The old code also carries a bounded previous F01 pressure
and wind update every cycle. Only the immediately preceding issue is
eligible. The separate cycling experiment builds three new observation
hours before each launch with fresh stations, balloon data at the normal
lag, GOES-West and a lagged IEM radar mosaic. Intermediate microwave and
eastern imagery are missing. No future observation or simulated echo is
recycled. Cold-start and multi-cycle results must be compared on matched
coverage.

The additional `moored` replay applies the fitted buoy boundary before
hourly reintegration. On the same 67 starts, F04–12 20 dBZ FSS declined
to .294 with the V4 decoder, detection to .323, and false coverage to
38.7 per 1,000. The conventional false share increased to .850. At
35 dBZ the FSS was .147 and detection .072. At 45 dBZ, FSS was .007
with zero direct hits. The full boundary changes cannot be declared an
improvement on the basis of the low or the lower false coverage.

## Direct radar motion and the upper tail · 18:30 UTC

On 75 matched development starts, the additional buoy boundary had a
different effect on the new decoder than on V4. With the same heavyC
checkpoint and settings, F04–12 20 dBZ FSS was .388 without and .391
with the boundary. At 35 dBZ the change was .071 to .095. The r36c and
r37 controls scored .114 and .115 there. Zero direct 45 dBZ hits.

The M1 acquired 514 of 525 attempted pre-issue Level II volumes. Two
F01–03 transport experiments on the M5 had 82 starts. At 20 dBZ,
uncorrected tracking scored .66533 and adding the direct radial wind
increment scored .64452. Applying the wind innovation only to the share
of steering left unresolved by the two tracking estimates scored .66450
against .66465 on that comparison's common source mask. The mask changes
between experiments because all arms must start inside observed radar.
These wind corrections are excluded from the decoder. Radial air motion
and movement of echo patterns are separate measurements.

The M5 selected epoch 7 of distA. It learns four conditional thresholds,
including P(45 | 35), with separate censoring for the last two. Use
`r38_distribution` to fit the operating points on development radar.
It measures point overlap and 33 km placement under minimum detection
constraints. Reported scores below additionally include the coastal and
end-of-window transition into the national forecast, threshold nesting
and small-feature cleanup. No target area is assigned to a future map.

| 82 starts in 2025 | Event | FSS33 r36c / r37 / distContrast | Equal-area FSS33 | Detection | False per 1,000 clear |
|---|---:|---|---|---|---|
| F04–12 | 20 | .317 / .318 / .439 | .652 / .644 / .636 | .473 / .412 / .473 | 61.57 / 50.32 / 30.67 |
| F04–12 | 35 | .121 / .117 / .135 | .331 / .344 / .370 | .108 / .108 / .111 | 8.61 / 6.91 / 2.61 |
| F04–12 | 45 | .007 / .008 / .020 | .139 / .169 / .113 | .011 / .008 / .022 | 1.34 / .85 / .18 |
| F01–18 | 20 | .319 / .316 / .444 | .666 / .650 / .659 | .359 / .313 / .408 | 48.00 / 38.58 / 25.67 |
| F01–18 | 35 | .119 / .115 / .104 | .429 / .426 / .429 | .069 / .069 / .093 | 5.99 / 4.81 / 2.84 |
| F01–18 | 45 | .009 / .010 / .012 | .173 / .210 / .145 | .007 / .005 / .011 | .98 / .66 / .14 |

Without the M1 satellite contrast (distClean), the three F04–12 FSS
scores were .419, .120 and .005. At 45 dBZ the sample comprised only
633 positive pixel-hours. Large uncertainty and very few exact hits
remain. The gain at 20 dBZ did not carry through at equal area.

**Case failure.** In the 08Z January launch, only 4,958 of 41,320 ocean
cells in the California box had radar verification. During F04–10
the measured 20 dBZ fraction there was 27%. The predicted fractions were
62%, 82% and 94%. Placement scored .441, .451 and .460, respectively.
The candidate covered 97% of observed gaps. At F08, GOES-West observed
a mean C13 brightness temperature of 251.7 K in the covered cells while
the candidate's transported and evolved field averaged 237.3 K. Mean
20 dBZ probability was .52, the drawn fraction was .96 and the observed
fraction was .22. Even applying the same-time two-band association to
the actual later satellite image only estimates coverage (.21). Its
correlation with individual radar pixels in this case was .33. Later
scans were used solely to diagnose the case. Retain r37. Next test
the histories of warming, cooling and dry intrusions and separate the
effect of turning a probability field into a deterministic map.

The live 15Z and 16Z r37 publishers hit the hourly timeout. The 17Z run
completed at 18:12:55 after 3,412.4 seconds, about 48 seconds inside the
budget. No service changes. The r38 workspace on Vibe has verified copies
of 103 reserved-year control feature packets in `saved/reference/` and
a SHA-256 manifest in `saved/verified.json`. They were moved off the M5
after verification to conserve disk. The smaller decoded controls remain
on the M5. The reserved radar outcomes have not been scored.

## Direct sensor and wetness checks · 18:53 UTC

The M5 reference packets on Vibe were subsequently compressed as
`saved/reference/*.npz.zst`. Verify **decompressed** bytes against the
original SHA-256 manifest. The main 2021–25 NCR archive completed with
52,278 valid scans across 2,685 site / launch sequences. The separate
storm sample is still growing.

The national r37 V4 path uses probability and expected hourly amount
to estimate a starting reflectivity. In contrast, r38's new decoder has
no published probability or accumulation input. Its coarse feature 14 is
a different quantity, the atmospheric network's estimate of a wet column.
The atmospheric network and cloud-motion network also have internal
wetness diagnostics. Masks below affect the direct decoder input only.
Near-shore and F17–18 blending still includes national V4.

- On 94 matched development starts with distA and **unchanged**
  distContrast settings, F04–12 20 dBZ FSS was .46772 intact,
  .46275 with direct microwave information masked and .47298 with
  the direct wetness channel masked. Detection was .509, .503 and
  .492 respectively. False calls per 1,000 clear cells were 31.08,
  31.44 and 28.83. At 35 dBZ the FSS was .179, .177 and .182.
  These substitutions use the same weights. They do not measure the
  full contribution of microwave to atmospheric initialization.
- The 2025 launches are clustered at 00/12 UTC. In an interim survey
  of 472 matched site windows, all had majority coverage by ATMS no
  older than four hours. At the January 08Z launch, the California
  box had **no** valid ATMS pixels. The wider western packet was
  almost empty and its remaining samples were nearly eight hours old.
  There were 18 moored and six mobile marine reports in the case.
  The data path preserves the age and availability of ATMS channels
  18–22. Missing measurements are never treated as clear conditions.
- With a local ranking of expected dBZ at 99 km (localRank),
  F04–12 20 dBZ FSS on those 94 starts was .324 / .319 / .478.
  Equal-area FSS was .680 / .668 / .669. At 35 dBZ the scores were
  .098 / .091 / .181 and .451 / .468 / .460 respectively. The
  January forecast showed more bands but still covered 82% of the
  verified California box at 20 dBZ over F04–10, compared with
  27% observed. It filled 86% of the gaps. Do not promote on appearance.
- The M5 trained clearA using lagged GOES-West scans, future thermal
  targets and available radar. It reduced mean channel-13 error from
  7.79 K to 5.55 K and channel-10 error from 4.19 K to 2.97 K on its
  24 km lattice. In the January F08 box the predicted 20 dBZ fraction
  of .34 was closer to the observed .22, but had nearly zero spatial
  correlation with actual echoes. Do not treat this as a location map.
- `pacific_lift` diagnoses pressure velocity from wind divergence,
  sea-level pressure following the wind and a zero-omega approximation
  at 250 hPa. The residual adjustment uses a linear vertical gradient
  in divergence error, motivated by [O’Brien (1970)](https://journals.ametsoc.org/view/journals/apme/9/2/1520-0450_1970_009_0197_asttcv_2_0_co_2.xml).
  The module combines these velocities with lifted parcels, moisture
  deficits, potential evaporation and recent drying. These are diagnostic
  predictors on a 12 km sampling of the 21 km column. They do not
  constitute a 3 km numerical weather model.

The M5 restarted during initial matched training before saving checkpoints.
Both replacement trials use 424 identical training launches and 94 identical
development launches. M1 Metal needed contiguous tensors in the paired
two-channel comparison as well as the four-channel one. The private
`r38_direct` script runs the entire Pacific window before sampling the
verification windows and blending with each corresponding V4 background.
It completed a two-launch dry run on the M5 in 14.1 seconds on CPU.

## Atmospheric coupling, motion and echo intensity · 19:35 UTC

These results use the same 104 matched 2025 development launches and the
same radar quality criteria. F04–12 had 441,953 observed 20 dBZ pixel-hours,
46,750 at 35 dBZ and 1,568 at 45 dBZ. In these tables FSS uses 33 km
neighborhoods. False coverage is per 1,000 radar-clear cells under 5 dBZ.
The percentages of cells with echoes can be small even during a damaging
storm. The training selections below are experiments, not independent tests.

| Forecast | FSS 20 | FSS 35 | Detection 20 | False coverage 20 |
|---|---:|---:|---:|---:|
| r36c | .353 | .126 | .498 | 64.08 |
| r37 | .355 | .124 | .456 | 53.85 |
| Apply marine correction every step, retain V4 (stepped-full) | .353 | .126 | .456 | 54.13 |
| Alternative mooring boundary and V4 (moored-full) | .336 | .114 | .386 | 47.17 |
| One prior cycle and V4 (stepped-cycle1-full) | .352 | .122 | .453 | 53.99 |
| Three prior cycles and V4 (stepped-cycle3-full) | .352 | .124 | .452 | 53.67 |
| Direct internal wet feature (wetB) | .518 | .310 | .508 | 25.80 |
| Omit that feature, same thresholds (windSame) | .529 | .314 | .518 | 25.59 |
| Omit that feature, recalibrated (windB) | .538 | .318 | .477 | 21.39 |
| New training sample, no lifted parcels (controlC) | .510 | .276 | .504 | 26.38 |
| Same starts plus lifted parcels (liftFit) | .511 | .250 | .480 | 25.05 |
| Circulation and spatial ranking (waveOne) | .490 | .223 | .449 | 38.06 |

The old V4 decoder produced essentially the same placement after coupling
and after recycling short forecasts. See `scripts/r38_cycle.py`,
`r38_cycle_archive.py` and `r38_fixed.py`. Retain the decoded `fixed/`
files, reports and atmosphere inputs. Large intermediate copies of the
cycled drivers can be regenerated.

The M5 trained pairWetB and pairWindB with matching widths, 424 training
launches and 94 checkpoint-selection launches. The full development
comparison later reached 104. The 468-start pair liftC and noLiftC each
had 40,910 training tiles and 9,123 validation tiles. The additional eight
parcel features changed the input width for liftC. The 35 dBZ hit rate
fell from .134 to .109. Both had poor exact hits on rare cores. Refit
water-budget comparisons should hold even the input width fixed.

On the M1 the matched two-channel and four-channel satellite trials
(sigTwoB, sigFour) each used 11,343 training and 2,802 development site
scans. The four channels were GOES-West C13, C10, C08 and C15. Relative
Brier loss at 20 dBZ changed from .7281 to .6965, at 35 dBZ from .9313
to .9234 and the local contrast correlation from .284 to .309. This
measures same-time radar association. It does not establish forecast skill.

### Where the bands are coming from

`pacific_spin.Wave` estimates the steering wind from launch-time infrared
and water-vapor motion, separates translation from rotation, and advects
absolute vorticity with stretching from lower-level convergence. A screened
Poisson solve recovers rotating wind. Tracing back to the original image
avoids repeatedly filtering that image. The calculation has no prescribed
eye, spiral, band count or orientation. A visible curl alone cannot establish
the correct surface-low position. The first circulation calculation lost
too much translation. The replacement reduced the F08 cloud-motion vector
error in the diagnostic California sector from 14.5 to 10.9 m/s, but its
strongest smoothed circulation was too far north. Directional stretching
still produces narrow streaks in patches at later leads.

In the January 08Z inspection, adding that flow to an otherwise matched
replay increased F04–11 FSS from .482 (waveControl) to .519 (waveOne).
The controls were .406 and .418. Observed 20 dBZ coverage in the measured
portion was .25, versus .62, .81 and .68 respectively. At F08 alone it was
.22 versus .63, .84 and .54. Radar sampled 4,958 of 41,320 ocean cells.
On all 104 launches waveOne filled .231 of the 20 dBZ gaps, versus
.383 and .294. It also missed more new onsets, scoring .256 versus .397
and .330. Equal-area FSS at 45 dBZ fell to .100 versus .165 and .242.
Neither the visual improvement nor the gain in ordinary FSS passes the gate.

The inspected launch lacked ATMS observations in the California box.
NOAA-21 passed 104–105 minutes later and NOAA-20 at 161–163 minutes.
`scripts/r38_case_microwave.py` independently compares these *later*
observations with F02 and F03 using common, approximate 8 km Gaussian
footprints. Always use the sensor’s referenced geolocation and quality flags.
[NOAA identifies ATMS 18–22 as water vapor channels](https://www.star.nesdis.noaa.gov/cris/ATMS_background.php).
Rank correlation of colder channel 18 with forecast area above 20 dBZ
was .324 / .325 / .388 for 950 F02 samples and .444 / .433 / .174 for
583 F03 samples. These numbers test only spatial association. They give
mixed evidence and cannot measure offshore radar accuracy. All post-launch
observations are isolated in the evaluation path.

### Second physics experiment

`pacific_moisture` transports potential temperature, humidity and suspended
water on a 12 km lattice from the sea surface through 700 hPa. It uses
horizontal convergence, a first-mode Q-vector ascent approximation, and
the rotational perturbation of the cloud layer. See the
[NWS frontogenesis guide](https://www.weather.gov/media/lmk/soo/frontogenesis_lmk2.pdf)
and [Q-vector discussion](https://atmos.uw.edu/~dargan/542/qvectors.pdf).
Local saturation and fallout account for latent heat and evaporation.
Open boundaries, interpolation, relaxation and the limited vertical
extent remain important limitations. The cold start has zero suspended
water. Treat the fields only as predictors. In particular the first few
hours lack precipitation from cloud water already present at launch.
The January F08 throughfall diagnostic was negatively correlated with
the measured 20 dBZ footprint. Do not use throughfall as a rain mask.

The new circulation plus water calculation took about 1.8 seconds in
one 18-hour Vibe replay before decoding and rendering. This is separate
from the hourly publisher budget. `r38_water.py` generated 665 paired
thermal feature packs on the M5. The M1 fits broad cloud evolution from
them. The M5 prepares native 3 km samples for a second, independent
radar decoder. Both use a sensor-availability indicator and train with
whole microwave swaths occasionally absent. The additional 06Z and 18Z
calendar has 76 starts, 7,419 valid radar scans from 380 requested site
sequences and one issue missing a complete four-channel satellite scan.
These stress tests use 2025 only.

### 19:35–20:08 UTC · Advect rotation, test the motion of rain separately

The M1 tested a paired cloud-development model on 561 training launches
and 104 development launches. With identical splits, the four-layer budget
reduced the C13 mean absolute error from 5.823 to 5.703 K. Radar fraction
MSE at 20 dBZ rose from .017434 to .017538, and at 35 dBZ from .001354 to
.001374. In the January F08 case the correlation of estimated area with
radar fell from .253 to −.022. Keep this failed rain-area head out of maps.

The next experiment adjusted velocity *before each integration step*.
`pacific_steering.Velocity` learns six smooth 3-hour corrections to the
forecast flow and predicts changes in C13 and C10 separately. The objective
traces the launch measurements through the entire series. `flowWater`
reduced the uncorrected C13/C10 mean absolute errors of 8.186/4.275 K to
7.026/3.632 K using motion alone and 6.732/3.463 K with thermal development.
`flowDry` omits the extra water budget, keeping other moisture sources. It
gave 7.041/3.623 and 6.780/3.458 K. That is a small, mixed difference.
The training inputs withhold ATMS temperature, age and coverage together
on 35% of examples to represent missing swaths.

During some hours the wind stretched the initial thermal evidence into
unrealistically parallel streaks. Two distinct attempts follow.

- `flowGuard` penalizes strong anisotropy and near-folding of the trajectory
  map during training. The development distortion measure fell from .189
  to .071, while thermal errors rose to 6.857/3.532 K. Radar placement
  suffered in the January replay. The contrast diagnostic in
  `cue-flowWater.png` shows the launch, transported and later observed IR,
  decoder-only scores, spectral support, radar and deformation.
- `pacific_balance.Balanced` separates broad steering, rotation and
  divergence. Transport the broad correction with the external wind and
  the absolute vorticity with the **total** wind. Apply convergence,
  small-scale diffusion and limited-area inversion every half hour.
  The physical starting point is the [barotropic vorticity equation](https://hogback.atmos.colostate.edu/rr/groupPIX/stan/cs-thesis.pdf#page=166).
  Relaxation, screening, divergent corrections and cross-level forcing
  are test assumptions. This is a single-layer approximation. The F18
  99th percentile of the largest stretching factor fell from 11.32 to
  8.04 before the M1 adjustment. Some streaks remained.

The M5 trained `waterD` and `dryD` on identical 515 launches, 45,002
site-hour windows and seed 3841 with 104 development launches. Both
excluded direct use of the column probability head. Both kept the
marine forcing, radiosonde and surface analysis, satellite forecast and
available microwave measurements. Only `dryD` zeroed the additional 20
water and lift fields. A third `locationD` experiment adds a spatial loss
on 12 and 36 km scales. It separates prior wet and clear locations, so a
larger diffuse prediction cannot improve this loss by itself. The
previous valid-hour radar scan is training supervision only.

Development measurements from site windows, F04–12, with the same 104
launches. The last column ranks forecast dBZ over each site and hour
at the observed area. All reported false counts use observed <5 dBZ
in the denominator. Sensitivity calibration is by event and lead group.

| Map | FSS33 at 20 | Detection | False per 1,000 | FSS33 at 35 | FSS33 at 45 | Equal-area FSS33 at 20 |
|---|---:|---:|---:|---:|---:|---:|
| r36c | .353 | .498 | 64.08 | .126 | .014 | .710 |
| r37 | .355 | .456 | 53.85 | .124 | .014 | .697 |
| waveSensitive | .460 | .558 | 42.04 | .254 | .028 | .698 |
| waterSame, same cuts as waveSensitive | .462 | .578 | 42.22 | .204 | .008 | .699 |
| waterSense, own calibration | .480 | .545 | 35.71 | .228 | .007 | .699 |

The 45 dBZ event sample has just 1,568 positive grid cells, often
clustered in a few storms. `waveSensitive` had .115 equal-area FSS33
there versus .165 and .242. It filled .283 of observed gaps, compared
with .383 and .294. New 20 dBZ return detection was .317 versus .397
and .330. A better ordinary FSS does not resolve the location or onset
weaknesses. Keep these candidates private.

The following are **separate January case replays** using the 08Z
launch, restricted to covered water in the California box. Every F04–12
observation was available by 20:04 UTC. The controls are the archived
r36c publication and an r37 replay at the identical start. These are
development examples, never independent validation.

| Simulation | Hits at 20 | FSS33 at 20 | False per 1,000 | Fraction of gaps filled | FSS33 at 35 |
|---|---:|---:|---:|---:|---:|
| r36c | 5,547 | .379 | 765.3 | .612 | .111 |
| r37 | 7,620 | .392 | 903.9 | .867 | .102 |
| waveOne, circulation only | 7,827 | .500 | 610.5 | .820 | .149 |
| steerFlow, M1 wind and development | 7,595 | .520 | 496.4 | .586 | .236 |
| balanceRank, half-hour inversion | 7,881 | .534 | 493.3 | .605 | .176 |
| guardRank, distortion regularization | 8,096 | .486 | 655.1 | .595 | .128 |
| rainPrior, separate steering layers | 7,968 | .536 | 500.5 | .658 | .207 |
| rainA, fit steering to successive scans | 7,853 | .519 | 522.7 | .593 | .255 |
| gradA, add curvature correction | 7,797 | .537 | 517.8 | .612 | .199 |
| pvA, coupled upper and lower PV | 7,214 | .541 | 463.2 | .448 | .182 |
| pvRain, PV and trained rain steering | 7,441 | .543 | 484.0 | .505 | .165 |
| locSense, radar location loss | 9,449 | .412 | 924.9 | — | — |

Notice the false alarms still affect **about half** the observed clear
cells in this difficult case. Equal-area FSS33 was .645 for balanceRank
versus .707 and .661. See `case/balanceRank/view.png`. Pressure symbols
use the r37 sea-level pressure forecast, independent of these echoes.
`pacific_rainflow` and `pacific_rain_motion` separate carrier motion of
the precipitation evidence from the higher cloud motion. The M1 fits
wind contributions using pairs of successive radar observations.
Measure the fitted weights against an untrained vertical blend and
the cloud flow. Check the free-running forecasts separately.

For SSD space, `scripts/r38_winds.py` and `r38_infer.py --stream` send
one compressed launch at a time to `r38_transfer.py` on Vibe, with
hashes, issue checks and split restrictions. The M5 holds the compact
`waveD` training predictors. Identical predictor and target manifests
matter when testing extra fields. Keep test-year radar closed.

## Wind, motion and missing overpasses · 20:33 UTC

The 19Z public r37 cycle completed F84 in 3,340.9 seconds. The 20Z run
reported twelve buoy reports in its marine companion. The experiment
continues outside the live path. There is no public r38 activation.

| 104 launches in 2025, F04–12 | 20 FSS33 | 20 detection | 20 false per 1,000 | 35 FSS33 | 45 FSS33 | Equal-area 20 |
|---|---:|---:|---:|---:|---:|---:|
| r36c | .353 | .498 | 64.08 | .126 | .014 | .710 |
| r37 | .355 | .456 | 53.85 | .124 | .014 | .697 |
| flowRank, full field | .496 | .476 | 38.78 | .254 | .024 | .704 |
| balanceRank, full field | .501 | .474 | 38.05 | .251 | .010 | .702 |
| rainNative, full field | .501 | .470 | 37.45 | .241 | .015 | .702 |
| drySame, same cuts as waveSensitive | .459 | .555 | 39.24 | .256 | .007 | .705 |
| drySense | .466 | .539 | 36.39 | .265 | .016 | .704 |
| dryRank | .454 | .572 | 54.12 | .248 | .019 | .707 |
| wetRank | .457 | .573 | 55.79 | .214 | .010 | .702 |
| locSame | .468 | .553 | 37.64 | .227 | .008 | .707 |
| locSense | .474 | .545 | 35.78 | .243 | .022 | .706 |
| dryLocSame | .461 | .555 | 40.17 | .135 | .007 | .701 |
| dryLocSense | .479 | .541 | 35.58 | .250 | .017 | .701 |

Full fields used pairWindB with localRank. Rows below rainNative use
site-window convolutions, including the verification halo, and require
a full-grid rerun. dryD vs waterD and dryLocation vs locationD trained
on the same 515 issues and 45,002 site-hours. The dry arms omit twenty
water-budget predictors with zeros, retaining network size, measured
ATMS features and marine boundaries. Location loss also uses actual
onset and dissipation between consecutive training scans. The standard
cuts and own calibration give different conclusions about strong cores.
For example, dryLocSense 45 dBZ placement fell to .006 at F01–18.
locSense improved 35 dBZ equal-area placement to .539 (.497/.518 in
the controls), but missed many newly forming cores and covered almost
all clear cells in the January storm. Avoid selecting on the first column.

- At F04–12, balanceRank filled .249 of observed gaps, versus .383/.294.
  It retained .307 of last hour's dissipated returns (.455/.390) and
  found only .269 of new ones (.397/.330). dryRank increased the gap
  fraction to .349 and retention to .408. wetRank had .367 and .421.
- The separate 75-start **06/18 UTC clock test** of the identical
  balanceRank definition is offBalanced. F04–12 20 dBZ placement
  .356/.303/.413, detection .258/.178/.375, false coverage
  14.76/10.02/22.74, false share .815/.819/.823. At 35 dBZ
  .205/.088/.171, and 45 dBZ .008/.003/.008. Total 20 dBZ placement
  .370/.329/.446 and false coverage 14.80/10.94/19.71. This **fails**
  the three-per-thousand allowance. Storm mix also differs between
  clocks. Do not attribute this result to microwave coverage alone.
- The M1 fit rainA on 495 training starts with moderate echoes, checked
  against 104 development issues. Epoch four improved a consecutive-scan
  alignment diagnostic to .79489 from .78449 for a fixed vertical
  blend and .76639 for cloud steering. rainLayers without a learned
  residual scored .79249. The new motion moves the localization cue
  separately from the cloud imagery. It did not improve placement of
  moderate returns in a free forecast against balanceRank.
- `pacific_gradient` integrates [virtual-temperature thickness](https://web.ics.purdue.edu/~dchavas/teaching/interactive/layer-thickness.html)
  from marine pressure to the three lower levels. It combines a
  humidity-weighted [gradient wind](https://www.weather.gov/media/zhu/ZHU_Training_Page/Met_Tutorials/Forecasters_Reference_Book_1997.pdf#page=12)
  correction with circulation derived from the observed cloud motion.
  Only the rotational correction enters. No low position is prescribed.
- `pacific_pv` advances two coupled potential vorticity perturbations
  every half hour. See the [two-layer equations](https://pyqg.readthedocs.io/en/stable/equations/notation_twolayer_model.html).
  Use `--wave --coupled` in place of `--wave --balanced`. The mean
  and shear modes have different adjustment radii, with a screened,
  nonperiodic boundary. The lower layer receives no initial cloud
  velocity innovation. Diagnose ascent from the evolving thickness.
  In the 08Z replay the 35 and 45 dBZ FSS33 for pvA were .182 and
  .071. Equal-area 20 dBZ was only .610. Bands became unrealistically
  stretched at longer leads, and the gap improvement cost some hits.
- In `pacific_reservoir` a cold-start signed saturation excess evolves on
  the 3 km grid in separate 850 and 700 hPa flows. The cooling inferred
  from changing IR is an uncertain proxy for a short-lived ascent
  perturbation. Forecast pressure velocity and PV thickness departures
  provide new forcing. The diagnostic 18-hour loop alone took 1.46 s on
  Vibe. In the January storm, too much of the area still developed
  simultaneously in this first pass. Never use the flux as a dBZ mask.

Radar acquisition completed for 1,145 supplementary site sequences
(22,244 valid scans). Rebuild the `storms/waveD` packets after matching
all launches. M5 extendedD includes the new starts. M1 sigAll uses
additional instantaneous training targets. `r38_extra.py` separately
selected 190 new 06/18 UTC starts from 2021–24, including 46 recent
storms, with the remaining 144 selected at random. These are confined
to `train06/`. Never train on `offhours/`. None of the 2026 verification
observations have been used in this investigation.

## 20:53 UTC · A 3 km experiment with two-way local feedback

These are paired 2025 development results. Columns are for F04–12.
A "false" in this table is a forecast of at least 20 dBZ at a cell
measuring less than 5 dBZ. FSS uses a 33 km square neighborhood.
The weather varied between samples. Compare within the same clock set.

| 104 regular starts | 20 FSS | 20 detection | False per 1,000 | 35 FSS | 45 FSS | 20 equal area |
|---|---:|---:|---:|---:|---:|---:|
| r36c | .353 | .498 | 64.08 | .126 | .014 | .710 |
| r37 | .355 | .456 | 53.85 | .124 | .014 | .697 |
| gradientNative | .508 | .472 | 37.08 | .256 | .022 | .707 |
| pvNative | .498 | .473 | 38.20 | .255 | .018 | — |
| dryNativeRank | .500 | .457 | 35.29 | .248 | .012 | — |
| balanceSense | .455 | .578 | 42.23 | .267 | .022 | — |
| extSame | .456 | .595 | 45.18 | .270 | .022 | .702 |
| extSense | .470 | .574 | 39.96 | .263 | .017 | .703 |

- On the full 18 hours, gradientNative scored .503/.252/.019 at
  20/35/45 dBZ. Its equal-area score for 45 dBZ was only .166 against
  .212/.261. pvNative scored .500/.256/.016, with .201 equal-area at
  45 dBZ. The curved wind solution improves some placement metrics while
  missing moderate echoes. In the [California replay](fart-r38-california.png)
  the long, parallel streaks at F12 also reveal excessive stretching.
  The label L identifies a forecast minimum in a restricted offshore box.
  The radar only observes the colored areas in the right column.
- The separate offLoc check on 75 development starts at 06/18 UTC
  scored .416 at 20 dBZ against .356/.303. Detection .476 compared to
  .258/.178. False coverage 19.74 versus 14.76/10.02 violates the cap.
  False share was .779. FSS35 was .315 versus .205/.088. FSS45 was .001
  versus .008/.003. The January 08 UTC case had .942 of measured gaps
  filled by locSense with .195 FSS35. High detection can hide a shield.
- The M5 selected extendedD epoch six on 561 training launches with
  49,011 windows and 104 development launches with 9,123 windows.
  extSame and extSense use the same network with two sets of cuts.
  Overall FSS45 fell from .017 to .002. The extra GOES observations at
  06/18 UTC yielded 182 atmospheric starts out of 190. Radar acquisition
  for these training starts continues. The M1 selected sigAll epoch
  thirteen with .311 correlation for instantaneous thermal image
  contrast versus radar contrast in 3,270 development windows.
- The next trial uses local winds and a pressure disturbance with 150 s
  substeps on a 3 km grid. In each quarter hour, advect a signed water
  surplus, falling drops, lower layer moisture deficit and pressure and
  wind perturbations. Lift produces condensation. Evaporation moistens
  the subcloud layer and produces a pressure rise. Latent warming aloft
  has the opposite effect. Pressure gradients then change convergence
  and subsequent condensation. These are simplified assumptions, with
  bounded wave speeds and feedback in an externally evolving FART
  environment. The scheme is a single active gravity mode with bulk
  reservoirs, not a complete cloud model. Transport and the forced
  boundaries do not conserve global mass. The closed-column unit test
  checks the phase changes separately.
- The first native solver pass cost about 7.3 s on Vibe for all 18 hours,
  excluding the atmospheric solution, launch retrieval and decoder.
  The passive rerun sets both latent coefficients to zero. The
  preliminary January solution broke up some F05 echoes but began with
  too little falling water. In `pacific_hydro` version 2, each radar site
  now moves to the launch time using its actual timestamp. GOES thermal
  channels supply a separate simultaneous bulk water proxy outside coverage.
  There is no forecast precipitation probability or QPF channel in this
  version. FART's atmospheric state still comes from its own column.
  Co-located radar to water conversion assumes an exponential spectrum
  and limits values at 45 dBZ. Hail, bright bands and unknown vertical
  depth make this a noisy estimate. Do not use it for QPF.
- Background reading for these hypotheses includes [drop spectra](https://oaktrust.library.tamu.edu/server/api/core/bitstreams/1221b1dd-3132-4c8c-bca0-f5e5942ca88a/content#page=70),
  [cold pool dynamics](https://cris.leibniz-zmt.de/id/eprint/4695/1/Haerter2020.pdf)
  and [shallow-water theory](https://journals.ametsoc.org/doi/full/10.1175/JAS-D-18-0079.1).
  Neither the numerical choices nor the forecasts have been validated by
  those publications. Build the local library in the private work directory
  with `python -B scripts/r38_build.py "$W/native"`. The C++ source hash
  for this pass is `cad5baef76084971db4afe73f6eb73d8536695ce43f543616d0beb8e20f5fe0a`.

## 20:54–22:11 UTC · What can be checked offshore

All forecast changes here are private. The [California replay](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?test=motion&base=hrrr&obs=ir&h=7)
is an unlisted public illustration of the 1 January 08 UTC start. It
does not switch the operational release. The older `buoys` and `hydro`
views remain selectable. The `motion` option is freshBoth below. Each
folder has its own self-contained GIF with r37 on the left. See
`scripts/r38_loop.py`, `scripts/r38_replay_sensors.py` and
`web/static/fart-radar/r38-20270101/`. The generated artwork stays
on Vibe, outside Git.

- **Comparisons only.** `r38_replay_reference.py` has a separate path for
  the HRRR 08 UTC and RRFS 06 UTC composite reflectivity frames. It reads
  only the reference archives and the shoreline and emits PNGs in
  `visual-only/`. The browser adds the two hours to the RRFS lead. The
  reference maps match valid time. No model feature, mask, label, parameter
  selection, fallback or score is sourced from those models.
- At F07, just 4,958 of 41,320 water cells inside the California box were
  observed by the five-radar archive. A gray area has no evidence of either
  wet or clear conditions. The Pacific picture alone cannot prove that a
  low, rain band or core is in the right place. Radar remains the primary
  check in coverage. NDBC checks pressure and wind at the platforms.
- GOES-18 C13 and C10 show infrared and lower water vapor brightness
  temperatures. Use the actual end time and require an image produced
  by the valid hour. Raw calibrated ATMS channels 16, 17 and 18 supply
  different evidence about the cloud field. They do not measure composite
  reflectivity. The best early view is NOAA-21 at 09:43–09:45 UTC near
  F02. NOAA-20 crossed at 10:40–10:43 near F03. The pass at 20:20 covered
  only a small eastern portion of the map. The display matches each
  footprint to the nearest hour, keeps the quality flags, rejects likely
  land contamination and leaves gaps. Widths are approximate. F02 covers
  about 95% and 68% of the visible water at 88.2 and 165.5 GHz respectively.
  The [NOAA channel table](https://www.star.nesdis.noaa.gov/cris/ATMS_background.php)
  explains the differing nadir beam sizes. Raw observations stay in
  `$W/verification/atms-beams/` for this retrospective check. No pass
  after 08 UTC entered the forecast.

### Mooring pressure and wind

The M1 trained `mooringA` on 40,660 issue times during 2011–24. The
network passes information between 24 NDBC platforms at 11 lags from
one to 25 hours and learns station-to-station pressure differences. It
also reads available GOES thermal and motion inputs from 2021 onward
and ATMS from 2023. The five withheld stations stay out of initialization.
The selected epoch was 14/16. The graph digest is
`779b63a9c0c63e79985ee8b90b86506012de3e0e26d8d99fba7b4fc03f947afe`.

**Before gridding**, on 198,356 paired 2025 station-hours, pressure MAE
fell from 1.360 to 1.002 hPa. In the 4,678 low-pressure pairs it fell from
3.665 to 2.567. Wind vector error on 195,478 pairs dropped from 2.934
to 2.581 m/s and pressure-difference MAE on 270,032 pairs from .861 to
.528 hPa. These are station forecasts. They exclude gridding and the
further surface and upper-air adjustments in the published system.

| M1 ablation | Pressure | Low pressure | Wind | Pressure difference |
|---|---:|---:|---:|---:|
| mooringNoSat, omit imagery | 1.009 | 2.563 | 2.579 | .531 |
| mooringRecent, 2021–24 only | 1.056 | 2.887 | 2.701 | .557 |
| mooringPoint, no contrast loss | .999 | 2.640 | 2.588 | .550 |

Longer station histories helped more than the added satellite inputs in
this experiment. The 1 January 08 UTC launch had California pressure
MAE 4.019 to 2.357 hPa for F01–13. For buoy 46054 at F07 the reported
995.73 compared with 1004.80 and 1000.57 before gridding. The gridded
r37 value was about 1002.3.

**After gridding**, we compared the same private marine column, the
station replacement, then the graph with residual objective analysis
`mooringA-oi1`. The last method uses 170 and 105 km covariance scales
for pressure and winds. On 104 development starts pressure MAE went
2.059 / 1.927 / 1.476, pressure MAE in lows 4.996 / 4.308 / 2.988 and
wind error 3.827 / 3.698 / 3.276. At the five withheld platforms those
numbers were 1.741 / 1.698 / 1.753, 2.570 / 2.456 / 3.140 and
4.054 / 3.950 / 3.778. **Reject the extra pressure correction for now.**
It hurt the withheld lows. In the inspected January 08 UTC case the
result looked much better, an illustration of the risk of choosing a
method from a single storm.

| F01–13, 22 platforms, 286 pairs | r36c | r37 | private column | mooringA | mooringA-oi1 |
|---|---:|---:|---:|---:|---:|
| Pressure MAE, hPa | 1.92 | 2.11 | 2.37 | 1.96 | 1.73 |
| Wind error, m/s | 6.62 | 6.09 | 6.05 | 5.62 | 5.41 |
| Pressure at withheld sites, 65 pairs | 2.22 | 2.07 | 2.36 | 1.96 | 1.81 |
| Wind at withheld sites | 7.48 | 6.60 | 6.50 | 6.30 | 6.52 |

Use `ndbc-v-13.log` for the corrected comparison with consistent wind
units. One inactive station had no 5-day file. The underlying scripts
are `r38_marine_sensors`, `r38_mooring_train`, `r38_mooring_score`,
`r38_mooring_map` and `r38_case_buoys`.

### Radar results and limitations

| 2025, 104 starts, F04–12 | 20 FSS33 | Detection | False per 1,000 | 35 FSS33 | 45 FSS33 | Equal area 20 |
|---|---:|---:|---:|---:|---:|---:|
| r36c | .353 | .498 | 64.08 | .126 | .014 | .710 |
| r37 | .355 | .456 | 53.85 | .124 | .014 | .697 |
| gradRank | .461 | .572 | 55.39 | .254 | .020 | .706 |
| gradSense | .494 | .536 | 32.90 | .276 | .023 | .696 |
| graphNative | .511 | .469 | 36.47 | .254 | .022 | .707 |
| gradLife | .524 | .457 | 34.58 | — | — | — |
| lifeSense | .494 | .528 | 31.95 | — | .009 | — |
| lifeRank | .469 | .580 | 54.73 | .243 | .017 | — |
| hydroFirst, window pilot | .499 | .451 | 25.20 | .171 | .008 | .690 |
| hydroSense, window pilot | .479 | .538 | 29.91 | .199 | .012 | .684 |
| hydroRank, window pilot | .472 | .537 | 36.26 | .207 | .011 | .686 |

- gradRank filled .349 of measured gaps against .294 for r37. gradSense
  filled .256. The graph helped pressure but graphNative detection fell
  short of r36c. Equal-area FSS at 45 dBZ was .161 against .165/.242.
  The r38 window runs include the old background at the map boundary.
- The M1 selected `lifeA` epoch 13 on a five-state transport and transition
  model. 561 training launches, 104 development launches. At 24 km the
  F04–12 relative squared error at 20 dBZ dropped from 1.146 for static
  transport to .765, overlap .374 to .467. F13–18 improved from 1.447 to
  .875, overlap .197 to .330. Adding this broad-scale guidance to 3 km
  forecasts produced mixed results. lifeRank kept .422 of dissipated echoes
  and filled .358 of measured gaps, both worse than .390/.294 for r37.
- The initial 3 km liquid model `liquidA` reached correlations of
  .686/.679/.516/.314 in the M1 collocation test at epoch 8. The
  `--finite-rate` trial with subcloud drop diffusion uses `native-test/`
  and source hash `bb7704d7ffd738cb7589f7bbbeb447a229a3bbf8e7fb7b3722a34fe29051c6bd`.
  See [raindrop evaporation](https://journals.ametsoc.org/view/journals/apme/40/9/1520-0450_2001_040_1607_aasfre_2.0.co_2.xml).
  On the January case, raw liquid fallout discrimination improved from
  .502 to .890 AUC at F01 and .514 to .636 at F03, then fell from .450 to
  .420 at F05 and .418 to .402 at F12. These are flux diagnostics.
  A more physical early flux did not solve late echo placement.
- M5 hydroPilot used 314 training launches, 27,439 windows and the same
  104 evaluation launches, 9,123 windows. The selected epoch 4 is
  `hydroSnap4` with SHA256
  `d45a2fe0aac65be59963bfe47dca5db9893380397b7f97c108fba53f312f5e46`.
  The run ended at epoch 8. The January illustration used localRank on
  this checkpoint. It filled .880 of observed gaps and scored .423 at
  20 dBZ in the California box. The graph scored .540 with .578 gap
  fraction and the graph plus objective analysis .538 with .541.
  M5 hydroFull started with all 743 qualifying training launches,
  64,852 windows and the same development set.
- M1 seedDrift tests two real launch scans, confidence by age and range,
  then learns a bounded wind adjustment before transport of the rain
  fractions. A coarse reflectivity category capped below 35 dBZ cannot
  extinguish a strong conditional tail. The packet builder reads only
  F−1 and F00, independent of later scan availability. It prepared 956
  issue pairs including additional starts without all required features.
  Only 561 training and 104 development launches qualify for this test.

### Deformation southwest of Los Angeles

At 30.85–33.8° N, 123.4–118.6° W, compute the maximum singular value
of the forward or backward parcel map. Rigid rotation has value one.
The January graphA replay had median factors for rain/cloud of 1.09/1.18
at F01, 1.86/2.55 at F07 and 3.01/5.70 at F12. At F12, 51% and 77%
of the respective paths had factors above three. Reusing a single
satellite texture at that deformation stretched it into long streaks.
The local orientation coherence in the F12 diagnostic patch was .537 in
the raw moderate head, .836 in the traced contrast, .782 after decoding,
and .380 for the observed C13. The last number describes cloud texture
only. It cannot establish echo shape.

The `--renewal flow` test uses a larger wind neighborhood in locally
strained flows. `fade` lets launch contrast lose influence with time and
deformation. `both` applies both. None draws shapes or smooths the final
radar picture. On the saved full grid the fraction of active patches
with directional coherence over .82 fell from .454 to .059 at F12 for
`both`. The California coastal F04–12 FSS33 at 20 dBZ also fell from
.540 to .509. Flow alone scored .515, fading alone .539. On the first
two F13–18 hours the combined forecast scored .480 over all five sites
versus .725/.611 for r36c/r37. The corresponding 35 dBZ scores were
.104 versus .711/.602. These early comparisons are a reason to hold the
release. Tests must cover the entire period and other weather regimes.

## 22:14–22:58 UTC · Reproduction, operating cost and placement

The 20Z and 21Z live attempts ran out of time and were withdrawn. The 22Z
attempt uses the original r37 models with two V4 batches when memory
permits. The old and new batch runs on Vibe gave identical results on
19 hours each for both the r37 and r36c branches. The r37 tile durations
summed to 97.13 versus 62.61 seconds, r36c 95.51 versus 58.50. Peak RSS
rose about 467 MiB. See `$W/publishing/`, in particular `paired.py` and
`batch-{trial,reference}.log`. Vibe installed `r37fast` at 22:14:07 UTC.
The operational priority, cadence, 350% service ceiling, 14/15 GiB memory
limits and retention stayed the same. This benchmark covers individual
tiles. No whole-run timing guarantee follows from it.

The next profile, `22-middle.raw`, shows significant time in both
conditions and rendering. A second **runtime-only** candidate,
`r37work`, lets one gust block start even while the history worker is
busy. It requires both the previous overlap option and
`WX_PLAINS_GUST_WORKER=1`. It uses the same memory guard as V4 and
joins both workers before the next fork. In
`$W/publishing/compare-conditions.py` the comparison uses three archived
FART starts, deterministic synthetic physics channels for exercising the
interface, the current gust and QPF networks and 66,616 cells each. All
14 fields had identical bytes on all paths. F13 / F36 / F60 median
condition seconds with a busy history slot were .570 / .598 / .653,
versus .381 / .377 / .412 when an extra slot was available. This is a
partial workload and does not include real history contention. The stage
and rollback checks are in `$W/publishing/gust/`.

### What to measure in addition to equal-area placement

`scripts/r38_rank_audit.py` deliberately passed a spatially constant
forecast to the equal-area check. Given the correct observed event count
in each radar scene, fractional allocation of ties scored .731 / .542 /
.225 at 20 / 35 / 45 dBZ for F04–12. The first two exceed both FART
controls despite having no location information. Continue reporting
equal-area FSS and the actual operating map. Also inspect
`centered_fss33` and `corr33` in new reports. These compare departures
from each site-hour mean and give a uniform field zero covariance.
They cannot rescue a failure on actual coverage, false echoes, or the
ordinary 33 km placement score.

### Development comparisons

Same 104 primary 2025 development launches. The table covers F04–12.
FSS uses a 33 km window, POD is point detection at 20 dBZ and false
coverage counts calls of at least 20 dBZ per 1,000 cells below 5 dBZ.
The first two rows are previous **FART** forecasts. Window screens
must be repeated on the native grid before making a decision.

| Test | FSS20 | POD20 | False / 1,000 | FSS35 | FSS45 |
|---|---:|---:|---:|---:|---:|
| r36c | .353 | .498 | 64.08 | .126 | .014 |
| r37 | .355 | .456 | 53.85 | .124 | .014 |
| graphNative | .511 | .469 | 36.47 | .254 | .022 |
| fadeNative | .501 | .469 | 32.25 | .264 | .032 |
| bothNative | .505 | .468 | 32.52 | .248 | .017 |
| hydroNative | .471 | .549 | 31.77 | .186 | .010 |
| hydroPassive | .471 | .549 | 31.72 | .186 | .011 |
| hydroFinite | .472 | .547 | 31.48 | .184 | .010 |
| fullSense, window | .461 | .549 | 34.43 | .181 | .001 |
| fullRank, window | .423 | .587 | 52.85 | .181 | .006 |
| seedSense, window | .493 | .542 | 33.48 | .278 | .010 |
| seedRank, window | .488 | .541 | 48.40 | .246 | .013 |
| seedBands, window | .480 | .540 | 54.64 | .254 | .017 |
| phaseSeed, native | .480 | .538 | 29.93 | .264 | .010 |

- **Stop simple hydro variants.** Feedback, passive water and finite
  evaporation had similar radar skill. Full M5 hydro training used 743
  launches, selected epoch 3 and stopped at 7. The January case still
  filled most of the coastal gaps. The stronger tails did not recover.
- **M1 radar development.** The primary 24 km relative error at 20 dBZ,
  F04–12, was .7655 without launch radar, .7620 with radar,
  .7588 with adjustable motion only, .7484 with both and .7492 with
  a second tendency correction. The last two forecast-to-observed area
  ratios were 1.145 and 1.098. Preserve the negative result. Explicit
  growth from motion-aligned F−1 and F00 did not by itself lower the
  middle-period error. Only the two initial scans may influence the
  trajectory. A paired radar increment also runs that same network with
  the radar channels absent and applies just the difference in log odds.
- **Different tests can disagree.** With phaseSeed the share of filled
  20 dBZ gaps fell from .383 / .294 to .219 on the 104 starts. In the
  inspected January California box it was .947. On 75 secondary 06/18 UTC
  starts (`phaseClock`), FSS20 was .356 / .303 / .413 and detection
  .258 / .178 / .352. The corresponding false counts were 14.76 /
  10.02 / 9.51. FSS35 was .205 / .088 / .186 and FSS45 .008 / .003 /
  .006. Keep this version private. A better average can hide a broad
  shield in a deep low and weaker core localization.
- **Separate ranks.** `seedBands` uses individual local log-odds
  anomalies at each intensity, with monotone nesting. It recovered
  some 45 dBZ structure on the main window screen. It also filled .322
  of gaps versus .294 for r37 and produced 40.17 versus 36.37 false
  calls per 1,000 in the late band. The January replay `newBands` still
  covered too much coastal water.

### Optional release path

The production code starts observation collection in the existing
publisher pool. Two launch scans per radar are decoded and mapped with
the training decoder. Check issue, scan end and creation timestamps,
the actual radar origins, at least three complete radar pairs, the
GOES thermal history and the release manifest before using them.
Prepare and validate the entire series before applying the first
forecast. Failed preparation keeps r37. The national base remains in the
coastal transition, easing toward the continuation in F17–18. No land
replacement, change to F00 or change to QPF. The existing publisher
still bounds its companion 1 km reflectivity by the composite.

The first Vibe trial re-fetched ten archived radar volumes and all
required GOES measurements in 2.734 s. The privately coupled analysis
matched the archived initial inputs and issued drivers. Atmosphere,
preparation and all 18 leads took 10.87, 9.16 and 6.69 s. Rebuilding the
controls for the test brought wall time to 64.07 s and RSS to about
2 GiB. The M5 replay stores compressed fields. Against Vibe the four
threshold disagreement counts were 366, 426, 47 and 8 over roughly
3.45 million Pacific water cell-hours. This is cross-host repeatability,
not weather accuracy. The first test bundle is a rehearsal, not a
release candidate. Reproduce from the repository root with
`W=data/performance/fart-r38-20270101`, `D=data/performance/fart-r37-20270101`
and the same national environment as the forecast.

```bash
data/plains/env/bin/python -B scripts/r38_check_live.py "$W" "$D" \
  "$W/bundles/phaseSeed" --fetch --validate --compare
```

### January 1, 23:23 UTC · Independent forecast and operating points

The r37fast 22 UTC run made it through F84. The weather publisher reports
3,380.3 s. Its service occupied the slot for 3,385.4 of 3,453 seconds.
At 23:12:39 UTC the idle publisher switched to r37record. The tests of
14 conditions fields at three leads, the old and new manifests, the
isolated recording smoke check and 138 tests passed. The additional slot
is for gusts when the history thread is busy. This change leaves the
forecast weights alone. No r38 code was activated. The extra record is
restricted to 2027010123, never reused as a new issue or an observation.
Check `$W/publishing/record` for activation, identity and rollback.

The M5 and M1 screen used 104 starts in 2025. These rows use the same
F04–12 metrics as above. Window screens reconstruct the final decisions
near coastal radars. They must be followed by a full-resolution test.
The diagnostic named equal area has the constant-field limitation above.

| Screen | FSS20 | POD20 | False / 1,000 | FSS35 | FSS45 |
|---|---:|---:|---:|---:|---:|
| phaseNest | .487 | .512 | 33.72 | .254 | .010 |
| deltaNest | .472 | .511 | 36.35 | .243 | .025 |
| deltaBands | .467 | .501 | 38.44 | .248 | .021 |
| centerNest | .473 | .502 | 34.45 | .235 | .013 |
| stormNest | .462 | .534 | 40.28 | .243 | .025 |
| coreNest | .462 | .534 | 40.28 | .243 | .021 |

Nested calibration counts misses where weaker events have already excluded
a stronger event. Its votes omit successive seasons. It never uses HRRR
or RRFS. The new source model with a centered loss (centerNest) still
missed some strong echoes. deltaBands missed the full-period 45 dBZ
criterion. The deltaNest screen hurt low-pressure detection at 20 dBZ
(.685 / .640 / .576) despite cutting false coverage to 84.27 from
202.85 / 174.70. The separate 06/18 UTC test of the earlier deltaRank
setting (75 launches, deltaClock) found 33.47 versus 14.76 / 10.02
false calls at F04–12, and FSS20 .342 versus .356 / .303. Reject that
setting. Earlier phaseClock preserved the lower false rate on this clock.

At 23:22:40 UTC the deltaNest bundle produced a real-time private 23Z
trajectory from the same initial state as the publisher. The 10 NCR
volumes and ABI history passed their issue checks. r37 reported 18 moored
sites, seven mobile platforms, an F01 warm start and 151 ATMS granules
(61.53% coverage in the publisher diagnostic). No later scans or reference
forecasts were consulted by the decoder. The private simulation took
23.22 s for the atmospheric rebuild and 16.30 s for preparation and
forecasting. Frozen output SHA256
`0c4b2a2afc1a6ad9e398eae3aef392365ceee8ce0695c26e0cebe571f9c2ee2e`.
The earlier archived Vibe run independently matched the 08 UTC
atmosphere and had 1,403 / 1,089 / 129 / 10 disagreements at 5 / 20 /
35 / 45 dBZ versus the compressed Mac calculation over about 3.45 million
water cells and leads. Rebuild, then run the separate comparison only
after the matching national background has arrived.

```bash
W=data/performance/fart-r38-20270101
P=05e00311a059457bc2051e19f8c3664c5b7801592d64113e6616c2d90b22273a
data/plains/env/bin/python -B scripts/r38_current.py "$W" 2027010123 \
  --model "$W/bundles/deltaNest" --pin "$P"
```

The January 08Z case on radar-observed water in the California box
scored F04–12 FSS20 .379 / .392 / .519, with 5,547 / 7,620 / 8,701
hits, 765.31 / 903.93 / 526.92 false calls per 1,000 and gap-fill rates
.612 / .867 / .711. At F13–15 it scored .286 / .184 / .187 and
266.11 / 490.63 / 595.13 false calls. The apparent F12 improvement
in excessive streaks south of Los Angeles does not extend to a reliable
late clearance. Offshore coverage outside the radar mask is unknown.

### 2 January 2027 · development before the reserved comparison

The first private 23Z forecast was preserved at 23:22 UTC. Two additional
forecasts were written at 23:31 and 23:57, before F01 radar became
available. Each has the same frozen 23Z analysis and 10 launch scans.
The recorded r37 fields matched the actual public grid through F18 for
all three. The public 23Z run subsequently failed its F84 deadline.
Its 19 early frames remain in the private archive.

| 23Z forecast | F01 20 dBZ fractions skill | False calls per 1,000 clear | California F01 skill |
|---|---:|---:|---:|
| r36c | .783 | 50.21 | .352 |
| r37 | .774 | 55.37 | .279 |
| deltaNest | .852 | 26.26 | .339 |
| pairedRain | .823 | 29.76 | .527 |
| marineLift | .805 | 23.95 | .257 |

These are single-hour coastal observations. There were few positive cells
inside the smaller box. The [live-launch comparison](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=23&test=renewal&ref=observed&h=1&pause)
lets the reader select the other experiments. The reference panels are
images with matched valid times. Never ingest anything from the visual-only
directory into predictors, selection, targets or verification.

**Development** used a 104-start 2025 sample at 12 UTC, including 28
pressure-selected starts. A second clock with 75 starts from 06/18 UTC
had one low-pressure case. That additional distribution check is important.
A placement improvement on the stormier sample can hide too much rain
on quiet days. All entries here are development results and subject to
selection. FSS uses a 33 km neighborhood. False calls count 20 dBZ or
stronger forecasts over radar bins below 5 dBZ, per 1,000 such bins.

| 2025, F04–12 | FSS20 | Detection | False calls | FSS35 | FSS45 | False calls on second clock |
|---|---:|---:|---:|---:|---:|---:|
| r36c | .353 | .498 | 64.08 | .126 | .014 | 14.76 |
| r37 | .355 | .456 | 53.85 | .124 | .014 | 10.02 |
| deltaNest (nestedNative) | .472 | .511 | 36.36 | .243 | .025 | 22.94 |
| pairedRain (hybridNative) | .476 | .545 | 38.24 | .250 | .021 | 17.20 |
| ridgeRadar (ridgeNative) | .488 | .511 | 31.17 | .279 | .022 | 17.29 |
| marineLift (liftNative) | .497 | .537 | 31.80 | .287 | .037 | 19.11 |
| driftLift (drLiftNative) | .516 | .516 | 28.64 | .296 | .023 | 14.35 |
| swell (swellNative) | .512 | .518 | 26.68 | .290 | .037 | 10.92 |

- M5 fitted a constrained placement correction that uses local spatial
  support from the same launch. The radar-change estimate runs the
  lifecycle network with and without the initial radar pair and uses
  their difference. The M1 trained the alternative lifetime network.
  Using the change only for stronger echoes (pairedRain) lost F01–18
  FSS45, .010 versus .013 and .011. The ridgeRadar, shelfA/B, crisp and
  wallsCore screens explored local minima. shelfClock and crispClock
  had 20.25 and 23.42 false calls, failing the second clock.
- The pressure and moisture correction uses four seasonal omissions
  and takes the median fitted coefficient. Apply before spatial
  placement. The stormLift, marineEdge and rainLift window passes
  looked weaker in California. The first liftNative parallel attempt
  with 78 launches is invalid. Workers could see a partly written JSON
  definition. The shared manifest now uses an atomic hard link and
  checks every worker's definition. The 104-start rerun supersedes it.
- driftRidge, driftCore and driftWalls used the lifetime estimate with
  refitted placement. They struggled at 45 dBZ. driftClock passed the
  false-coverage test at 12.88 but had FSS45 .006 versus .008 and
  .003. driftLift restored primary strong cores but failed the false
  limit on the second clock by 1.33 calls above the allowed increase.
- Both heads now share the decoder and see the same coast, sensors,
  forecast times and marine analysis. In swell, a weak edge fades where
  the estimates disagree. Higher intensity uses the radar change with
  corroboration. A single monotone transfer precedes the coastal blend.
  The primary F04–12 gap-fill rate was .213 versus .383 and .294, and
  the trail rate .306 versus .455 and .390. New echo detection fell
  to .256 versus .397 and .330. Equal-area FSS20 was .688 versus
  .710 and .697. Removing excess rain accounts for some of the gain.
  On the second clock FSS20 was .416 versus .356 and .303, but FSS35
  was .146 versus .205 and .088. FSS45 was .004 versus .008 and .003.
  Among the 75 launches 59 had no observed 45 dBZ event at F04–12.
  A single 15 December start accounted for 23% of the 35 dBZ cells.
- At 08Z in the January case, F04–12 California FSS20 for swell, shoal,
  crest and cleanSeed was .507, .497, .488 and .449, above .379 and
  .392. Their F13–16 skill (.174, .171, .163, .152) was below both
  controls (.289 and .186). They kept coastal precipitation too long.
  The cleanSeed second clock passed 35 dBZ with .206 but lost at 45.
  Never treat a better picture alone as an improvement.
- The 00Z 2 January launch used 18 moored and six mobile platforms,
  FART's own previous F01, 172 ATMS granules (69.87% in the publisher
  diagnostic), GOES-West and 10 radar scans. The private swell forecast
  was saved at 00:22:31 UTC, before any later radar target. The first
  rebuild took 26.26 s for the outer atmosphere plus 19.37 s for the
  Pacific prediction. Its forecast checksum is
  `b4f6b478684842deeeaae2ee1c55d7031b431e32ac0f836d13e619d6f957f727`.
  The bundle pin is
  `f73264c5db5b2362add3e28132f73173bcdb61084cd29d56a25fbda665c70a4f`.
  Both this trajectory and the independent 08Z comparison are reproducible
  under `$W/current/2027010200`, `$W/bundles` and `$W/case`. The
  rounded Mac and full Vibe calculations at 08Z differed in 994, 933, 82
  and 8 threshold classifications at 5, 20, 35 and 45 dBZ, respectively.

### Coastal intensity experiment · 00:41 UTC on 2 January

**Tested before the reserved year**. The 00Z forecasts are archived
at [the comparison page](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=00&test=harbor&ref=rrfs&h=6&pause)
and include the actual r37 and r36c water fields. The four r38 forecasts
were generated independently of the later observations.

| Experiment | UTC saved | Release digest prefix | Frozen forecast digest prefix |
|---|---|---|---|
| swell | 00:22:31 | f73264c5db5b | b4f6b4786848 |
| pulse | 00:25:19 | fb085024c0ad | 5c30c7b61f6f |
| breaker | 00:31:45 | 97c280d924d6 | 0e406f284632 |
| harbor | 00:38:26 | cda432ad1c4e | 70847ff50530 |

The three terminal alternatives share the driftRidge lifetime estimate
and marineLift radar-change estimate. The lifecycle and innovation networks
share one 3 km decoder. A real launch costs one regional trajectory.
All 19 frames of every comparison were cross-checked against the publisher.
F00, land and fields outside the marine mask are invariant by construction
and were checked again in `scripts/r38_current.py`. F17 and F18 transition to
the continuing national background. The reference RRFS 18Z images for the
two later issues matched byte for byte for all 18 overlapping valid times.
The switch between 08Z, 23Z and 00Z is local to this comparison page.
The 08Z case is an inspected replay. Reference images are never loaded
by forecast, fitting or scoring code.

**Negative tests.** The inlet confirmation rule improved the secondary
clock false count to 9.74 but both stronger categories regressed against
r36c. Pulse retained 35 dBZ placement on both clocks, scoring .296 and
.206. F04–12 45 dBZ placement still fell to .0091 and .0058.
Breaker allowed additional growth proportional to the strength above
35 dBZ shared by both estimates. It lost primary F04–12 FSS45 and
secondary F04–12 FSS35 and FSS45. Keep these failures.

**Finding** — The FART water transition takes a weighted mean of dBZ.
This is a geometric mean of linear reflectivity. A core and a weaker
return can lose too much intensity at the coast. A 2025 diagnostic in
the M5 logs `edges-pulseNative.log` found 585 of 1,568 strong 45 dBZ
observations at intermediate weights from 0.5 to below 1. At those
positions pulse recovered 2 strong returns versus 14 for r36c and 8
for r37. Primary F04–12 FSS35 at fully regional points was .308,
up from .093 and .092. Increasing intensity everywhere risks filling
the gaps that the new decoder opens. The diagnostic in
`power-pulseClock.log` showed that a full linear power blend lost
35 dBZ placement against r36c. `scripts/r38_stability.py` checks the
sensitivity to intensity transfer. Its post-blend approximations may
be optimistic. Always regenerate the native fields.

**Harbor** keeps the exact 5, 20 and 35 dBZ footprints of pulse. It
changes intensity only in existing strong cores where both estimates
have rain. It fades toward the arithmetic mean of linear reflectivity
in the overlap, with full weight when both have at least 20 dBZ and
their ordinary blend reaches 40 dBZ. This transition never exceeds the
stronger estimate. The settings file has SHA256
`7d06f55276dd98954e71e4eae43e8eb7c3e72fcc8bea83da3404acda3853353d`.
The full bundle is at `$W/bundles/harbor`. Pin
`cda432ad1c4efd5753b39393481fc39aaf539f835aad4eda92c25c5db02e75d1`.
For the 08Z replay the Vibe and compressed Mac versions disagreed at
1,434 / 1,253 / 82 / 11 classifications across the four thresholds.
The F13–16 overprediction in the coastal case remains.

An isolated, offline rehearsal of the staged package matched the
development Vibe forecast comparison at every lead, with all 19
comparison records identical. Staging location
`data/plains/conus/promotion/r38harbor` has 369 files and 15 companions,
pin `89cb0c3a925c3c9c90dbd80198daa3c7ab9bcb044e70c115a6b65d4b300d98c7`.
Check with `scripts/check_fart_release.py --staged r38harbor --pin ...`.
The first rehearsal by Python path substitution failed because grid
paths are relative to the mounted package. Use the private read-only
mount namespace in `$W/publishing/coast/rehearse.sh`. It runs with
network access disabled and the caller's privileges. The staged test
took 81.07 seconds including the replay of the outer forecast. The
regional part took 44.50 seconds on a busy Vibe. The isolated worktree
test took 64.65 seconds including the outer rebuild. The live guard
requires the complete 18-frame series before using any part of it.

The initial install decision is conditional. Check both 2025 calendars
and require the registered 20 dBZ improvements, the user's false limit
and 35/45 dBZ placement checks. If they pass, compare the unchanged
package once on 2026. There are 108 starts and the following five
already lack atmospheric inputs and controls, recorded before scoring.
They are 17, 25, 27, 29 and 31 December at 00 UTC. Expect 103 paired
launches. Stop on a failed final comparison. Keep the isolated forecast
available for inspection even if the national service stays on r37.

### Final selection at 00:43 UTC on 2 January

The only fixed candidate for the reserved comparison is **harbor**.
This is the model used for the 00Z forecast saved at 00:38:26.
Both full development samples passed the required comparisons in
`scripts/r38_gate.py`. All the following columns use the order
**r36c / r37 / r38 harbor**. Scores are 33 km fractions skill on water
in the coastal radar mask. A score of 1 is perfect.

| 2025 sample | Period | 20 dBZ | 35 dBZ | 45 dBZ | False 20 dBZ per 1,000 clear |
|---|---|---|---|---|---|
| Primary, 104 starts | F04–12 | .353 / .355 / .500 | .126 / .124 / .296 | .01419 / .01437 / .01455 | 64.08 / 53.85 / 29.87 |
| Primary | F01–18 | .347 / .346 / .493 | .122 / .120 / .265 | .0134 / .0115 / .0266 | 51.57 / 42.49 / 25.28 |
| Alternate hours, 75 starts | F04–12 | .356 / .303 / .431 | .20542 / .08773 / .20579 | .0077 / .0027 / .0173 | 14.76 / 10.02 / 12.08 |
| Alternate hours | F01–18 | .370 / .329 / .466 | .124 / .060 / .152 | .00795 / .00381 / .00969 | 14.80 / 10.94 / 11.76 |

At F04–12, 20 dBZ detection was .498 / .456 / .519 and .258 / .178 /
.376. Conventional false-alarm ratios were .823 / .813 / .716 and
.815 / .819 / .752. The primary 20 dBZ equal-area comparison
(.710 / .697 / .699) indicates that much of the benefit is in the area
of rain. The 45 dBZ scores are low enough that a threshold pass by
itself is weak evidence. There were only 267 positive cell-hours at
that threshold on the alternate clock during F04–12.

**Data completeness check before opening the holdout.** The feed audit
accepted 104 primary starts, 74 alternate and all 103 available reserved
starts. In the alternate sample, 17 May 2025 at 18 UTC had missing C13
and C10 imagery at the three-hour lag. A second independent request for
that lag at 00:46 returned insufficient direct brightness coverage again.
Research carries a missing-data mask. The live guard would fall back
to r37. On only the 74 eligible starts, FSS20 stays .431 but FSS35
at F04–12 is .20581 versus .20621 for r36c. Using the live fallback
for the missing pair on the full 75 changes FSS20 to .430, FSS35 to
.20519 vs .20542 and overall FSS45 to .00793 vs .00795. This narrow
margin is fragile. No thresholds, samples or networks were changed.

The 00:43 selection under `$W/final-plan` on Vibe and `logs/final-plan`
on M5 includes all 33 source hashes, both development configuration
hashes, input exclusions, settings and the launch calendar. The three
run manifests are identical with SHA256
`485c19e279f931f126c108f77b98a8e96fa2a7d1863e55703444ca145163cdf7`.
The 2026 calendar has SHA256
`72b4d4a1733d39c6dd97ed9b5aff9169f0d57d418057002c40427cf25f606464`.
Generation on M5 started at 00:46:17 UTC from commit `d79c0c1`.
The presence of observation files and sensor readiness can be audited
without examining the verification scores.

### Reserved r38 result, 2 January 00:51 UTC · Keep r37 on the main map

The six M5 processes finished 103 launches at 00:50. Both the calendar and
network hashes passed. All 1,854 forecast hours were fixed before scoring.
The forecast list is in `$W/final-plan/issued.sha256` with digest
`1ab07471c1c002fd894bb79ceeefb1149a8987e5b67b6a1acdd9181cb44dada3`.
The verification used 3,500 whole-launch bootstrap replicates, all five
NEXRAD sites and the planned 24–135 km water mask. The five known
December absences were the only exclusions. Archive
`$W/scores/r38Final/2026/{scores.npz,report.json,screen.json}`, report hash
`8c9757a8b260bad23a51226393201c407fd525ca4935848f8866fd65f2bfe633`.
The [radar scorecard](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=00&test=harbor&h=6&pause#evaluation)
shows all 18 hours and lets readers select period, region and intensity.
Generate its statistics with `scripts/r38_scorecard.py "$W/scores" verification.json`.

| 20 dBZ, r36c / r37 / r38 | Placement FSS33 | Detection | False share | False / 1,000 clear |
|---|---|---|---|---|
| F01–03 | .551 / .526 / .668 | .421 / .345 / .485 | .714 / .701 / .571 | 29.37 / 21.79 / 12.02 |
| F04–12 | .443 / .424 / .464 | .329 / .283 / .457 | .744 / .725 / .732 | 29.41 / 21.93 / 35.01 |
| F13–18 | .361 / .348 / .402 | .280 / .251 / .316 | .763 / .754 / .733 | 31.27 / 26.24 / 27.27 |
| F01–18 | .431 / .411 / .471 | .327 / .282 / .412 | .745 / .730 / .711 | 30.02 / 23.34 / 28.53 |

- The fixed 2026 candidate **failed** F04–12 false share and false
  coverage, and total false coverage. At F04–12 the paired increase
  over r37 was 13.07 false echoes per 1,000 clear cells (95% interval
  5.99 to 20.53). The limit is 3. The alternative clear-only ratio
  was .665 / .632 / .629, which passes. Preserve both definitions.
- The 20 dBZ detection increase over r37 was 17.4 percentage points
  (95% interval 11.3 to 24.5). The FSS difference of .040 has a
  95% interval of −.018 to .110. For all hours the FSS difference
  of .060 has a 95% interval of .017 to .105. The equal-area FSS33
  during F04–12 was .699 / .685 / .683. Much of the extra detection
  came from forecasting a larger area.
- At F04–12, FSS35 was .121 / .117 / .188 and FSS45 was .008 /
  .011 / .023. The paired intervals for both include zero. Late
  FSS35 fell to .110 against .141 / .123. The 30 low-pressure launches
  improved FSS20 to .536 against .496 / .484, but 31% of radar gaps
  were filled compared with 28% / 25%. Overall the model filled 24.0%
  of radar gaps and left 30.3% of old echoes in place at F04–12.
  The corresponding r37 numbers were 16.2% and 21.2%.
- At MUX the detection increase from .122 to .447 accompanied a jump
  in filled gaps from .053 to .276. At BHX detection fell from .486 to
  .441 while gap filling declined. Do not fit to these individual sites.
  No strong-core skill claim is justified over the open ocean.
- The comparison page is public. The staged publisher `r38harbor` was
  **never activated**. Do not tune or score a replacement on this
  reserved set. The early result is useful but does not qualify the
  F01–18 package for activation.

### New experiment, 2 January at 00:53 UTC · Echo survival

The follow-up asks whether a learned assessment of cloud depth, air
motion, drying and disagreement between the two echo estimates can
preserve the position of rain without filling clear areas. Keep the
original r38 weights fixed, retain the strong-core transition and
leave outside models entirely out of this workflow. Train the new
transition probabilities on 2021–23 and select a checkpoint on 2024.
Those years were also used for earlier networks. Screen on 2025 only.
The first 2026 comparison above stays closed to all further tuning.

Before fetching the additional radar, `scripts/r38_confirmation.py`
froze 85 starts (34 low pressure) with calendar digest
`9e71ebc039a77dd7cb32613ebda1a99e225d1b601d76cd5a5ebde9fe719a718a`.
The separate root is `$W/confirmation` on Vibe and `confirmation/` on M5.
Starts at 00 UTC occur every six days from 4 January 2026 and every
other day under the same lagged pressure rule. All F−1 through F18
radar times are disjoint from those in the first set. Neighboring days
can still share weather systems. This is a further test of generalization
to different days, with no claim of an independent weather year.
Require the existing F04–12 and F01–18 gate on both development clocks
before checking one frozen revision on this sample. No reinterpretation
of the 3 per 1,000 limit or the failed result above. Collate only launch
scans for prediction and quarantine the remaining radar hours.

#### 01:23 UTC · Frozen second candidate, Echo survival

**Question.** Can the network recognize a cloud that will clear and stop
sustaining weak precipitation without losing the cores? The precursor and
the two internal estimates are the same as the Coastal cores trial. No
change to pressure, wind, QPF, snow, land, the national background, radar
F00 or any lead beyond F18. The F01–18 Pacific grid contains 191,580
water points at 3 km. F01 is unchanged relative to Coastal cores. This is
a local correction for weak and moderate rain. It cannot replace a missing
storm, change the track of the low, or add a new intense core.

**Method and repeatability.** The training tree on each Mac is
`r38-20270101`. Run the commands from the repository root within that
tree with the experiment's Python and scientific thread limits.

1. M5, `scripts/r38_confidence_inputs.py . train`, repeated for
   `primary` and `alternate`. Parallel shards use `--shard i n`.
   The module reconstructs the internal atmospheric and rain trajectories
   with the frozen Harbor settings. It saves 86 issued features at 12 km
   including cloud depth and changes, wind, moisture and the agreement
   and coverage of the two 3 km echo fields. There is no radar-site
   identity, geographic coordinate, reference forecast or verifying
   observation in that predictor array. Add 1 h and 3 h differences
   for 24 channels, each based only on forecasts up to the selected lead.
2. M5, `scripts/r38_survival_train.py . --pack`. The aligned NEXRAD
   counts provide supervision. Fit on M1 via
   `scripts/r38_survival_train.py . --fit work/survivalAll/survival.pt`
   using seed 380117, 12 epochs and Metal. 260 launches in 2021–23
   supplied 1,613,091 training examples. The other 110 launches in 2024
   supplied 689,662 validation examples. Epoch 1 achieved the lowest
   validation cross entropy, .429168 against .600101 for fixed frequencies.
   Output classes are dry, recently cleared, weak, newly wet and still
   wet. This loss measures the classifier, not the map.
3. Use `scripts/r38_survival_check.py . work/survivalAll/survival.pt --primary`
   then `scripts/r38_survival_select.py .` on M5. A fast count on the
   primary 2025 sample screened 3,960 operating points. Of these, 555
   passed the shortlist. Take the first by the prespecified ranking.
   The chosen pivot, slope, area penalty and clearing penalty were
   `-1.25 6 0 3`. There is no additional explicit area penalty. The
   network estimates support on 12 km blocks. Masked interpolation
   brings the adjustment back to the original 3 km echoes. A continuous
   monotone mapping adjusts weak intensity with a threshold shift bounded
   between −10 and +7 dBZ and spatial and temporal tapering. Empty cells
   stay empty, and existing returns at or above 35 dBZ stay identical.
4. Reconstruct with `--write primary --name survivalNative --point -1.25 6 0 3`
   and `--write alternate --name survivalClock --point -1.25 6 0 3`.
   The precursor must match the fixed Harbor result at every cell.
   Score with `scripts/r38_verify.py` on the matching root and
   `scripts/r38_gate.py` on each report. Both development clocks passed
   the required middle and full-lead checks, including protection of
   35/45 dBZ FSS. Forty-five and 69 secondary review flags respectively
   remain. The high thresholds have small samples. The development
   archive retains the previously documented missing-history sensitivity.

| F04–12 native, 2025 | FSS20 | POD20 | False share | False / 1,000 | FSS35 | FSS45 |
|---|---:|---:|---:|---:|---:|---:|
| 104 starts, r36c | .353 | .498 | .823 | 64.08 | .126 | .014 |
| Same, r37 | .355 | .456 | .813 | 53.85 | .124 | .014 |
| Same, survivalNative | .507 | .503 | .692 | 24.41 | .296 | .015 |
| Other 75, r36c | .356 | .258 | .815 | 14.76 | .205 | .008 |
| Same, r37 | .303 | .178 | .819 | 10.02 | .088 | .003 |
| Same, survivalClock | .420 | .333 | .726 | 8.51 | .206 | .017 |

**Freeze and exclusion rules.** At 01:22:43 UTC, after both screens
and before loading the separate verification data, Vibe and M5 pinned
`confidence/freeze.json` with SHA256
`838c78d15f189e379400e1bba638679cb590433a57d80023d35787419a989250`.
The network SHA256 is
`2e3a3f958d23721d2234fbf056d29caf1001b42b42913a58d2be0188cef617c3`.
The issue-only process generated 81 paired forecasts on M5. Four starts
on December 24, 26, 28 and 30 lacked the station archive for all methods.
June 15 and August 20 lacked GOES inputs. August 14 had no usable C13
zero lag. These three starts remain in the comparison with exact r37
fallbacks, as required by the live observation guard. No other starts
were substituted. The M5 used 418 radar pairs containing only F−1 and F00.
`scripts/r38_seal.py .` checked the issue clocks, declaration, inventory,
fallbacks, baseline pairs and all forecast shapes before release.
`confirmation/issue.sha256` hashes 163 files. Its own digest
`92b86fb4265640f9ca0002aa70e2a5caf00291f7a657c346eaf2d7bb12285bf9`
matched on both machines. Vibe checked the individual hashes before
joining its quarantined NEXRAD observations at 01:32:28 UTC.

**Prospective issue.** Vibe computed the 01 UTC launches using radar,
satellite and the captured FART atmospheric initialization. The ten
radar scans and GOES packet were saved at 01:14 UTC. Coastal cores
finished at 01:22:21 and Echo survival at 01:23:28. Both have the same
observation identities, marine input signatures and pre-adjustment arrays.
The latter saved all 18 fields and offsets under
`$W/current/2027010201/` before F01. Its issue file digest is
`e3bfa2ce84bae29454ee547a7bb3d1a48d921c0554d04e8418178909f91d6bb8`.
The comparison code reads national backgrounds separately as they
are issued and checks r37 against the actual packed fields. The visual
references were rendered in a separate step after issuance.

**Rehearsal.** Bundle `$W/bundles/survival` SHA256
`b728c0b28582b29f19e4a8973afa54a29028f4e14edfc768f175890ba20180a0`.
Inactive staged snapshot `r38survival`, 372 files and 15 companions,
SHA256 `78e5f66f02d426d9d529bf12819bd771340ee5ea30d6c3504306e85caac28c6a`.
The 08Z archived run with the staged modules, no network, one thread
and read-only mounts took 68.39 s end to end, 34.39 s for integration,
preparation and decoding, with peak RSS 2,030,184 KiB. This excludes a
live observation fetch and does not establish whole-cycle headroom.
The pre-adjustment comparison passed the original CPU/Mac numerical
limits for all 19 frames. The case study uses the exact same stored
precursor for both methods. In the small California box, F04–12 FSS20
rose to .477 versus .392 for r37 and .379 for r36c. At F13–17 it fell to
.154 versus .185 and .288, with 502 false echoes per 1,000 radar-clear
cells versus 315 and 170. Only a fraction of the box is observed.
[Replay with NEXRAD](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/survival/loop.gif).

### 01:35 UTC · Echo survival scored once, two release checks failed

**Decision.** The experiment runs and is public for inspection only.
Keep r37 in the hourly national viewer. Neither the Harbor package nor
the survival package qualifies for activation. Do not fit another version,
change the bounds or pick lead times using either 2026 evaluation sample.
The latter calendar contains 81 starts, 30 classified as low pressure
and 59 on the regular schedule, with overlap between those two groups.
Neither this nor the 103-start evaluation is a head-to-head 2026 test of
the two r38 versions. Each has its own r36c and r37 controls.

| Ocean radar sample | FSS20 | POD20 | False share | Extra per 1,000 vs r37 | FSS35 | FSS45 |
|---|---:|---:|---:|---:|---:|---:|
| F04–12 r36c | .3680 | .2716 | .8057 | +12.007 | .191 | .046 |
| F04–12 r37 | .3315 | .1981 | .7927 | 0 | .183 | .050 |
| F04–12 survivalFinal | .4645 | .4315 | .7131 | **+3.074** | .296 | .061 |
| F01–18 r36c | .4011 | .2909 | .7817 | +9.850 | .226 | .04793 |
| F01–18 r37 | .3620 | .2216 | .7705 | 0 | .184 | .03429 |
| F01–18 survivalFinal | .5088 | .4290 | .6731 | −1.449 | .292 | **.04561** |

- **False coverage.** F04–12 had 392,088 wet cell-hours at or above
  20 dBZ. There were 169,196 hits versus 77,686 for r37. Among 8,858,825
  grid cell-hours below 5 dBZ, the new version had 27,234 more false
  calls than r37. At the user's 3/1,000 limit the maximum was 26,576.
  The observed excess was 658. The threshold applies to the unrounded
  point estimate. It is distinct from the share of forecasts that
  were false, which fell from 79.27% to 71.31%.
- **Cores.** Aggregate 45 dBZ FSS was .04561, below .04793 for r36c.
  Only 46 launches had any qualifying events and three launches supplied
  40.25% of the 4,606 wet cell-hours. The 3,500-launch-resampling interval
  for the change versus r36c was [−.0533, +.0523]. There is no reliable
  superiority claim here. The second classifier cannot move or alter
  existing 35/45 dBZ cores. A stronger core forecast needs a change
  upstream of that correction.
- **Spatial behavior.** F04–12 placement against r37 rose from .2905
  to .4188 at 15 km, .3315 to .4645 at 33 km and .3873 to .5227 at 81 km.
  Within-footprint pattern skill rose from .0314 to .1540. Equal-area
  FSS20 reached .7023, ahead of .6754 for r37 and behind .7088 for r36c.
  Ordinary FSS20 improved at four of five sites. At VBX it fell from
  .150 to .137. MUX and LGX had substantial excess false coverage.
  F04–12 filled gaps rose from 11.0% to 17.2% and trails from 12.8%
  to 18.7% vs r37. Better average skill coexists with spurious rain.
- **Timing.** F01–03 FSS20 .722 versus .531 and 13.75 vs 32.05
  false calls per 1,000 clear cells. F13–18 FSS20 .469 versus .279
  and 20.41 vs 20.29 false calls. Both comparisons use r37. The
  January example still has excessive late rain. No lead-specific
  release was authorized by those aggregate measurements.
- **Temporal sensitivity.** In the independent 81 starts, leaving out
  any one of the 51 populated seven-day blocks kept the F04–12 skill
  advantage over r37 between +.0968 and +.1634. Resampling blocks 5,000
  times gave [+.0369,+.2382] for the change in FSS20 and
  [−3.53,+10.48] for the extra false coverage. The filled-gap increase
  interval was [+.0150,+.1140]. False coverage declined in 35 starts,
  increased in 33 and tied in 13. A few widespread events matter
  disproportionately. No launches were dropped. The script
  `scripts/r38_weekly_audit.py` reads only the original count archive
  and proves the pooled statistics agree with the frozen report.
- **Independent microwave evidence.** Two post-launch NOAA overpasses
  measured brightness temperatures in the Jan 1 08Z case. For channel
  18, the rank correlation of colder temperatures with footprint-mean
  clipped reflectivity for r37 / r38 was .328 / .560 on 950 NOAA-21
  footprints near F02 and .447 / .499 on 583 NOAA-20 footprints near
  F03. The 20 dBZ coverage correlation on the second pass was .433 /
  .414. Mixed results. Neither the pressure center nor an individual
  core is verified by a microwave temperature. See
  `$W/case/survival/pass-diagnostic.json` and `scripts/r38_case_microwave.py`.
- **Reproducibility.** The preserved Vibe results are
  `$W/confirmation/scores/survivalFinal/2026` with the same files under
  `$W/scores/survivalFinal/2026`, plus the weekly `stability.json`
  there. Report SHA256
  `6652f638160d1aab4bd7d27143f59702589dffcae076e7bce9d7ad3a56097e19`.
  Release screen failures were `all/middle/20/false_per_1000` and
  `all/total/45/fss33`, plus 54 secondary review flags. The three raw
  forecasts, three matched radar thresholds used for the decision,
  plus 5 dBZ display diagnostics, are kept separate from external
  forecast imagery. The result is final.

### 01:43–01:49 UTC · Public replay and diagnostics

[01Z comparison](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=01&test=survival&ref=hrrr&h=6&pause)
· [pressure overlay in the original case](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?test=survival&pressure=1&h=9&pause)
· [scorecard](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=01&test=survival&h=6&pause#evaluation).

- The live 01Z comparison has 19 synchronized frames through F18. The
  native issue files matched the published r37 water cells at every
  available hour. The two trials have identical original forecasts,
  observation identities, and 35/45 dBZ cores. The stored issue captured
  rain and pressure separately. F00 matches radar initialization, F01 is
  identical across the two r38 experiments, and no regional change reached
  land or precipitation amounts. FART-only GIFs and static frames are in
  `web/static/fart-radar/r38-20270101/{survival01,harbor01,survival}/`.
  Public preview assets live on Vibe. Source, the comparison page, small
  manifests and anonymized aggregate statistics are in Git. Do not expect
  an empty checkout to contain the rendered weather frames.
- The independent image renderer used HRRR 00 UTC and RRFS 18 UTC at
  leads +1 and +7 to align exactly to the 01Z trial. Only PNGs are
  provided to the page. They were created after the r38 issue. Their
  data have no path to analysis, training, thresholds, scores or fallback.
- `scripts/r38_pressure_replay.py` verifies the pressure grids across
  all 17 case variants. Five coastal radars cover only part of the
  31–38°N, 126–120°W ocean box. The new lines come solely from the
  FART pressure grid, smoothed on water for display. Every 2 hPa a line
  is drawn on the r38 panel only. A marker requires a closed 1 hPa rise,
  minimum component size and no contact with coast or missing data.
  No automatic marker at the lowest pixel of the map. In the 08 UTC
  case at F09 the marked low is 998.4 hPa. The same test found no
  closed offshore low in the 01Z crop. The map cannot infer a low from
  bands or confirm a pressure minimum from imagery. The layer is optional.
- At F09 of the 08Z case, 4,958 out of 41,320 water cells had usable
  radar. In those same cells 14.4% were at least 20 dBZ. Forecast
  fractions were 64.4% for r36c, 82.4% for r37 and 51.9% for r38.
  This remains a major overforecast. The interactive case data are
  computed from completed paired reports via `r38_scorecard.py`
  with `--case-summary`. The separate archive scorecard includes
  the weak 5 dBZ display floor, 20/35/45 dBZ, 15/33/81 km, equal-area
  and centered pattern diagnostics. The FART performance page links
  directly to this section. Live station and training cards are unchanged.
- **Disk.** Only byte-identical research copies were consolidated.
  Verified 2,868 M1 and 578 M5 intermediate NPZ files against Vibe
  by SHA256 immediately before removing their redundant Mac copies.
  Logical size 5,925,199,592 and 2,369,755,295 bytes. The 104
  nonmatching M5 files were retained. Vibe still holds all originals
  at the same relative paths. For a specific rerun, restore the needed
  subset using rsync from `$W/` to the corresponding Mac experiment root,
  filtering by `$W/storage/m1.list` or `m5.list`. Verify against
  `$W/storage/{m1,m5}-matches.json`. Do not synchronize any held-out
  future radar into training. Production retention and training are
  unchanged.
