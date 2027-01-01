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
