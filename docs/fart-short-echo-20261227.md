# FART early echo diagnosis · December 27, 2026 UTC

## What changed on Vibe

**r28b adds an optional private observation point at F04–12.** It writes the evolving composite forecast and 1 km field immediately before replacement, together with the sharpened composite. It runs after the sharpening calculation. It does not change model weights, inference, public products, pruning, job budgets or model inputs. The recorder in `pipeline/plains/publish.py` reads three numeric arrays without assigning to any of them. Outside an explicit reservation it does no sample I/O beyond a directory check. It never creates a reservation.

* Vibe published the last r28a issue, 06Z, at 07:06:49. The supervisor finished at 07:06:52 after 3,036.8 s. All 85 times, 153 products, 11,246 nonempty files, the last six listed runs, sample image bytes and point values at F60, F61 and F84 passed. The [late-hour study](fart-moisture-test-plan-20261227.md) also captured all five private F13–17 replays by 07:08:38 UTC.
* The new publisher is from `e797419`. The ten-minute gap between the last issue and the following launch allowed a manual switch at 07:09:52 UTC. Before and after, the release checker verified the full inventory against SHA-256 `c12525804381671e2b7b8cea4cf5f0a6202a4b2a63079a60078909489a418c30`. The only two files different from r28a are the publisher and the service file referring to the new mount. Removing the added recorder function and call gave a syntax tree identical to the prior publisher.
* A private benchmark used all 1,867,520 grid cells for nine leads, comparing all array values before and after sampling. The recorder copied 201,703,734 bytes in total using 0.120 s of elapsed time, with a maximum of 0.019 s for one forecast hour. A reserved folder with write failure, absent directory, wrong issue, duplicate sample, read-only input, insufficient storage or non-live execution is covered by tests. The recorder catches diagnostic failures and writes a warning.
* Only `data/plains/experiments/tracked/20261227{07..19}` was reserved, under a private directory with mode 0700. The 13 issues can use about 2.44 GiB in total. No further writes occur for later dates. Below 32 GiB free it skips the diagnostic entirely. A completed file has mode 0600. It appears by a hard link after a successful write, without replacing any prior sample. Remove these private folders after archiving the paired evidence. They do not count against the six public issues or two downloads. No new service or recurring task was installed.
* To disable sampling, move only unneeded reservations out of `data/plains/experiments/tracked`. For a full rollback, recheck the old and new manifests and use the idle-only procedure with `r28b r28a`. The operator's private files, logs and checks are under `data/performance/fart-moisture-20261227/`. See `stage28b.py`, `swap.py`, `logs/activate-r28b.log`, `logs/verify-r28b-{staged,live}.log`, `logs/echo-sample-timing.txt` and `logs/r28b-domains-2.log`.

## First look using issued maps

`scripts.fart_moisture.short_archive` retains a private link to a limited set of numeric fields, the grid index and run metadata. It records the original public WebP hashes and rendering times. `short_leads` scores a forecast only when it was rendered before the sample time. The persistence baseline holds F00 fixed. The paths for this study are `short/`, `short-observed/` and `truth/` under the same research root. A launch image is an analysis and cannot be counted as a forecast. Composite and 1 km comparisons are separate. The 01 UTC Level II snapshot was recovered by `restore_scans` in research storage, without changing the production cache. The national scoring mask excludes absent radar measurements.

The first six verifying times, 01–06 UTC, gave 21 forecasts from 00–05 UTC. These overlapping windows describe a single weather period. They are useful for finding faults. They cannot establish average forecast accuracy. Scores use 20 dBZ and a 33 km square for the fractions skill score (FSS). A ratio over one indicates too much echo area. The loss rate measures how often a previous correct 20 dBZ forecast disappears even though the measured echo remains at that location. It is measured on cells observed at both hours.

| Lead | Issues | FSS | Hold F00 | Area ratio | West of 105° W, loss rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| F01 | 6 | .745 | .576 | 1.31 | 25% |
| F02 | 5 | .602 | .412 | 1.35 | 33% |
| F03 | 4 | .510 | .317 | 1.41 | 43% |
| F04 | 3 | .480 | .253 | .93 | 64% |
| F05 | 2 | .402 | .213 | .64 | 85% |
| F06 | 1 | .364 | .187 | .72 | 89% |

At F04 the publisher starts sharpening the evolving composite. It uses a 3-by-3 median filter and then a weighted sum in dBZ at F04 and F05. Clear is assigned zero in that sum. If the filtered prior is 27 dBZ at F04 and the new generator shows clear, the result is 18 dBZ. By F06 only the generated image is displayed. The 1 km field is also capped by the final composite. The earlier sky/radar blend already has limited protection for strong echoes. Which of these steps accounts for the observed loss is still open. Preserving more of the prior can increase false alarms and leave echoes in locations that already cleared, so verification must count both.

## Next comparisons

Freeze candidate maps without reading their verifying scans. Compare the published field, raw evolving composite, median-filtered prior and guarded blends on identical radar support. Check 5, 20 and 35 dBZ, premature loss, persistence after clearing, fragmented coverage, F03–06 and F12–13 changes, and consistency with the 1 km field. Keep the physics experiment for later hours separate. Distinguish the real-time case from any reconstructed historical tiles and freeze the selection before opening new radar labels.

## Decision recorded at 07:40:53 UTC, before matching the 2026 images

I selected the `light` rule on 1,101 cases across 269 dates in 2025. The [frozen record](fart-short-lock-20261227.json) has SHA-256 `3bb87a214df7c3d65387b68ed6a6217667901921484decda4d61f4dc7d3b2db6`. It includes the hashes of every forecast method's outputs grouped by case, in two separately hashed indexes on Vibe. The methods and samples were fixed without the paired 2026 targets. No comparator uses another model.

The rule in `scripts/fart_moisture/tracked_blend.py` uses FART's evolving radar and sky forecast for the **same valid hour**. It restores some of the intensity lost during sharpening, accounting for whether FART also expects rain. Part of the correction is applied across an area to retain small variations in intensity. The correction tapers after F06. From F10 onward it cannot change echoes at or above 20 dBZ. A second, weaker bound favors light returns where the tracker, the neighboring cells and local rain support agree. This bound fades out toward F12. No previous-hour image is copied forward. Every 34 dBZ or stronger core keeps the value of the sharpened forecast. No weaker echo can cross that limit. The 1 km field is capped by the updated composite.

* In the 720 F04–09 development cases, at 20 dBZ and 33 km, fractions skill score rose from .5055 to .5281. Critical success index rose from .1913 to .2120. False alarm ratio fell from .7212 to .6935. Equal-area fractions skill rose from .5171 to .5238. The correction reduced the edge count relative to radar from 1.02 to .87. The remaining area bias was 1.33. These are **development scores** after comparing multiple rules.
* At 5 dBZ across F04–12, fractions skill rose from .6251 to .6487. Area bias moved from .77 to .84. False alarm ratio increased from .4507 to .4531. The broader recovery method improved light-echo coverage further but inflated false alarms and filled too many gaps in the private maps. The chosen rule retains the more conservative setting.
* Historical forecasts are reconstructions. Single-site radar lacks overlap from neighboring stations. We replace the outside of each site with an environmental prior, exclude a six-cell interior margin from the comparison and use a reproducible texture seed advected by the available lead's forecast wind. The historical samples lack live adaptation. The input at launch and the verifying radar both have to cover each scored cell. Previous work used dates from the same year for other tests, so a test of actual issued grids is also needed.
* For evaluation, combine 996 cases from v2a and 983 from v2b. The sets have no duplicate site and valid hour. Recompute predictions, require their exact predeclared digests, then apply the common mask. For the primary 20 dBZ F04–09 comparison, resample valid weeks together. Require a positive lower 95% bound for the improvement in 33 km fractions skill and improvement in point estimates for CSI, false alarm ratio and equal-area skill. Check 5 dBZ, higher thresholds, 1 km, months, lead times, area, edges and real-time loss and stale rain. A failed primary test rules out promotion on this comparison.
* The separate national pilot uses the reserved 07–19 UTC issues and only hours whose blind predictions precede verification. The 07Z inputs are available and unscored at this checkpoint. Cases from the same event cannot establish average skill.

Reproduction uses `tracked_cases`, `tracked_weather`, `tracked_grid`, `tracked_score` for 2025, then `tracked_lock` on the two forecast-only cohorts, `tracked_labels` on the M1 and `tracked_verify` on Vibe. The private root is `data/performance/fart-moisture-20261227/preblend`. The historical baseline is labeled `public` in these files. It reproduces the publication algorithm on the historical inputs.

## 2026 historical confirmation at 07:44 UTC

The [decision](fart-short-lock-20261227.json) was on GitHub at `01923df` before the M1 extracted either set of radar labels. Both forecast indexes matched on Vibe, all 1,979 per-case predictions reproduced the sealed values and there were no duplicate site–hour pairs. [Numerical results and paired intervals](fart-short-results-20261227.json) include the counts in the order of eligible cells, observed echo, forecast echo and hits. The raw results in `preblend/confirmation.npz` have SHA-256 `8caeb0c5b8608ccd36971ff5f4e82143ea48d995c59da7980cf77d1bc6283fea`.

The primary check passed on 1,324 F04–09 cases and 6,904,867 measured cells. The 95% intervals use 3,000 paired draws by valid week. Cells are spatially dependent, and several lead hours can cover the same event.

| Composite at 20 dBZ | Current | Recovery | Paired change |
| --- | ---: | ---: | ---: |
| Fractions skill at 33 km | .5051 | .5266 | +.0214 [.0095, .0335] |
| Critical success index | .1963 | .2124 | +.0162 [.0089, .0238] |
| False alarm ratio | .6949 | .6651 | −.0299 [−.0377, −.0211] |
| Detection rate | .3549 | .3674 | +.0125 |
| Forecast / measured area | 1.1633 | 1.0971 | −.0663 |
| Edge count / observed | .9277 | .7881 | −.1396 |
| Fractions skill after matching areas | .5228 | .5319 | +.0090 |

* At equal area, the correction made 114,607 hits compared with 112,804 across the same total of 344,332 active cells per method. Both evaluation groups improved in 33 km fractions skill, by .0311 and .0142. All four seasonal groups improved on that measure, with only .0035 gain in summer. At 1 km altitude the F04–09 improvement was .0218 [.0086, .0363]. Counts at 35 and 45 dBZ were unchanged.
* F05 and F06 show the clearest gains, .0383 and .0411. F04 lost .0026 and its false alarm ratio went up .0149. F07 lost .0083 in fractions skill and .0251 in detection even as its false alarm ratio decreased .0335. Echo outlines are less detailed overall. At 5 dBZ across F04–11 skill improved from .6216 to .6494, but false alarm ratio increased .0040 [.0006, .0074]. The change is visible and has tradeoffs. Do not select or retune individual hours against these outcomes.
* The national blind pilot began at 07:43 UTC. All nine 07Z input samples exactly matched both numerical published fields. Each recovery forecast was saved before its target, including the first one valid at 11 UTC. The median cost on the full 1,867,520 cells was 0.305 s per lead, maximum 0.392 s. This timing excludes controls, checks and disk I/O. The pilot is a private comparison. Existing public products and model inputs remain unchanged.
* `tracked_issue` stores per-hour forecasts and signatures in `tracked-issue/<stamp>`. `tracked_actual` requires those hashes, a complete issue, matching input arrays, observations on consecutive hours and an independently identical public score from `short_leads`. On cells where both methods correctly had an echo in the previous hour, compare loss after continuing rain and stale returns after clearing. On previously correct clear cells compare initiation and persistent dry weather. A missing measurement is excluded.

## Measuring the national pilot

The [paired report](../scripts/fart_moisture/tracked_report.py) expects every eligible observation through the chosen hour. Use `tracked_actual` on an observed hour after the public comparison from `short_leads` has finished. It rechecks the published numerical arrays and scores, target times, original pre-issue hashes and the 35 dBZ intensity limit. The report groups launches separately from observation times. At 23 UTC the schedule has 81 overlapping pairs from 13 launches and 13 distinct verifying times. The main F04–09 group contains 63 pairs. One event cannot supply an independent estimate of long-term skill.

At 11 UTC only the 07Z F04 pair was available. With 103 radars, 20 dBZ composite detection went from 50.44% to 55.96%, the false alarm ratio rose from 56.99% to 58.71% and the 33 km fractions skill score changed from .6512 to .6537. The candidate lost 6.60 percentage points fewer continuing echoes but retained 4.48 points more after clearing on previously correct hits. At 1 km the same skill score slipped from .6546 to .6483. Keep the prototype private and continue scoring without changing the chosen method.
