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
