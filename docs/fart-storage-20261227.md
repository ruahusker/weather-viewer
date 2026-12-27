# Vibe disk audit · 27 December 2026

At 12:01 UTC the ext4 filesystem used about 810 GiB, with 157 GiB available to applications. Reported use was 84%, reaching 85% as forecasts continued. Inodes were at 4%. No large unlinked data file was holding disk space open. Map and forecast storage grows during each cycle and shrinks after the normal rotation.

## Attribution

The following are approximate allocated sizes in GiB. A joint traversal counted each file only once, visiting production paths first. Adding the apparent sizes of individual directories would double count hard links.

| Location under `data/` | GiB | Notes |
| --- | ---: | --- |
| `rendered/` | 281 | 56 GFS, 52 FART, 37 RRFS, plus other models, radar and satellite |
| `plains/` | 157 | 81 numerical grids while 11Z was running, 20 national model files, 19 training |
| `performance/` | 76 | About 44 incremental GiB from the December 27 study before cleanup |
| `grib_cache/` | 74 | Two distinct initialization times for each of 13 model caches |
| `global-upgrade-20261216/` | 8.5 | Predominantly the retained prior maps |
| `radar_cache/`, `satellite_cache/` | 10.4 | Operational inputs |
| `meteogram_cache/`, `regrid_cache/` | 7.0 | Operational caches |

The repository and data together occupied about 617 GiB. All public models retained six completed runs. FART had six completed runs plus a seventh in progress. The full 10Z run had about 12 GiB of grids and 7.6 GiB of images. Keeping six issues makes the size of the visible archive significant even with pruning working correctly. Only the selected rotation is in force. Leave it at six displayed and two downloaded. The roughly 14 GiB of October benchmarking files include test fixtures, outputs and caches. No older experiments, upgrade backups or other Vibe projects were removed.

## What was released

The scratch files in `data/performance/fart-moisture-20261227/issued/` were references to the original grids. After the public copies expired, those links kept the data on disk. They had already been used to create the privately sealed forecasts, balloon checks where applicable, and echo handover comparisons. Hourly verification reads the much smaller saved predictions plus the original reflectivity. New short-lead test issues use [a limited parameter list](../scripts/fart_moisture/short_archive.py).

At 12:05 UTC, removed 373 redundant file names from the private working copies of 26 December 15Z, 19Z and 23Z, and 27 December 00Z through 04Z. Unique allocation released was **17.917 GiB**. Also removed 147 private names for 05Z, 06Z and 08Z. These still had public links, so their immediate contribution to savings was zero. Dropping those private references allows about 17 GiB to expire during normal public rotation. Some small verification files retain their own links.

The cleanup retained exact radar grids and metadata, short-lead snapshots, all sealed predictions and checksums, all training inputs and fits, all scoring and flight observations and all live releases. The retired copies cannot be used for an arbitrary new full atmospheric replay after public expiry. The 07Z, 09Z and 10Z working sets were left in place temporarily for specific national tests. Reassess them after those tests.

At 12:05:19 the measured space available was 183,512,928,256 bytes (170.9 GiB), or 83% used. Independent checks after removal confirmed the retained ten- through twelve-hour reflectivity and the original seals for all 107 affected private forecasts. The public links still resolved to the same files. The audit and its one-time, path-restricted cleanup receipts are in `data/performance/space-20261227T1201/`. No scheduled deletion was installed.

## Rotation and Monitor · 12:12 UTC

The 11Z forecast completed at 12:08:40 UTC. The publisher retired 05Z maps and grids. All six selectable runs had complete maps. This released another roughly 18 GiB during normal rotation. At 12:09:05 UTC the host had 201,050,071,040 bytes available (187.2 GiB), 81% used. Expect this number to vary with incoming data. Later runs still have to coexist with six prior runs while the forecast is being processed.

The old Monitor counted hard links within each directory but lost that information between categories. If an experimental snapshot shared a grid with a live run, it could count the same bytes in two rows. The overall gauge always came from the operating system. The revised [disk inventory](../web/disk_usage.py) uses one record of shared files for the entire traversal, checks allocated blocks where available, ignores symlinks, and counts the operational paths first. Expired research references become research bytes on the next scan.

At 12:11 UTC the total differed from a single pass of `du -sx -B1 data logs` by 0.02%. Small differences are expected from directory overhead and data changing between two scans. The Monitor file breakdown covers weather data and logs. The gauge also includes everything else on the host.

Vibe reloaded the two API workers using the supervisor's HUP handler at 12:11:47 UTC. No publisher restart was needed. Commit `08f96f3` records the disk changes separately from older local API changes. The [live storage table](https://www.vibeprojects.us/wx/monitor#disk-breakdown) showed FART forecasts 116.4, archives and work 76.6, experiments 40.7, and other tests and benchmarks 17.3 GiB. The experiments row includes earlier FART studies. The shared dashboard file is unchanged. The Vibe extension adds the two rows.

Tests passed in `tests.test_monitor_storage`, `tests.test_performance`, `tests.test_regressions` and `tests.test_plains_monitor` (114 combined), plus 94 frontend tests. A public browser check found all 15 lines including the total, with no overlapping values or page exceptions on desktop or iPhone-sized emulation. See `check.json`, `monitor.png` and `phone.png` in the audit folder.

## Remaining private copies · 13:54 UTC

The [late radar trial](fart-reflectivity-decision.md#decision-on-reserved-radar) ended in a hold. There was no need for a national replay. The final cleanup released 150 private names from the 07Z, 09Z and 10Z working sets. Those names referenced 144 different files. All remained accessible by their original public paths with unchanged sizes and identities. **Zero additional space was reclaimed immediately.** Of the 17.68 GiB of underlying allocation, 17.15 GiB now has only the operational link and can expire on schedule. Other saved snapshots still share the remainder.

The seven private trial frames that used these releases, the F10–12 radar grids, short-range receipts and all issued trial checksums passed a second verification after the removal. See `data/performance/space-20261227T1201/batch-c.json` and `batch-c-verify.log` on Vibe. As with the earlier retirement, an unrestricted historical reconstruction of these runs will require other source data after normal expiry. The registered forecast and radar comparison files are separate and remain available.

At 13:54 UTC the host was 85% used, with about 150 GiB available. The 13Z cycle was still being rendered. No live product, public cycle, learning archive or retention setting was changed.

At 14:11:12 UTC the normal 13Z publication retired the public 07Z maps and grids. The public listing and both directories then contained the same six complete runs, 08Z through 13Z. The retained private checks passed again after this rotation. At 14:11:26 UTC Vibe had 186.6 GiB available, 81% used. The change since 13:54 includes other weather data rotation as well. It cannot be attributed entirely to the private cleanup.
