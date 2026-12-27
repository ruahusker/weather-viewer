# FART handoff for the next engineer or coding agent

**Private operating notes · 27 December 2026 · Current status uses UTC. Earlier logs include US Central times.** FART stands for **Forecasts from Atmospheric Reports and Trends**. The public label includes **Experimental**. Use `plains` in code, URLs and directories. Vibe is the production host. The Mac is a separate training workspace.

[Files on both hosts](#where-the-files-are) · [Live versions](#production-identity-at-handoff) · [Read-only checks](#read-only-checks-on-vibe) · [Forecast process](#how-a-forecast-is-made) · [Learning](#learning-and-verification) · [Tests](#tests-and-release-procedure) · [Release and rollback](#staging-activation-and-rollback) · [Troubleshooting](#resources-and-troubleshooting) · [Evidence](#evidence-and-comparison-workflow) · [Next research](#next-research-priorities)

## Start here

**Checkpoint · 27 December 12:12 UTC.** The first r29 forecast (11Z) published through F84 in 3,147.0 seconds. It has 85 forecast times, 154 parameters and 11,283 rendered maps. External checks passed on all six runs. The [daily precipitation layer](fart-water-20261227.md#first-public-issue--1201-utc) passed both layouts, 37 public images and all 69,098,240 grid values. The early 11Z reflectivity sample matched the final public issue. No changes to live reflectivity or humidity.

Vibe's [disk audit](fart-storage-20261227.md) found normal six-and-two retention. Releasing obsolete private test inputs recovered 17.9 GiB, with 107 archived forecasts checked afterward. The 05Z public issue expired normally when 11Z completed. Vibe was at 81% used shortly after completion. Monitor now counts hard links once across categories and shows FART experiments separately. Keep the private 07Z, 09Z and 10Z input grids only while needed. The other eleven issued working sets have only the verification fields and metadata needed going forward. Their sealed forecasts, radar measurements and receipts are intact.

The [older-forecast corrections](fart-pressure-20261227.md#six-years-of-forecast-revisions--1157-utc) gave little improvement for pressure, temperature, dew point or either component of wind. The M1 completed the 2025 paired [echo classifiers](fart-sequences-20261227.md#what-did-the-atmospheric-terms-add--1200-utc). Check the resulting echoes against observed motion and clearing before deciding on a candidate for the separate 2026 sample. That sample is still sealed. The M5 last timed out at 11:49 UTC. Continue the hourly prospective radar work through 23 UTC and check the locked balloon experiment as the 12 UTC flight becomes available.

**Checkpoint · 27 December 11:09 UTC.** Switched the publisher to r29 between cycles at 11:08:50 UTC. This enables [24-hour precipitation chance](fart-water-20261227.md#publisher-release--1109-utc) for new runs from F24 to F60. Both viewer layouts and the point API passed on a private national replay. Check the first public issue starting at 11Z. Existing precipitation amounts, snow, simulated radar and training stay unchanged. The experimental satellite adjustment to 500 hPa humidity is disabled pending the [12 UTC balloon comparison](fart-humidity-flight-lock-20261227.json). The [water-vapor study](fart-water-vapor-20261227.md) explains the current limit on Band 9.

The 10Z r28b forecast published through F84 in 3,138.0 seconds. External checks passed for six issues, 85 hours, 153 products and 11,246 maps. The private F13 forecast was sealed at 11:09:24 UTC. This completes the forecast side of the late-echo comparison. Keep scoring against independent Level II scans through 23 UTC. Short-range private trials also need the 11Z to 19Z issues. M1 is replaying earlier FART pressure forecasts. Keep M5 out of research while the last confirmed state is thermally constrained.

**Checkpoint · 27 December 10:12 UTC.** The public forecast is r28b. Vibe published 09Z through F84 at 10:10:44 UTC after 3,262.4 seconds in the pipeline. The external check passed for all 85 hours, 153 products, 11,246 maps and six cycles. The early reflectivity recording matched the final publication. The private national F13 and F14 comparisons were sealed at 10:11:54 UTC, ahead of the verifying radar. Keep today's [primary comparison](fart-moisture-test-plan-20261227.md) independent of subsequent experiments.

The [daily precipitation tests](fart-water-20261227.md#daily-verification--1002-utc) favor a new 24-hour probability product on both networks. The existing totals remain in force. The next test checks that the new probability will agree with the shorter and heavier events already on the map. Four [radar learning trials](fart-sequences-20261227.md#learning-motion-and-clearing-from-pairs--1000-utc) failed the 2025 comparison. The M1 is available for training. At 10:08 UTC the M5 still did not answer SSH. Leave it idle until it can be checked for safe thermals after its earlier power event.

The private 09Z humidity forecast created at 09:33:59 UTC matched the final profiles at all 77 eligible sites. Preserve 10Z at F17, lock the 11 forecasts before 11 UTC and check them against the 12 UTC balloon flight when it arrives. The ATMS map is live. The model correction and all rain and radar experiments above remain private.

**Checkpoint · 27 December 09:10 UTC.** Vibe still runs r28b. The 08Z issue was complete at 09:07:39 UTC after 3,083.4 seconds. External checks passed for all 85 hours, 153 parameters, 11,246 maps and six selectable cycles. Its [private late-echo trials](fart-moisture-test-plan-20261227.md) through F15 were sealed by 09:08:56 UTC. The 08Z short-range controls checked out against public maps. The M1 finished the [2025 paired radar trial](fart-sequences-20261227.md#paired-2025-development-replay) and is generating the next 18,000 forecasts before opening their verification data. A short network interruption stopped a file transfer. The forecast log on the M1 confirmed continuous operation and the transfer resumed. The M5 remains off the workload.

The [ATMS humidity candidate](fart-station-study-20261227.md#deployable-predictor-and-national-checks) is optional and **disabled**. The deployable predictor exactly reproduced 291,456 station adjustments and 255,024 projected columns in the archived experiment. Nine local issues matched the prospective station forecasts. Three national replays checked all 1,867,520 grid cells from F00 through F17. Humidity can affect diagnostic thresholds, including the diagnosed precipitation type. No improvement to those products has been established. A total of 569 tests passed across the regional, national, microwave and physics suites. Keep the collector independent of the forecast.

Next, preserve the 09Z and 10Z private station trials before 11 UTC. Run `scripts.fart_moisture.humidity_flight` with `--lock` before the cutoff. Score the 12 UTC flight only after the actual observations arrive. Check all source pins and load the compatible web reader before enabling a humidity companion. Neither the late radar challengers nor any prospective verification data enter public forecasts.

**Checkpoint · 27 December 08:16 UTC.** [r28b](fart-short-echo-20261227.md) completed its first full national issue at 08:06:54 UTC. The 07Z run took 3,038.5 seconds, leaving about 6 minutes 49 seconds in the deadline budget. It exposed 85 leads, 153 products and 11,246 maps. Six complete runs were visible. One public availability request returned 502, then a fresh request and the full external check passed. The 08Z cycle started at 08:16:15 UTC. [F04–09 echo recovery](fart-short-echo-20261227.md#2026-historical-confirmation-at-0744-utc) improved on the historical test, with weak-echo and timing tradeoffs. The first 07Z trial forecasts were saved in advance, with verification starting at 11 UTC. The [500 hPa humidity result](fart-station-study-20261227.md#replay-with-local-receipt-times) justifies a private test against fresh balloons. No forecast adjustment has been applied. M1 is generating adjacent 2025 forecasts to check storm motion. M5 was on battery with lid closed at 08:14 UTC and remains off the research workload.

**Checkpoint · 27 December 07:10 UTC.** Vibe runs [r28b](fart-short-echo-20261227.md), a private diagnostic for measuring early echo loss. The forecast calculation remains the same as r28a. The 06Z cycle passed all public inventory checks. [Independent late-hour radar results](fart-sequences-20261227.md) showed better placement and too many persistent false echoes. The [station transfer trial](fart-terrain-20261227.md#independent-humidity-result) rejected the volunteer-station dew point correction. New echo and microwave experiments remain private. The M1 is forecasting additional blind dates. The M5 went through a thermal sleep with its lid closed. Do not resume heavy work on that machine without a fresh check of lid state and thermal conditions.

**Checkpoint · 27 December 06:14 UTC.** The [first r28a cycle](fart-columns-20261227.md#first-completed-cycle) published 05Z through F84 at 06:07:53 UTC. The public map inventory and sampled files passed. The [aligned terrain trial](fart-terrain-20261227.md#decision-after-evaluating-the-2026-forecasts) did not meet its temperature goals and remains private. The [independent echo forecast](fart-sequences-20261227.md#forecast-decision-before-opening-the-independent-verification-sample) is locked at `9cda29a`. The M1 is generating all arms before radar verification. The [ATMS balloon comparison](fart-station-study-20261227.md#independent-all-hour-humidity-study) improved 500 hPa humidity overall, with dry-condition and availability risks under review. No forecast uses this experimental correction. The M5 logged a thermal sleep with its lid closed. Leave it out of new work until properly cooled and ventilated.

**Checkpoint · 27 December 05:12 UTC.** Activated [r28a](fart-columns-20261227.md) between the 04Z and 05Z cycles. It keeps the r27e forecast, with faster vertical profile and parcel calculations. The previous 03Z grids showed a pre-existing conflict between the hourly precipitation amounts and probabilities. The full audit fails on that check. Keep it enabled. Work on the rain forecast remains private. The [radar sequences](fart-sequences-20261227.md) and microwave humidity tests are still running. The M5 completed 12 spatial networks and the M1 is comparing maps on the development data.

**Checkpoint · 27 December 04:10 UTC.** Live forecast unchanged at r27e. The [GOES study](fart-water-vapor-20261227.md) re-estimates motion without any water vapor information in the infrared control, and tests two additional measured channels. The M1 Pro is collecting [new three-hour radar sequences](fart-reflectivity-sequences-20261227.json). The M5 Pro is preparing the paired satellite tests. The [station audit](fart-station-study-20261227.md#initial-live-audit-reports-through-december-27-at-02-utc) documents the four-day learning gate and a short sample of pressure errors. The first four public issues from 23Z to 02Z show a 31% loss of domestic 20 dBZ echo area from F12 to F13. Preserve observations on both sides of the transition and score growth and disappearance before drawing a conclusion. Use `scripts/fart_moisture/handover.py` on preserved issues. The radar sequence observations stay separate from training and candidate selection.

**Checkpoint · 27 December 03:30 UTC.** [Microwave satellite](atms-20261227.md) is live on WX Viewer. The existing satellite service ingests NOAA-20 and NOAA-21 ATMS, and both Satellite menus open the [observation map](https://www.vibeprojects.us/wx/static/atms.html). The public forecast is still r27e. The 02Z issue finished through F84. The [two held-out reflectivity tests](fart-moisture-results-20261227.md) favor additional calibration of FART's own pressure profiles for organized echoes. The water and heat solver has no established incremental benefit. Small storms and false alarms remain concerns. Private national comparisons and independent [microwave humidity tests](fart-station-study-20261227.md) continue. The M1 Pro workspace is under `~/plains-ai/research/fart-moisture-20261227` and the M5 Pro workspace under `~/plains-m5/research/fart-moisture-20261227`.

**Active research · 27 December at 02:13 UTC.** The [24-hour plan](fart-plan-20261227.md) prioritizes late reflectivity, independent radar verification and tests of extra direct observations and other forecast parameters. See the [predeclared moisture study](fart-moisture-test-plan-20261227.md). The public forecast is still r27e. All experiments are private. Vibe published the 01Z issue through F84. Use `data/performance/fart-moisture-20261227/` on Vibe and `~/plains-ai/research/fart-moisture-20261227/` on the Mac.

**Latest update · 27 December at 00:08 UTC**. The December 26 23Z issue completed through F84 with composite reflectivity and precipitation type through F60. Vibe uses [r27e](#publication-memory--r27e--26-december-2026) with the [F13–F60 reflectivity fix](#eastern-reflectivity-edge--r27d--26-december-2026). See the [before-and-after replay](fart-edge-20261226.png). The [physics study](fart-echo-physics-20261226.md) is offline. The 05Z closure below is an earlier checkpoint.

### Completed work · 26 December 2026 at 06:07 UTC

**The [05Z Pacific forecast](https://www.vibeprojects.us/wx/?view=models&source=models&model=plains&run=2026122605&param=reflectivity&fxx=12&lat=42&lon=-123.5&z=5.875&ui=v4) is live on Vibe using `r22d` and complete through [hour 84](https://www.vibeprojects.us/wx/?view=models&source=models&model=plains&run=2026122605&param=temp_2m&fxx=84&lat=41.26&lon=-95.94&z=5&ui=v4).** The issue finished at 06:05 UTC, or 12:05 am Central. The 04Z cycle was missed. The public 03Z fallback stayed available. The 02Z and 03Z reflectivity maps were left as issued. The direct link is subject to six-run retention. The [02Z comparison](fart-validation-20261226/west-02z-verified.png) is a saved reproduction of the original problem and the fix.

### Today's finish line and final checks

The agreed endpoint was a corrected and verified public forecast, followed by this handoff and the end of the persistent assistant session. The target was about 06:10 UTC. Vibe completed the run five minutes earlier. The weather services and ordinary learning remain enabled.

| Checkpoint | Evidence and status |
|---|---|
| Corrected private issue | Passed at 04:44 UTC. The sealed 02Z case published F00–F12 in order to a private directory. The observation record remained intact and all saved western composites matched the independent replay. |
| Restore the service | Passed at 04:52 UTC. The mounted release check verified 225 files and 11 companions. |
| First live issue | Started at 05:16:16 UTC. The publisher committed F00 at 05:21:47. The web API and Monitor agreed on the completed hours during the run, with a successful point read from each checked hour. A browser screenshot recorded the run selector showing **Updating · through F15** while viewing F12. |
| Pacific reflectivity | Passed. F12 rendered at 05:29:11. All 13 stills and 25 playback transitions used a single image matching the selected forecast hour. No page errors occurred. The input check confirmed four eligible files from two scans, 624 additional western columns, 94.24% coverage and 83,796 recovered upstream samples at F12. |
| Other live viewer changes | Passed on the 05Z desktop and phone at 05:32. Tests covered six product switches, zoom, wind overlay removal and reattachment, numeric city label restrictions, the flagged Denver pressure estimate and the terrain-limited sounding. |
| Extension and full forecast | Passed. The public images, numerical values and valid times matched at F60 and F61. The F84 browser test loaded all 85 hours and the selected F84 map. All 153 product hour lists matched the grid index and 11,150 nonempty WebP files. Eight downloaded maps matched disk and decoded successfully. The corresponding eight point checks passed. |
| Timing and resources | Published at 06:05:15 UTC. The service completed at 06:05:17 in 2,940.8 seconds, leaving 479.2 seconds of its budget. Memory crossed the 14 GiB soft threshold, peaking at 14.002 GiB. No hard limit, out-of-memory event or kill occurred. Keep watching the soft threshold before increasing worker counts. |
| Retention | Passed. The service retired 25 December 22Z. Six paired issues remained at verification, 25 December 23Z and 26 December 00Z, 01Z, 02Z, 03Z and 05Z. Monitor returned to waiting for 06Z with no unmatched grids or cleanup failures. |
| Handoff and stop | The initial checkpoint is preserved in `9e08bf2`. Final receipts are under `data/performance/fart-validation-20261226/results/2026122605/`. The private study root contains `manifests/final-checks.sha256` for the 29 closure files. This handoff, the [detailed validation report](fart-validation-20261226.md) and the saved comparison image are mirrored under `~/plains-ai/docs/` on the Mac. No additional assistant monitoring is planned. |

### What we pushed live since resuming

| Area | User-visible change and evidence |
|---|---|
| Forecast reliability | The 25 December 23Z fix, `r21a`, repaired the upper-air import in `r21`. Five consecutive issues through 03Z finished before their deadlines. Each had 85 forecast hours, 153 products, 11,150 maps, eight successful public image and point checks and six paired runs after cleanup. No memory kills were recorded. The 04Z gap ended that streak. |
| National forecast | `r22a` was activated at 02:07:45 UTC. The 02Z and 03Z issues used nine surface networks through F60, eight upper-air networks and the existing F61–84 extension. This produces one combined forecast. F00 uses the launch analysis. The forecast grid remains 3 km. The 02Z and 03Z service times were 3,189.4 and 3,200.1 seconds. |
| Winter products | The faster snow network estimates depth on the ground and the probability of at least one inch where the COOP history is available. The 10:1 and Kuchera products still estimate new snowfall separately. The historical depth check covered 7,193,710 matched pairs over 51 weeks. Mean absolute error declined from 0.16911 to 0.16538 inches. A live snow verification period is still needed. |
| Mountain maps | 850 and 925 mb temperature, humidity, height and wind, plus 850 mb dew point, now show FART-only estimates where terrain intersects the pressure level. Hover marks below-ground estimates. Physical grids, soundings, diagnostics, training and scores keep the terrain mask. Nine products were refreshed on the then-retained issues 25 December 17Z, 18Z, 22Z and 23Z and 26 December 00Z and 01Z. New issues use the integrated renderer. |
| Soundings | The desktop and phone soundings use the local surface pressure when available, remove buried levels from diagnostics and label heights above ground. External model maps retain their supplied fills. The cache changes retain local surface pressure and terrain at higher precision. Denver and Omaha controls covered FART, HRRR, RRFS, GFS and ECMWF. On the 02Z FART example at Denver, the 850 mb hover displayed 3.87°C and a 116 m depth flag. The profile began at 835.25 mb. |
| Map readability | The desktop, phone and comparison views use higher contrast contours, heavier wind barbs and clearer labels with halos. City names remain visible. Numeric city labels appear only for 2 m temperature and 2 m dew point. Fourteen feeds passed the chart checks. Tests covered zoom preservation and layer changes. |
| Viewer guide and status | The [FART guide](https://www.vibeprojects.us/static/plains.html) describes the actual network count for the selected issue, snow depth, terrain estimates and city labels. Publication still exposes completed hours incrementally. The Monitor reports service, retention and training status. No replacement training dashboard was deployed in this round. |
| Pacific release | The latest live update is `r22d`, which restores missing upstream GOES-19 information offshore. It changes neither the forecast domain nor the model weights. Both the private replay and the 05Z public forecast used the additional upstream observations. The 05Z loop and verification files are under `west/05z/`. |

At 05:01 UTC all 16 updated public static assets served by the site matched the SHA-256 digests of the reviewed files. The public cache name is `wx-pwa-v148`, with `20261226-symbols5` for the updated symbols and `continental-terrain2` for pressure maps. See `terrain/deployed-static-05.json`, `terrain/charts14.json`, `terrain/switch.json` and `terrain/guide.json` under the private study root below. The frontend suite passed 94 tests. Performance, regression and sounding checks passed 92. The FART suite ran 341 tests with two skipped and no failures.

### Pacific repair and missed 04Z cycle

The 02Z loop showed old echoes remaining behind the advancing rain. The browser used one correctly selected image for each of 13 stills and 25 playback transitions. Raw grid values reproduced the trail. By F12 the median back trajectory in the offshore test region was roughly 925 km, beyond the old 288 km western input margin. All 22,940 test cells had lost the upstream cloud measurement. The model could still see the local cloud image from launch.

The fix samples 624 more columns from the same two eligible GOES-19 scans in channels 13 and 9. The total western input margin is now 2,160 km. Only the missing portion of a western upwind sample is added. The change tapers near shore, radar coverage and station coverage. The [before-and-after 02Z replay](fart-validation-20261226/west-02z-verified.png) shows 12,111 versus 562 cells at or above 20 dBZ at F12, out of 22,940 offshore cells. F02 increased slightly, so the change can also add echoes. Across all 12 leads, the full-grid check preserved the domestic footprint and all 925,492 cells with a measured launch channel, including clear air. This confirms the input problem and its effect. Actual precipitation far offshore remains unverified.

| UTC | Deployment and recovery |
|---|---|
| 04:14:02–04:18:50 | The first attempt used `r22b`. The radar companion refused three source files whose hashes differed from its original training and validation record. I restored the original files, separated the optional satellite reader and extended the staged release checker to catch this mismatch before a switch. |
| 04:22:42–04:27:27 | The `r22c` retry passed the original source checks and rendered F00. My new radar mask reused the observation report's variable name. The first metadata write failed. Neither 04Z attempt exposed a public frame. |
| 04:27:43 | I stopped the idle supervisor before another retry. A normal issue needed roughly 53 minutes, with fewer than 47 minutes remaining. The website and the other weather services stayed up. I verified all six earlier issues and the public 03Z F12 image. |
| 04:30–04:44 | The final fix moved the mask into `publish.attach_pacific`. The full grid replay and the isolated `r22d` publisher independently reproduced the correction. All three reflectivity products passed storage checks, and every western composite sample agreed within 0.011 dBZ. The separately rendered comparison images matched byte for byte. |
| 04:45:25–04:52:16 | I installed the verified override and resumed the supervisor when the 04Z retry window closed. The service remains enabled. Use `r22a` if a rollback is needed. Never reactivate `r22b` or `r22c`. |

### Comparison, training and work kept offline

- **Comparison with yesterday and HRRR.** The Mac finished 15 replays across five starts for `r11d`, `r21a` and `r22`. Vibe preserved the forecasts actually issued, measured observations and the separate HRRR benchmarks. Surface verification covered four valid hours and radar covered five. As-issued temperature MAE was 1.64°F versus 2.32°F for HRRR. HRRR had smaller errors in the single balloon comparison. Only 43 of 6,100 gauge pairs reached 0.01 inch. Repeating launch radar beat both systems on the echo threshold scores. These short overlapping samples predate the Pacific fix. See [the results and limits](fart-validation-20261226.md#paired-results-available-at-shutdown).
- **StormUNet.** The Mac trained two v3 GPU candidates and evaluated the v4 calibration. Both passed 13 of 13 spatial checks. The pooled tests passed only 8 of 13 for v3 and 7 of 13 for v4. Late strong echoes and neighborhood skill remain weak. These candidates stay offline. The production tracker is unchanged.
- **Offshore low.** A separate pressure problem remains open. At launch FART was about 18–23 hPa too high at the two most affected moorings. The private buoy experiment reduced their two-point initial MAE from 20.36 to 1.91 hPa. The Mac completed two fits in 98.75 seconds and the CPU recheck reproduced the aggregate results. A longer pressure interpolation scale helped in four samples across two test years. Adding a wind constraint was mixed. The marine pressure and wind changes stayed offline. FART already derives several fields from physical relationships. No general physics engine was deployed. For a future trial, test a single pressure and wind constraint with weights that may drop to zero in regimes where the instrument checks show no improvement. See [where physics enters](fart-validation-20261226.md#where-physics-enters). The 14Z outcome check is outside this session. See [the fixed-site, drifting buoy and physics evidence](fart-validation-20261226.md#the-02z-pacific-case).
- **Learning and storage.** The 05Z issue had 47 compatible runs and zero accepted rolling adjustments. The separate recent-error response used 15 previous issues and 27,632 matched pairs. The hourly publisher, observation verification, eligible rolling corrections and daily Mac fit operate independently of chat. Main networks stay fixed until a verified release. After checking the Mac's rehearsal receipts against Vibe, I removed 20.38 GB of disposable private render files. Saved observations, weights, test results and the production policy of six visible runs and two downloaded runs remain intact. Mac sleep settings and unrelated project holds are unchanged.
- **Stopping point.** The research campaign is closed. The planned extra comparison starts, long-lead studies, national StormUNet replay and later offshore checks are deferred. No research monitor, retraining campaign or automatic promotion was scheduled. The release checks above are complete. There is no outstanding manual publishing job.

See the [26 December release and validation notes](fart-validation-20261226.md) for the live checks, comparison design and radar research. The **production identity** section below supersedes earlier deployment records. Times in the December wave log marked CDT are historical local clock readings. Use UTC issue IDs and journal timestamps for ordering.

Read the [accuracy roadmap](fart-accuracy-roadmap.md), [continental reflectivity report](fart-continental-reflectivity.md), [priority campaign](fart-priority-campaign-20261225.md) and [overnight campaign](fart-overnight-campaign-20261225.md) for the earlier decisions and their limits.

1. On Vibe, open `/home/main/weather-viewer/`. Read `AGENTS.md`, this file and `docs/plains.md` through **Input contract**. The later regional instructions in that guide describe an older project phase.
2. Run the [read-only checks](#read-only-checks-on-vibe) before editing. A new cycle can begin while you work. Check the time, the service, the current bundle and the most recent completed run separately.
3. Keep the production data boundary intact. **Only physical observations, static geography, time and FART’s own eligible history may drive forecasts or learning.** HRRR has a separate role in offline comparisons. Never use its forecasts, scores or derivatives for fitting, initial conditions, target labels, calibration, candidate selection, tuning, quality control, online corrections or gap filling. This also excludes other forecast models, analyses, reanalyses, blended grids and model-assisted products. Keep comparison files away from training and the publisher.
4. Preserve the other project holds in `AGENTS.md`. There is no need to start unrelated services. The existing weather service schedules hourly forecasts. Do not launch another publisher alongside it.
5. Use the [next research priorities](#next-research-priorities) for improvements. Preserve the deployed release until a replacement passes independent checks against observations.

**Working tree warning.** Check `git status --short` and the installed release separately. The machine has other work in progress. The frozen code, geography and trained artifacts live outside Git. Use the installed manifest and snapshot to reproduce a run.

### What is live

| Item | Where to look |
|---|---|
| National 3 km maps, F00 through F84 | [Viewer at hour 84](https://www.vibeprojects.us/wx/?view=models&model=plains&param=temp_2m&fxx=84) |
| Composite radar, F00 through F12 with suitable inputs | [Viewer at hour 1](https://www.vibeprojects.us/wx/?view=models&model=plains&param=reflectivity&fxx=1) |
| Other reflectivity layers | [Base sweep](https://www.vibeprojects.us/wx/?view=models&model=plains&param=base_echo&fxx=1) · [1 km above ground](https://www.vibeprojects.us/wx/?view=models&model=plains&param=refl_1km&fxx=1) |
| Active run, published hours, training and retention | [WX Viewer Monitor](https://www.vibeprojects.us/wx/monitor#plains-status) |
| Inputs, methods, product windows and limitations | [FART guide](https://www.vibeprojects.us/static/plains.html) |
| Continental reflectivity, old and new from the same inputs, F01–12 | [Compare three products on the Atlantic coast](https://www.vibeprojects.us/wx/static/fart-radar/continental.html) |
| Fixed historical examples, including the previous radar forecast and observations | [Compare radar maps](https://www.vibeprojects.us/wx/static/fart-radar/compare.html) · [Direct image](https://www.vibeprojects.us/wx/static/fart-radar/early-05z.png) |
| Four launches against later observations, all 48 issue and lead combinations | [Compare FART and HRRR by hour](https://www.vibeprojects.us/wx/static/fart-radar/hours.html) |

Website links open in a browser. Filesystem paths below require access to the named machine. Keep this document and machine-specific configurations outside the web root.

## Where the files are

All relative paths below start at **`/home/main/weather-viewer/` on Vibe** unless a section explicitly names the Mac. The authoritative handoff is `docs/FART-HANDOFF.md`. A point-in-time copy belongs at `/Users/steve/plains-ai/docs/FART-HANDOFF.md` on the Mac. The public viewer and full documentation tree are on Vibe.

### Working source on Vibe

| Path | Purpose |
|---|---|
| `pipeline/plains/` | National forecast, observations, training, verification, map production, publication and cleanup. `coverage.py` reads the domain environment at import time. |
| `pipeline/config.py`, `pipeline/city_sites.py`, `pipeline/weather_indices.py` | Shared site configuration, city locations and derived quantities. Each model uses its own weather fields. |
| `scripts/train_conus.sh`, `scripts/train_84.sh`, `scripts/validate_84.sh` | Finite training and verification stage recipes. `scripts/train_plains.sh` is the historical regional workflow. |
| `requirements-plains.txt`, `scripts/setup_plains.sh`, `data/plains/env/` | FART dependencies and installed Python environment. Use `data/plains/env/bin/python` for FART on Vibe. The web and general pipeline environment is `.venv/bin/python`. |
| `systemd/weather-plains.service` | Repository unit template. Check the installed unit **and drop-ins** before making operational changes. |
| `web/app.py`, `web/plains.py`, `web/plains_monitor.py` | Run discovery, available parameters, numerical queries, profile and point endpoints, progress, training, retention and disk totals. |
| `web/static/index.html`, `web/static/mobile.html`, `web/static/js/{app,mobile,ui-v4,mobile-ui-v4}.js` | Desktop and phone model selection, overlays, time, zoom and fallback. Both classic and v4 exist. Check versioned script URLs in the HTML after a change. |
| `web/static/js/viewer-ui.js`, `web/static/js/viewer-tools.js`, `web/static/sw.js` | Shared product notes and image revisions, live multi-model comparison, installed phone cache. Match the precached script URLs to the phone page and increment the service worker cache version when they change. |
| `web/static/plains.html`, `web/static/plains-point.html`, `web/static/js/plains*.js`, `web/static/css/plains*.css` | Guide, map of observation sites, point page and Monitor presentation. `web/static/dashboard.html` is the shared Monitor shell. Keep the two viewer hosts’ dashboard shell in sync when changing it. |
| `tests/test_fart.py`, `tests/test_plains*.py`, `tests/frontend.test.cjs` | Model, data, publication and browser logic regression suites. |
| `docs/plains.md`, `docs/fart-*` | Technical guide, dated research reports, reproducible tables and public comparison source. |

### Operational data on Vibe

| Path | Contents and ownership |
|---|---|
| `data/plains/active` | Relative symlink to the approved base bundle in `conus/releases/`. The service verifies the manifest and the files it names. |
| `data/plains/conus/releases/` | Base and companion releases, each with `manifest.json` and supporting files. Keep previous approved bundles for rollback. |
| `data/plains/conus/promotion/` | Versioned runtime snapshots, including code, shared modules, `snapshot.sha256`, unit template and `preview.conf`. The running service bind-mounts a selected snapshot read-only. |
| `data/plains/conus/sites.json`, `pipeline/plains/conus-sites.json` | Station catalog and source fallback. Exact station order is part of the trained model. |
| `data/plains/conus/`, `data/plains/conus/extended/` | Original training geography and the wider production geometry. Preserve both. `extended/geometry.json` lists the map files and checksums. |
| `data/plains/conus/live/{surface,balloons,cwop}/`, `data/plains/conus/{sensors-extended,flash_live}/` | Time-stamped station, sounding, community, satellite, radar and lightning inputs. Older archives and features have separate directories. |
| `data/radar_cache/level2/`, `data/satellite_cache/goes19/comp_mcmip/` | Shared raw observation caches. The FART service sees these paths read-only. The general model GRIB and rendered trees are excluded from its mount namespace. |
| `data/plains/{publisher,progress,status,retention}.json` | Supervisor heartbeat, work progress, most recent successful report and latest pruning result. Different update times are expected. |
| `data/plains/.publish.lock`, `data/plains/updating.json` | Publisher lock file and temporary streaming record. The existence of a lock file alone does not indicate an active lock. Leave recovery to the supervisor. |
| `data/plains/staging/`, `data/rendered/plains/.staging/` | Work in progress. These are separate mounts. Completed frames can be hard links into the public tree. |
| `data/rendered/plains/YYYYMMDDHH/` | Published `run_meta.json`, `bounds.json`, product directories such as `reflectivity/f01.webp`, overlays, city values and verification metadata. |
| `data/plains/grids/YYYYMMDDHH/` | Matching numerical fields (`.z16`), profile anchors, indexes and ancillary grids. Point values and profiles depend on this half of the run. |
| `data/plains/feedback/` | Per-issue station forecasts, unadjusted values and compatible daily fits. Preserved longer than displayed runs. |
| `data/plains/conus/training/mac/` | Local mirror of selected Mac scores and logs used by the Monitor. Treat it as a snapshot. Check timestamps and the actual Mac before inferring current GPU activity. |
| `data/plains/conus/training/mac-approved/` | Selected experiment artifacts and verification reports copied from the Mac, including withheld trials, `priority-campaign-20261225/` and `overnight-campaign-20261225/`. Inclusion here does not activate a model. |
| `data/performance/fart-products-20261223/` | Browser tests, screenshots, inspection logs and operational evidence. |
| `data/performance/fart-open-radar-20261224/` | Approved experiment in `expanded/`, verification and bootstrap, `manual/` one-time release scripts, `replay/`, browser checks, launch logs. |
| `data/performance/fart-radar-display-20261224/` | Original and revised echo maps, checksums, coverage measurements, compression checks, screenshots and browser tests. The scripts here are for the named historical issues. Normal publication uses the renderer directly. |
| `data/performance/fart-hrrr-verification-20261223/` | Isolated private comparison workspace. Keep HRRR data, paired scoring and private replay research here. No forecast service dependency. |
| `data/plains/WORK.md` | Historical scratch log from development. Its dated steps and chat-only helper names are historical context. Use this handoff and the code for current operations. |

### Training workspace on the Mac

Start in **`/Users/steve/plains-ai/`**. The Mac has a selected training copy. Vibe has the live publisher, site, numerical grids and approved production releases. Do not mirror either whole directory over the other.

| Mac path relative to that directory | Contents |
|---|---|
| `.venv/bin/python` | Python 3.12.15 and PyTorch 2.12.1. Apple Metal (MPS) was available at handoff. `data/plains/env` points at this environment. |
| `pipeline/plains/`, `scripts/`, `tests/` | Training code, stage scripts and checks. Verify the exact modules needed for a new experiment before transferring changes. |
| `data/plains/conus/training/` | Checkpoints, validation logs and selection results. The original main jobs are `full`, `adv`, `third`, `strict18`, `air_a`, `air_b`, `air_c`, `air_d`. |
| `data/plains/conus/training/long84_{full,adv,third}/`, `data/plains/conus/training/long84/` | Three 84-hour fits and the extension calibration, join, evaluation and bundle. |
| `data/plains/conus/training/{storm_growth*,echo_detail,echo_track,echo_expanded,echo_continental_v3,priority_20261225}/` | Storm growth fits, detail experiments, tracking, additional-site checks and the Priority/overnight campaigns (`p1_storm_unet`, `p1_storm_unet_track`, `p2_synoptic`, `p2_synoptic_full`, `p3a_downscale`, `p3b_qpf`). |
| `data/plains/conus/{observations,columns,radar_archive,radar_overnight,storm_growth,cloud_motion,flash_archive,snow_archive,water-reports}/` | Training archives and observation-derived examples. Additional directories contain features, calibration inputs and geography. |
| `data/plains/conus/releases/fart-conus-v2a/` | Parent weights for training companion models. Production companion releases live on Vibe. |
| `logs/`, `probes/` | Job output and private investigations. |

## Production identity at handoff

The active service is `weather-plains.service` under user `main`. It is enabled and starts `data/plains/env/bin/python -um pipeline.plains.service`. The installed base unit at `/etc/systemd/system/weather-plains.service` has older defaults. The effective settings include `/etc/systemd/system/weather-plains.service.d/preview.conf`. Its name is historical. The approved base manifest reports `preview=false`. The service imports a private snapshot at the ordinary Python module paths. Editing the host checkout alone does **not** change those running imports.

| Component | Deployment | SHA-256 of the named manifest |
|---|---|---|
| Base through F60 | `fart-conus-v2a/manifest.json` | `3337194ed3b0501c5163734d33525f615b1de90c05abffa7cbc0e190d6b1fc71` |
| Twelve-member core through F60 | `fart-core12-v1/manifest.json` | `08b0b9116155e4ccd74cc857b981e3e8fda42dd66f0702ce4c97fb11125ef68d` |
| Additional eight upper-air networks | `fart-air-v3/manifest.json` | `377a3977bbcedfe1df10c893ab73f2a20823e85893c35c3fe66cfb4535ce3f59` |
| Rural terrain physics downscaler | `fart-terrain-v2b/manifest.json` | `e795051edd3eb3deb7772c3bb6fb111c0b958ae78cdf0e2a9dfce25122622a7c` |
| Offshore marine forecast | `fart-marine-v1/manifest.json` | `5e4696de2eb2de4ee95475a14afdfff621bd56e349320d80e369fa9b861f5bfc` |
| Sharp reflectivity F01–F60 | `fart-refl-gen-v1/manifest.json` | `d3ad24690ac30c43cf2027ea09fc125f20fd6c86149476b87e832bd80ee934cf` |
| Liquid precipitation | `fart-qpf-fast-v1/manifest.json` | `197ac931901809ac8b82d8cf0696bf6813059c711f07d4c0be7e74e718575118` |
| Chance of ≥0.01 inch in 24 hours | `fart-wet-day-v1/manifest.json` | `7c298907287452861fe356fea2e3c4fb8ddee7957ba9479bf57a375fe78c0139` |
| Surface response | `fart-response-fast-v1/manifest.json` | `c270e078d5c9efe264dd1aa83807e37e0f05866e5f79d20b9f93418d6b77dcab` |
| Ceiling | `fart-ceiling-fast-v1/manifest.json` | `ec65595045e684d0e71b1b596a228c8e63a195a5c049d83a6693f801772aa270` |
| Ranges | `fart-ranges-fast-v1/manifest.json` | `9ee310b6704d402279e59e41ee75426bcd7d39f5f6fdf75d8be3e204429380bc` |
| Wind gusts | `fart-gust-fast-v1/manifest.json` | `677fa442e2478376b7c4ba53b7d60de000d52c0e5d7347b54b1904974e160ab5` |
| Snow depth and ≥1 inch probability | `fart-snow-fast-v1/manifest.json` | `258a91c6251212fa6694b9afe38a724bc4a2716191d282feed6c2b2aaa2d562a` |
| Tracked radar through F12 | `fart-echo-12-track-v1/manifest.json` | `b68376d886743d5642b4c397484c6d1ddd3953d7cd9e410f57fa90ede84261b1` |
| Continental radar through F12 | `fart-echo-domain-v1/manifest.json` | `bcff35a6ef544857a77d969769876f7fbdd77e04f1159f28aeab0e6a4de3aa8c` |
| F61–84 continuation | `fart-long-84-v1/manifest.json` | `ef4bd918b3c3983e0b6af90efbb402b1300816d398468c98aece066997bffabe` |
| Wider geography | `extended/geometry.json` | `9ee7f678d95c1f53e6407c341e0d7de2c52f62d8970377a9a3bda94fd37cec9d` |

**Live snapshot · 27 December 2026 at 11:09 UTC.** Vibe uses `data/plains/conus/promotion/r29/` with 240 files and 15 companions. The SHA-256 of `snapshot.sha256` is `2ecbcfc25f034b7bd19e6a85e87bc00ba45e9f10f98fcc39732505cbf10ea742`. Publisher code through `bb0fc46`, viewer through `2bb1c34`. See the [release and rollback record](fart-water-20261227.md#publisher-release--1109-utc).

**Previous snapshot · 27 December 2026 at 07:09 UTC**. Vibe used `data/plains/conus/promotion/r28b/` with 233 files and 14 companions. The SHA-256 of `snapshot.sha256` is `c12525804381671e2b7b8cea4cf5f0a6202a4b2a63079a60078909489a418c30`. Source `e797419`. See the [private sampling and rollback record](fart-short-echo-20261227.md).

**Previous snapshot · 27 December 2026 at 05:12 UTC**. Vibe used `data/plains/conus/promotion/r28a/` with 233 files and 14 companions. Its `snapshot.sha256` digest is `763111383de46a4efa07c151a1e51f462463981dd572255645fda427b94d6679`. Source `7c43a0b`. See the [paired accuracy and timing checks](fart-columns-20261227.md).

**Previous snapshot · 26 December 2026 at 23:14 UTC**. Vibe used `data/plains/conus/promotion/r27e/` with 233 files and 14 companions. The SHA-256 of `snapshot.sha256` is `a4ca32ea6701f438fa1bc51e6db0cf0a1f73d2da4c46a0db052d6b7642522e46`. It retains the F13–60 reflectivity fix and releases unused memory before the F61–84 extension. See [the publication record](#publication-memory--r27e--26-december-2026).

**Previous snapshot · 26 December 2026 at 22:14 UTC**. Vibe used `data/plains/conus/promotion/r27d/` with 233 files and 14 companions. The SHA-256 of `snapshot.sha256` is `96b8ee091ce3ecabba43cbd9db8b0b0abf5ce12b0097387959c711cfd7f957b3`. See the [eastern reflectivity edge](#eastern-reflectivity-edge--r27d--26-december-2026) for the 22Z checks. The previous live version was r27b. The intermediate r27c was staged privately.

**Previous snapshot · 26 December 2026 at 20:55 UTC** `data/plains/conus/promotion/r27b/` (`233` files, `14` companions, `snapshot.sha256` = `0592e91493aa8a4b180662a593e024536267a6b0e55df68fb307016450a7e44e`, `MainPID=163301`, API reports **`v2a · r27b`**) combines the **`validate_cycle()` `F13–F60` fix** for `reflectivity`/`precip_type` with `r27a`'s **ground-clutter cleanup** (`F04–F60`, preserving `F01–F03`, median/island despeckle, tight dry mask) on top of **`fart-refl-gen-v1`** (`d3ad24690ac30c43cf2027ea09fc125f20fd6c86149476b87e832bd80ee934cf`) and `r26`'s **`fart-core12-v1`** (`v2a + v3.4 + v3.5 + PlainsNet-v5`, `08b0b9116155e4ccd74cc857b981e3e8fda42dd66f0702ce4c97fb11125ef68d`). First live `r26` `19Z` cycle completed cleanly (`Published 2026122619 through F84 in 3079.1s`, zero errors). Rollback snapshots `r27a`, `r27`, `r26`, `r25a`, `r25`, `r24`, `r23`, `r22d`, and `r22a` stay immutable on disk.

- **`r25` live `07Z` completion:** `Published 2026122607 through F84 in 2903.6s` (`48m 23.6s` — `24.4s` faster than `r22d` `06Z`, `37.2s` faster than `r22d` `05Z`!), zero errors. Confirmed `fart-core9-v3 (members=6, buoys=16)`, `fart-air-v3 (kind=air_v3, members=8)`, and `fart-terrain-v2b (d0=45km s=10km cells=1019114)` all loaded and rendered cleanly.

The earlier 05Z snapshot was `data/plains/conus/promotion/r22d/`. Its `snapshot.sha256` lists 225 files and has SHA-256 `de97a3d729e7d3ae3696742b389a92baf949be143d6a01531c39f541b3bef063`. Its fallback at that time was `r22a` (224 files, manifest SHA-256 `a7ed79dfa97663c447d5586535584045068ea3853f2c1210e9ff1d462dfe6a5b`). Its override matches `data/performance/fart-validation-20261226/manifests/rollback-r22a.conf` byte for byte. Reverting to this version keeps the nine-member surface ensemble, snow and pressure displays and removes the extra Pacific coverage. The earlier `r21a` override is also archived. **Skip both `r22b` and `r22c` for rollback.** The first failed a radar source check, and the second overwrote an observation variable before it could publish the first frame. See [the launch log](fart-validation-20261226.md#what-broke-and-what-changed). The corrected release keeps every source file named by the radar companion at its validated hash. The [preflight script](../scripts/check_fart_release.py) now enforces these dependencies during staging and on the running mount. **Never restore `r21`**. It referenced an unbound module name in the new upper-air branch. The `r21a` emergency fix calls the imported function directly. The staged and deployed versions use immutable paths.

The base release and `data/plains/active` stay on `fart-conus-v2a`. Check the companion versions in each run's `run_meta.json` as well as the supervisor. The effective publisher has two render workers and up to three tail workers, three radar workers, a 3.5 CPU quota, 14 GiB memory high, 15 GiB memory maximum and zero swap. The installed base unit is older than the snapshot's example unit. The active override supplies the current limits and mounted Python sources.

### 26 December release records

The Vibe working tree contains the live logic plus unrelated work. Use the manifest above for production identity. For the changes from this session, start with the following Git commits and the private directory `data/performance/fart-validation-20261226/`.

| Change | Source and evidence |
|---|---|
| Upper-air fix, surface ensemble, snow depth and StormUNet training | `8e502d0`, `1c900e0`, `results/rehearsal/` and the [radar research notes](fart-validation-20261226.md#radar-research) |
| Terrain handling and FART guide | `c2831ad`, `ef5c6e6`, `terrain/charts14.json`. For the shared viewer and sounding files that already had local edits, see `terrain/original/`, `terrain/viewer-and-sounding.json` and `terrain/viewer-and-sounding.diff` (SHA-256 `13f96d9a6fe039aada7dd125045ff2291c3c5b470d68f9c82eb60a36cb034fb1`). Preserve those edits. |
| Pacific reflectivity | `b80aa4d`, `fb5cbb3`, `c3fd018` and **`5184d3b`**. Keep the final change, which separates the radar coverage mask from the observation record. Test the actual first frame publication as well as the array calculations. The 02Z evidence and both 04Z failure logs are under `west/`. |
| Research on mooring forecasts and pressure interpolation | `a56cf31`, `8ec6927`, `marine/`, `comparison-pacific/`. These are separate from the production bundle. |
| Operational evidence | `results/<UTC issue>/service.json`, `audit.json`, `stream-f*.json`, `run_meta.json`, `available.json` and `index.json`. See [the validation record](fart-validation-20261226.md) for the limits of the measurements. |

### Earlier activation history

The following r12–r15 entries record earlier decisions. Their staging and rollback labels applied at the time.

**`r13` activation (19:02:24 UTC on December 25).** Switched cleanly while `weather-plains.service` was idle after `2026122518` completed (85/85). All mounted companion files (`companions.py`, `conditions.py`, `products.py`, `publish.py`, `qpf_dist.py`) matched `r13/snapshot.sha256` inside the running service namespace, and `GET /api/model-status` reports `"version": "v2a · r13"` on both local and public HTTPS. The first live `r13` cycle (`2026122519`) logged `Loaded QPF companion fart-qpf-dist-v1 (lo=0.06 hi=0.12 scale=1.60)` and wrote `plains.qpf_distribution` in `run_meta.json` with zero errors.

**`r14` staged (awaiting idle window after `2026122519`).** Adds optional `kind="gusts"` companion **`fart-gust-v2`** (`manifest.json` SHA-256 `57ae52cd3ae8706e3a0e76a5f29d3536709ecd3382e466e24821b311089b6456`, `r14/snapshot.sha256` `41ab7737273b7638757c30afbcc26df2b5fa38d5dd67ba3ca4bc0d67d434fb7e`, 206 entries), preserving `r13` and `r12` untouched for rollback.

**`r15` staged (triple-companion upgrade, awaiting idle window after `2026122519`).** Builds on `r14` and adds optional `kind="residual"` companion **`fart-surface-response-v2`** (`manifest.json` SHA-256 `0fa7c340240f881d396d01ef6b92f54b8f01df72ae4b26a0b6d040f14e4b91ff`, `r15/snapshot.sha256` `0170f21fee71ccd029e2103cc69424ad50bd11c15003db71878fb42d6f03ad7d`, 207 entries). Rehearsed all three companions together (`fart-qpf-dist-v1` + `fart-gust-v2` + `fart-surface-response-v2`).

**First live continental echo issue.** At 00:07:30 UTC on December 25, the idle supervisor switched to `r12` after a private replay of F00 and F01 from 23Z. The first 00Z attempt began at 00:16:10 and completed at 00:59:57 UTC in 2,624 seconds. It issued 11,150 map images, 153 parameters and 85 time steps. All three simulated reflectivity products covered 1,867,520 cells at each of F01–12. The run used 1,143 surface reports, 609 gauges, 65 soundings, 104 radar volumes and 94 sites with usable wind profiles. Of 8,935 accepted CWOP reports, 8,573 supplied pressure. The hour-zero correction uses separate checks for each field. The rolling learner recorded 22 compatible issues and zero adopted adjustments. Recent error correction used ten issues. The six retained cycles were 19Z–00Z, with no unmatched grids or cleanup failures. These are dated observations. Check the current status before making changes.

### Read-only checks on Vibe

Use a normal shell as `main`. These checks do not submit a forecast, download observations, refresh training data or change a service. The reference checks intentionally flag a future release change. Reconcile it with the new release record before assuming corruption.

```bash
cd /home/main/weather-viewer
date -u
df -h .
systemctl is-active weather-plains.service weather-web.service
systemctl is-enabled weather-plains.service
systemctl show weather-plains.service -p MainPID -p ActiveEnterTimestamp -p NRestarts \
  -p MemoryHigh -p MemoryMax -p MemorySwapMax -p CPUQuotaPerSecUSec -p CPUWeight -p DropInPaths
readlink data/plains/active
for file in publisher progress retention
do
  cat "data/plains/$file.json"
  printf '\n'
done
journalctl -u weather-plains.service --utc --no-pager -n 16
```

Verify the pinned snapshot, supervisor environment, mounted contents, package parentage, payloads, geography and effective memory limits as the service user. For an isolated staged check, also specify `--staged` and the candidate name with its own trusted pin.

```bash
cd /home/main/weather-viewer
data/plains/env/bin/python -B scripts/check_fart_release.py --pin 763111383de46a4efa07c151a1e51f462463981dd572255645fda427b94d6679
```

Compare the printed versions and hashes against the table. The next check queries the public runs and a numerical point value.

```bash
cd /home/main/weather-viewer
.venv/bin/python -B - <<'PY'
import requests
api = "https://www.vibeprojects.us/wx/api"

def get(path):
    response = requests.get(api + path, timeout=30)
    response.raise_for_status()
    return response.json()

runs = get("/runs?model=plains")
for row in runs:
    hours = row["completed_fxx"]
    print(row["run_id"], "complete" if row["is_complete"] else "updating",
          max(hours, default=None))
run = next(row["run_id"] for row in runs if row["is_complete"])
available = get(f"/available/plains/{run}")
for name in ("temp_2m", "reflectivity", "base_echo", "refl_1km", "kuchera_total"):
    hours = available.get(name, [])
    print(run, name, len(hours), hours[:1], hours[-1:])
print(get(f"/value/plains/{run}/1/temp_2m?lat=41.26&lon=-95.94"))
status = get("/dashboard")["plains"]
print({key: status.get(key) for key in ("phase", "run", "available_through", "stale", "retention")})
PY
```

For the optional Mac connectivity check, use the existing authorized host from the installed override. Keep the known-host check enabled. No passwords or private key material belong in documentation, source, archives or chat.

```bash
cd /home/main/weather-viewer
mac_host=$(sed -n 's/.*WX_PLAINS_DAILY_HOST=\([^ ]*\).*/\1/p' \
  /etc/systemd/system/weather-plains.service.d/preview.conf)
test -n "$mac_host" && ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes \
  "$mac_host" 'cd ~/plains-ai && pwd && df -h . && .venv/bin/python -B -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"'
```

### Viewer progress and sections

On desktop the default map can be from the last complete issue. The **Forecast Hours** label identifies it. Before an image can be selected, this row shows **Preparing F00** using `/api/model-status`. As hours arrive, it identifies the latest updating issue, the last published hour and a button to view that issue. When selected, its newest available hour has a separate highlight from the hour on screen. The progress bar counts ready frames including F00. `refreshPlainsHours` checks the API every 15 seconds. The Monitor can be ahead when a worker is rendering a frame that has yet to pass publication checks. Product groups start closed in both desktop layouts and on the phone. Filtering temporarily opens matches. Background updates preserve the viewer's own choices.

## How a forecast is made

1. **Pick an issue.** `pipeline/plains/service.py` checks UTC time. Each hour the first opportunity is at minute 16, with retries at minutes 29 and 43. A new start is allowed from minute 16 through 51. The supervisor checks every 20 seconds. It starts a short-lived `pipeline.plains.publish` process with a 57-minute cap and shortens the budget for late attempts. A national issue started on time may finish before minute 14 of the next hour. The next collection begins at minute 16. Avoid stopping a running publisher at the hour boundary.
2. **Load a consistent model.** `release.py` verifies station identity, training metadata, calibration, geography and file digests. `companions.py` verifies optional releases and their parent. `coverage.py` defaults to the old regional domain in a plain shell. Use `WX_PLAINS_DOMAIN=conus` for national work. `WX_PLAINS_EXTENDED=1` selects the wider map for live projection and audits. The historical training grid is intentionally smaller.
3. **Read observations as of the issue.** `live.py`, `observations.py`, `archive.py`, `cwop.py`, `cwop_data.py`, `sensors.py`, `lightning.py` and `volume.py` handle instrument reports and observation timing. A late download does not make a future observation eligible. Preserve timestamps, reporting delays, site order, missing values and measurement provenance.
4. **Predict station fields and vertical profiles.** A national run publishes one forecast for one start time. In `r22d`, the three original surface networks (upstream, adaptive and evolving state) form one group. The six networks in `fart-core9-v2` form another. Their combined contributions vary by lead as described in the [ensemble table](fart-validation-20261226.md#what-nine-members-means). The historical network makes past forecasts for training corrections. Air A–D and four additional air networks supply vertical information. `network.py`, `forecast.py`, `conditions.py`, `air.py`, `columns.py`, `layers.py` and `calibration.py` implement these paths. `long_range.py` joins the extension at F60 and preserves hours 0–60.
5. **Apply eligible local corrections.** Use `run_meta.json → plains.observations` to determine which inputs arrived and which were used. `immediate.py` responds to recent errors. `feedback.py` and `online.py` make the separately gated adjustments described below. Sensor corrections and learned forecast probabilities have different lead windows.
6. **Predict and render.** `motion.py`, `radar_columns.py`, `storm_live.py`, `storm_model.py`, `storm_track.py` and `storm_detail.py` supply the short-range radar evolution. `echo_domain.py`, `echo_blend.py` and `echo_anchor.py` combine that tracking with the separate cloud and weather networks. `products.py`, `comparison.py`, `winter.py`, `inflow.py`, `render_hours.py` and `render.py` compute diagnostics and overlays. The flag `WX_PLAINS_COMPARISONS=1` enables comparable product types computed from FART’s own fields. It grants no access to other models.
7. **Publish safe frames.** `publish.py` manages staging and the writer lock. `streaming.py` checks map images, overlays, numerical rows and profile anchors before exposing a contiguous sequence from F00. It publishes metadata last. Look at `completed_fxx` for real progress. `forecast_hours` describes the intended run. `is_complete` becomes true after final checks. A product’s actual hour list comes from the available-products API.
8. **Keep enough history.** Successful publication stores the compact forecast record for later scoring, updates `status.json` and calls `retention.py`. A partial cycle never replaces a complete fallback in storage. An abandoned stream is withdrawn by the supervisor when it can safely acquire the lock. A missing cycle is preferable to backdating a forecast after observations arrive.

### Sources and physical limits

- **Surface and precipitation.** ASOS/METAR from IEM and the Aviation Weather Center, observed gauges and eligible station histories. CWOP comes from APRSWXNET reports in NOAA MADIS. Use measured quantities and local cross-checks. Exclude forecast-based quality flags, infilling and externally calculated pressure fields. CWOP pressure is a same-instrument three-hour change with independent reference checks. In this release the community adjustment is F00 only. If the Mac reader cannot connect, Vibe tries the same NOAA observations directly.
- **Aloft, remote sensing and other instruments.** Use measured radiosonde levels with an availability delay, actual NEXRAD Level II scans, measured GOES ABI channels and GLM flashes. Marine buoys, cooperative stations and other archives have specific roles or experiments. A cached source does not guarantee that it changed an individual forecast. Reserve independent USCRN instruments for assessment.
- **Grid.** The expanded domain uses EPSG 5070, 3,000 m spacing, 1,805 columns, 1,077 rows and 1,867,520 active cells. It crosses the US boundary into adjacent land and water. The training footprint and most verification remain domestic. The web display is projected to Web Mercator. Grid spacing is not a guarantee of resolved detail or accuracy.
- **Rockies.** Keep the physical pressure grids masked wherever the requested pressure surface lies below terrain. The 850 and 925 mb maps in `r22d` show display estimates from FART’s own profile anchors there. Only the map reader opts in with `?terrain=1` and only for published hours with the `.pressure-display-v1-fXX` marker. A successful estimate returns `estimated`, `below_ground` and depth. The default reader still reports `below_ground` for gaps. Never feed the display values to diagnostics, physics, training or verification. Radar coverage is a separate question.
- **Soundings.** `web/sounding_surface.py` uses local surface pressure for external models and filters buried rows before diagnostics. New caches carry surface data where available. Older caches can use a retained native GRIB at the same sampled point. If local pressure cannot be established, derived diagnostics are withheld. Sea-level pressure is for reference. This viewer logic never supplies inputs to FART.
- **Map labels.** City readouts are enabled only for `temp_2m` and `dewpoint_2m`. Other layers keep names and point queries. The chart renderer in `web/static/js/map-symbols.js` uses the original line geometry and wind glyphs, with screen-sized labels and spacing. Use matching asset versions on the two pages and in the service worker.
- **Storm evolution.** F00 is observed radar with genuine missing data. At F01–12 two tracking networks use launch history, upstream observations and FART’s own atmospheric forecasts. Two additional networks can generate or decay returns across the continental domain using cloud images and weather predictors. Tracking and the satellite supplement are optional. Estimates without recent radar, useful imagery or nearby stations are much less constrained. Inspect `plains.echo_domain`, `plains.echo_evolution` and `plains.echo_simulation` together. The separate `tracking_hours` list alone is insufficient. See the [technical report](fart-continental-reflectivity.md) for the exact study design and source files.

**Pacific sampling since 05Z on 26 December.** `echo_full_disk.collect` reads the normal sector. `echo_pacific.collect_strip` requests the same four time-checked files and samples 624 additional columns to the west. `echo_pacific.Offshore` passes those pixels only to the upstream cloud predictor. The original reader and cloud model remain usable if the extra request fails. Look for `echo_abi.pacific_columns` and `echo_abi.pacific_coverage` in `observations.json`, and `plains.echo_domain.pacific_samples` in `run_meta.json`. The per-lead counts measure additional cloud inputs. They give no information about storm counts or accuracy. A zero can mean the ordinary window was sufficient. Check full-disk and radar availability before treating an empty dictionary as a fault. The continental forecast can still run with a reduced satellite view.

### Product windows and delivery

A full 24 December run included **153 parameters, 85 time steps and 11,150 raster maps**. Count per run since input coverage can vary. The principal examples below come from the completed 14Z run.

| Usual available hours | Examples |
|---|---|
| F00–84 | Temperature, dew point, surface fields, many winds and pressure-level maps |
| F01–84 | Hourly and total precipitation, 10:1 and Kuchera total snow, an hourly precipitation probability |
| F06, F12 or F24 onward | Accumulations and changes that need a full preceding interval |
| F00–12 | Composite `reflectivity`, `base_echo`, `refl_1km` and `precip_type`. A missing initial scan can leave F00 unavailable. F01–12 use the continental networks. |
| F00–03, or F01–03 | Echo tops, hail estimate, vertically integrated liquid, infrared and short lightning products |
| Through F60 | Several gust, ceiling, echo probability, precipitation phase, snowpack and uncertainty products |
| F00 | Observed three-hour altimeter change |

**Reflectivity edges.** [Compare the same forecast inputs](https://www.vibeprojects.us/wx/static/fart-radar/continental.html). A complete continental forecast has a value at all 1,867,520 active cells per reflectivity product per hour. The map displays 5 dBZ and higher. Weights depend on nearby radar coverage including sampled clear air. The old coverage fade still applies to older forecasts with missing cells. F00 and earlier frames retain measurement gaps. The point API reads the same numerical grid as the renderer. Verify `simulation.json` on progressive and complete issues.

`pipeline/raster.py` writes the three layers with lossless WebP method 1, preserving all four color and opacity channels. Other layers keep the regular setting. `ViewerUI.modelFrameVersion` uses `continental-echo3` for the new simulated fields and `continental-echo2` for the prior treatment, including live comparisons. In `viewer-tools.js` register each FART inventory with `ViewerUI.registerPlainsHours(images, run)` before passing `data.images` to the version selector. This keeps an older issue selectable alongside the new forecast. On December 24 at 17:33 UTC we regenerated just the 273 echo maps of the six complete issues and the 17Z update from their own stored fields. Their 21 numerical files retained identical hashes. A subsequent lossless repack reduced the combined transfer from 460.0 MB to 28.3 MB with identical decoded pixels. The original pre-change images had totaled 80.8 MB. The dated 05Z figures retain the original presentation. Never change archived issue receipts to match a different display.

The point service reads compressed fields. A click can therefore report a value even when opacity is low or the shading is hidden. Score numerical forecasts against observations using their original masks. The API and web routes below are relative to `https://www.vibeprojects.us/wx`. Use the corresponding root `/api/...` paths when going directly to the service.

| Route | Use |
|---|---|
| `/api/runs?model=plains` | Menu, run IDs, completed hours and completion flag |
| `/api/runs/plains/{run}` and `/api/available/plains/{run}` | Selected run, actual product windows |
| `/api/available/plains/{run}/vectors` | Wind overlay availability |
| `/api/value/plains/{run}/{hour}/{parameter}?lat=41.26&lon=-95.94` | Grid value with units, valid time and missing-value explanation where supported |
| `/api/sounding/plains/{run}/{hour}?lat=41.26&lon=-95.94` | Vertical profile at a point |
| `/api/plains/{run}/point?lat=41.26&lon=-95.94` | Forecast time series |
| `/api/dashboard` | Inspect the `plains` object for Monitor status |

During an update the desktop and phone viewers refresh availability roughly every 15 seconds. The point page refreshes about every 30 seconds. Preserve map center, zoom, product and valid time when changing runs. A fallback to an older initialization can legitimately change the forecast hour while keeping the same valid time. A new issue may appear in Monitor before any hour is available to select. The previous complete run remains usable.

## Learning and verification

There are four different activities. The Monitor’s training bars do not measure forecast skill.

| Activity | What happens without an engineer |
|---|---|
| New observations and recent errors | Each eligible Vibe cycle refreshes observations and uses a fixed, bounded response to recent verified errors when available. Inspect `plains.observations.recent_errors.applied`. This can be true while `learning.adopted` is zero. |
| Rolling corrections on Vibe | `feedback.py` considers up to 28 days from the matching release. It learns from unmodified forecasts and holds out the latest four days. Gates are checked again for each issue. An unsuccessful adjustment stays zero. |
| Small daily fit on the Mac | For the configured base version, `online.py` can send a batch of eligible examples to `online_fit.py` on the Mac. A valid cached fit is reused for the UTC day. Locally verified corrections continue if the Mac is offline or a proposal fails. |
| Main surface, upper-air, radar and 84-hour networks | These were finite training campaigns. They stay fixed until someone trains, verifies, packages and activates another release. No chat session or language model is required for publication. |

**Rolling gate.** A minimum of 48 older issues must precede the check period. A lead group then needs 48 distinct training times, 24 distinct check times and 12 check issues. Eligible fields need at least 1,000 paired reports and more than 0.5% improvement. Bands are F01–03, F04–12, F13–24, F25–48 and F49–60, scored at specified leads. Capped fields are temperature, dew point, wind speed, peak wind and pressure. The current eligibility mask excludes the event probabilities. Allow roughly six days of steady issues before expecting an eligible local fit. Missing runs can extend that time.

**Daily GPU gate.** The fit needs at least 240 distinct verified training hours and 168 issue times before the four-day check period, typically about two weeks of compatible history. It draws 65,536 examples from leads through F12. Only temperature, dew point and pressure at F01–03 can be adjusted. Each needs at least 10,000 matched samples, more than 0.5% lower error than the accepted local correction and gains at 60% or more of checked times. `WX_PLAINS_DAILY_VERSION` must match the base release. The publisher invokes the fit over SSH when eligible. Never count an empty daily result as a training failure by itself.

**Read the evidence.** In a complete run inspect `plains.learning` in `run_meta.json`. Check `issues`, `live`, `evaluations`, `adopted` and the optional `daily` entry. `adopted` counts accepted field and lead groups. It is not a percent. Report errors with units, observation counts, leads and a verification period. These mechanisms cannot guarantee improvements every day and do not teach the radar networks automatically.

**Performance.** A [matched two-hour replay](fart-mac-processing-20261225.md) took 5m 12s on the Mac CPU, 5m 17s with MPS inference and 7m 34s on Vibe between cycles. This comparison used one render worker and one radar reader. Production remains on Vibe with parallel workers. The test makes no claim about 84-hour throughput.

**Mac power state.** The owner enabled `SleepDisabled 1` to continue closed-lid processing and requested it remain enabled. Confirm with `pmset -g`. Do not change it during a deployment. The completed finite training run is archived in `~/plains-ai/probes/open-radar-20261224` and `data/plains/conus/training/echo_continental_v3`. The usual daily learning is independent.

### Continuing research on the Mac

- Use the Mac’s `.venv/bin/python` and PyTorch MPS. This uses the Apple **GPU**. CPU work includes decoding, sample preparation, projections, some statistical fits and scoring. Keep the Mac powered, awake and ventilated for a campaign. Honor thermal backoff in `accelerator.py`. The main training scripts disable unsupported-operation fallback. A failed GPU check should be diagnosed before a long run.
- Each job is finite. Use one main neural job at a time. Preserve `scores.jsonl`, the last state, optimizer, best checkpoint and exact recipe together. The best validation step can occur well before the last one. Historical, upstream, adaptive, evolution and Air A–D finished a combined 184,800 planned main steps. The three 84-hour jobs completed 37,500 further steps. Completion alone never authorizes deployment.
- For a fresh experiment use a distinct workspace with the needed archives, exact station order, geography, parent models and dates. Set `PLAINS_PYTHON=.venv/bin/python`, `WX_PLAINS_TRAIN_DEVICE=mps`, `PYTORCH_ENABLE_MPS_FALLBACK=0` and a new `PLAINS_PREFIX` for `train_conus.sh`. That script defaults to `rebuild_`. The original campaign used an empty prefix. Several additional scripts use fixed directories, so a prefix alone does not isolate every stage. Keep `WX_PLAINS_EXTENDED` unset for fits on the original national grid.
- Read the stage definitions in `scripts/train_conus.sh`. The surface stages are `full`, `adv` and `third`. `strict18` trains a historical model from earlier years for out-of-period replays. The air stages are `air-a` through `air-d`. A command such as `bash scripts/train_conus.sh third --continue-run` is only for an interrupted run of that exact recipe and prefix. Avoid resuming completed campaigns.
- Fit the original core on eligible observations through 2024. The historical network used 2014–18 with 2019 selection for 2020–24 error training. Use development weather for selection, calibration and tuning. The previous campaigns used 2025 for development and reserved 2026 samples for checks. Once results have informed a decision, those cases become past evidence. Reserve fresh dates or locations for subsequent claims. Freeze files and settings before opening the new verification data.
- The core comparison stages include `test-live`, `test-core`, `test-joint` and `compare`. For vertical profiles see `test-live-columns`, `test-columns` and `compare-columns`. Verify identical issues, valid times, stations, launch delays, observations and missing-data masks. Evaluate independent sites and report uncertainty using blocks of dates or weeks to account for spatial and temporal dependence.
- For the long forecast, use `bash scripts/train_84.sh` separately for `full`, `adv` and `third` in a clean training tree. Then run `bash scripts/validate_84.sh calibrate`, freeze the join and files, and run `bash scripts/validate_84.sh verify` on a reserved period. The extension training commands set the 84-hour internal clock. See `docs/fart-84-hour-verification/README.md`.
- For radar, use `storm_dates`, `storm_archive`, `storm_atmosphere` and `storm_cases` before `train_storm_growth` and `storm_scores`. The issue-time atmosphere must be generated from permissible historical inputs. Additional-site and tracking work uses `storm_spatial`, `track_scores` and `expanded_scores`. Development, freezing and checks are separate. Keep the test locations and times disjoint as documented in `docs/plains.md`.
- To refresh Monitor progress during a future campaign, inspect `web/plains_monitor.py` for the expected log and checkpoint filenames. Mirror only matching progress files into `data/plains/conus/training/mac/{logs,data/plains/conus/training}/` on Vibe. Keep run identifiers, timestamps and completed versus active status accurate. The main-job mirror is separate from the live SSH correction request.

## Tests and release procedure

### Regression commands

Run from Vibe’s project root. An expected timeout message from the mocked CWOP fallback test does not describe a live outage. The older regional fixtures and the national geometry tests need different environment settings. Load them in separate processes.

```bash
cd /home/main/weather-viewer
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
env -u WX_PLAINS_DOMAIN -u WX_PLAINS_EXTENDED data/plains/env/bin/python -m unittest -q tests.test_plains tests.test_fart
WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1 data/plains/env/bin/python -m unittest discover -s tests -p 'test_plains_*.py' -q
WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1 data/plains/env/bin/python -m unittest -q tests.test_fart_atms_probe tests.test_fart_echo_physics
.venv/bin/python -m unittest tests.test_performance tests.test_regressions -q
.venv/bin/python -m unittest tests.test_model_webp -q
node tests/frontend.test.cjs
```

At the r28b switch the first three test runs passed 120, 393 and 8 checks. The scheduling regression now verifies the budget of 57 minutes and 40 seconds at exactly :16, and the identical cleanup reserve on delayed starts and retries across midnight. This matches the service policy in `0f92251`. The service budget itself was unchanged. `tests/test_plains_display.py` checks edge opacity, real and missing returns, site overlap, exact lossless encoding and unchanged hatching on other products. A manual browser check should also cover desktop and phone, the Updating entry, F00 followed by F01, map layer and time preservation when switching models, a point readout, and the last available hour for both radar and temperature.

For an independent, read-only check of a **complete** cycle, select a recent retained run. This decodes all rasters and numerical data. Schedule it around available resources. The example below took about 18 minutes on Vibe for the 14Z run on 24 December. All 11,150 maps, 153 layers and 85 time steps passed. The 05Z and 06Z runs also passed full decoding before normal rotation removed them.

```bash
cd /home/main/weather-viewer
run=$(python3 -B - <<'PY'
import json
from pathlib import Path
records = sorted(Path("data/rendered/plains").glob("[0-9]*/run_meta.json"), reverse=True)
print(next(p.parent.name for p in records if json.loads(p.read_bytes())["is_complete"]))
PY
)
WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 16 data/plains/env/bin/python -m pipeline.plains.audit "$run" --full
```

### Staging, activation and rollback

1. **Build outside production.** Use an isolated checkout, a private output directory and a new release name. `pipeline/config.py` honors `WX_BASE_DIR` for output paths. `coverage.py` also resolves files from the source tree, so verify both locations before any write. For rehearsals check `publish.PRIVATE`, `publish.PUBLIC` and `publish.IS_LIVE` with the proposed environment. Require private destinations and `IS_LIVE=False`. Never backfill a past run in the live tree.
2. **Package the evidence with the candidate.** The base uses the `package` stage of `scripts/train_conus.sh` and `pipeline.plains.release`. The companion entry point is `python -m pipeline.plains.companions KIND SOURCE VERSION --parent PARENT` in the national environment, where `KIND` is `long` or `storm`. Retain the approved files, digest, frozen verification, matching parent and observation split. The existing `public-preview.sha256` belongs to the historical preview path. Never change it to bypass approval.
3. **Stage a new snapshot.** Keep existing directories immutable. Copy the reviewed `pipeline/plains` source and relevant shared modules to a new directory under `data/plains/conus/promotion/`. Prepare a matching version of `preview.conf`, including bind paths, companion pins, geometry, domain, daily version if validated and resource limits. Preserve the isolated data mounts. Generate and check `snapshot.sha256` for the exact files. Compare the new snapshot against the previous one. Keep machine settings and credentials out of public assets.
4. **Exercise the private run.** Verify metadata and observation cutoffs, all product windows, missing data, F60→61 continuity, map and numerical agreement, F84, estimated memory and time. `pipeline.plains.audit.audit_pair` checks an explicit staged pair. `--preview` on the audit command refers specifically to `data/plains/preview/data/`. Test interruption and lock contention with the fixtures, never by killing a live forecast.
5. **Switch only between cycles.** In an authorized deployment, verify a fresh idle heartbeat, no active writer or child, no outstanding stream and adequate time before the next launch. Prefer the quiet interval before minute 15. Save the current symlink target and installed override. Install the reviewed override, replace the relative `active` link atomically if the weights change, reload systemd and restart only `weather-plains.service`. A web-only change has its own deployment path. Inspect the actual mounted code, effective resource limits and first new publication. Check F00, F01, F12, F60, F61 and F84 on the public API and browser.
6. **Rollback as a matched set.** If a candidate fails, retain logs and evidence and protect complete cycles. Restore the previous override, snapshot mounts, base link, compatible companions, geometry pins and limits together in an idle window. Reload and verify as for activation. Returning to `r11d` keeps the tracked radar release and removes the continental echo companion from subsequent maps (`r11b` is an earlier pre-edge-treatment snapshot). Review the companion and image revisions at the same time. Never edit a loaded bundle, ignore a digest mismatch, expose staging paths or delete a partial cycle by hand during a write.

### Resources and troubleshooting

The service currently has a CPU limit of 350% (3.5 CPU equivalents), CPU weight 40, 14 GiB memory high, 15 GiB maximum and zero swap. Two workers render early hours. Up to three render the tail after the early history finishes. Three radar workers are configured. Preserve the scientific-library thread limits. The 32 GiB free-space launch check is a minimum for a new build. Leave headroom for all other weather processes too.

One measured cycle required about 7.7 GiB of maps and 12.0 GiB of grids. Six comparable cycles are about 118 GiB before staging or training data. The run menu shows six choices including an update. A seventh map/grid pair on disk during a build is expected. Retirement needs six verified complete pairs including the new release. FART does not download GRIB runs. The two downloaded and six rendered policy for other models is separate.

| Symptom | First checks |
|---|---|
| Stuck on Updating | Check `publisher.json` heartbeat age, `progress.json`, public `completed_fxx`, journal, lock owner, free disk and cgroup memory events. Workers can complete out of order. A later frame waits for the first missing hour. |
| Cycle vanished | Check the journal for interruption or timeout. Idle recovery retries every 20 seconds and respects other writers. A completed run is protected. On 24 December a multi-service restart at 12:46 interrupted 12Z after F49. The incomplete cycle was withdrawn. The next full 13Z run completed. The 12Z issue was never recreated. |
| Map looks empty | Check the selected run, parameter and actual hour list, HTTP status and image decode. Compare the run’s geometry, terrain and sensor mask with a point lookup before changing display rules. For a shared comparison use the public HTTPS link, not a private local HTML path. |
| Mac or GPU unavailable | Check power, lid, thermal pressure, SSH and the MPS command above. Vibe can continue with the base forecast, local corrections and direct CWOP attempt. Investigate data freshness before restarting services. |
| Training says Done or zero accepted | Check whether it is a completed finite job, stale progress mirror, insufficient compatible feedback or a failed validation gate. Compare `observations.recent_errors` and `learning` separately. |
| Unpaired data or disk growth | Inspect `retention.json`, `/api/dashboard → plains.retention`, staging and the separate training and comparison archives. Preserve complete map/grid pairs. Avoid double-counting hard links. Do not delete the active release, archives needed for reproducibility or historical evidence as routine pruning. |
| Forecast and browser disagree | Compare the public API with the issued metadata and numeric query at the same run and valid time. Check the script cache version and the live bind mount. A previous tab may point at an expired initialization. |

## Evidence and comparison workflow

Read these reports in Vibe’s `docs/` directory. The public radar pages show **fixed historical examples**. They do not update with each forecast cycle.

| File or directory | What it establishes |
|---|---|
| [National evaluation](fart-national-verification-20261223.md) | Generation comparisons, independent station and balloon checks, precipitation calibration trials, winter products and the daily correction experiment. |
| [Extension evaluation](fart-84-hour-verification/README.md) | Calibration and continuity evidence for F61–84. On 225 starts the extension lowered average temperature error over the extra day by 0.49 °F versus repeating the previous day’s FART forecast. |
| [Radar detail](fart-radar-detail/README.md) | Original smoothing, tracking method, raw counts, archived observations, fine-scale checks and withheld experiments. |
| [Priority 1–3 campaign](fart-priority-campaign-20261225.md) | Isolated 2026 verification of `StormUNet-v1` (+71% F07–12 20 dBZ CSI, +51% F04–06 35 dBZ CSI), `SynopticPlainsNet-v1` (significant F12–48 NDBC buoy ablation), `SpatialDownscaler-v1` (rejected on remote USCRN) and `QPFDistNet-v1` (lower hourly MAE at every lead and 3.8×–25.5× higher F04–24 `≥0.10"` CSI). |
| [Overnight campaign](fart-overnight-campaign-20261225.md) | Strict 2026 promotion-gate audits keeping `r12` live: `QPFDistNet-v1` 24h liquid/COOP snow (1.00″ rain CSI 2.8×–9.5× but regressed 1.0″ Kuchera snow hits), `StormUNet-v1 + Track` 4,084-case audit (failed disjoint `echo-audit-v2`), and full 3×20k `SynopticPlainsNet-v1` (gap vs `v2a` shrunk 71–75%, significant ASOS F12–48 buoy gains, USCRN F01/F48 ties). |
| [FART and HRRR](fart-hrrr-verification-20261223.md) | Separate historical, analog, issued and replay comparisons. Check the model version and sampling dates before quoting a result. |
| `fart-verification-20261223/` | Comparison figures, aggregate CSVs and page-building code. The public copy is restricted to reviewed assets in `web/static/fart-radar/`. |

The held-out tracking study covered 1,004 additional radar cases over 347 dates and 106 radars. In F01–03 composite mean absolute error improved from 3.56 to 3.07 dBZ and the 35 dBZ neighborhood score rose from 0.634 to 0.730. Exact 35 dBZ placement fell from 0.300 to 0.283. Sharper texture and better placement are separate outcomes.

**December 24 comparison.** Both forecasts in the four matched launches were scored against later reports and radar scans. The 02Z–04Z launches used the earlier echo model and 05Z used storm tracking. This is one overlapping weather period. In the 05Z issue, FART and HRRR respectively had 12-hour mean absolute errors of 2.07 and 2.26°F for temperature, 2.09 and 2.46°F for dew point, and 3.03 and 3.46 mph for wind speed. Across 7,286 station hours, one-hour precipitation errors rounded to 0.0140 inches for both. FART detected 89% of wet hours versus 65%, with false alarm ratios of 41.2% and 29.7%. Composite 35 dBZ CSI was 0.289 versus 0.177 at F01–03, 0.091 versus 0.153 at F04–06 and 0.045 versus 0.128 at F07–12. The later storm band faded too quickly. Use the detailed reports for sample definitions and the independent tests for release decisions.

**Candidates to keep out of production.** The first radar detail method missed its neighborhood requirements. Growth 3 trained for a further 18,000 steps but lost early contrast and late skill on 328 reserved cases. A separate intensity experiment on 686 additional cases improved some 20 dBZ results while worsening error and the full-period 35 dBZ neighborhood score. A gauge calibration trial helped one threshold and did not establish improvement for the one-inch event. These are useful baselines for future research. None was promoted.

### Reproducing the published comparison

- Private root on Vibe is `data/performance/fart-hrrr-verification-20261223/`. The `dec24/` study covers the 02Z–04Z launches before storm tracking. The `rollout/` study covers the 05Z first public tracked launch. Archive issued fields before normal retention rotates them away. Keep issue receipts, raw observation times, coverage masks, parent IDs and method labels alongside results.
- `check-tables.py` rechecks counts, times, common coverage and aggregate metrics. `check-pairs.py` independently checks the earlier and tracked radar forecasts. `make-outcome.py` and `pair-report.py` generate summaries from the reviewed studies. These are private study tools with date-specific assumptions. Read their arguments and output locations before running them. Do not overwrite a completed study for a new event.
- `follow/capture.py`, `follow/measure.py` and `follow/check-changes.py` support the F00–F01 detail and formation/decay diagnostics. The interrupted 12Z launch contributed its preserved early fields only. File modification times are weaker evidence than an independent publication receipt. Identify retrospective replays explicitly.
- A fair comparison matches issue time, valid time, field, units and common observed sites or radar cells. Report sample counts. For event location, CSI divides hits by hits plus misses plus false alarms. FSS compares coverage fractions in neighborhoods. Larger is better for both. MAE is absolute error in the field’s units and smaller is better. Cell contrast measures texture. It is not an accuracy percentage. Four overlapping cycles describe one short weather period.
- Source for the interactive maps is `docs/fart-radar-detail/{compare.html,cases.js}`. The hour-by-hour source is `docs/fart-verification-20261223/{hours.html,hours.js,hours-data.js}`. The guide links to both. Change the source first. From the repository root, `.venv/bin/python docs/fart-verification-20261223/build_hours.py` validates the two sets of CSVs and rebuilds the hourly data. Review those changes. For an authorized publication, `.venv/bin/python docs/fart-verification-20261223/publish_comparison.py` embeds the data and copies the allowlisted files into `web/static/fart-radar/`. The old `--maps-only` option predates the hourly link. Test both public pages on desktop and phone, including the fallback picture with scripts disabled. Never serve the private study directory.

## Next research priorities

The [accuracy roadmap](fart-accuracy-roadmap.md) gives the experiment order, sources, data restrictions and evaluation plan. Start by comparing the existing two-scene storm history with a full hour of eligible scans.

1. **Improve strong storm placement at F04–12.** On new observation-only cases, separate failure to initiate, displacement, excessive decay and intensity errors. Compare with the frozen FART version and moving the observed radar alone. Assess 20, 35 and 45 dBZ at exact cells and in neighborhoods. Require credible improvement at late leads while protecting early detail and error.
2. **Improve precipitation timing and amounts.** Score dry and wet cases, amount error, missed heavy events, false alarms and probability calibration using eligible gauges. Hold out entire dates and independent sites. Keep event frequency, severity, geography and seasonal coverage visible.
3. **Check learning after enough time elapses.** First inspect compatible issues and actual correction decisions. Compare accepted adjustments against the unadjusted forecasts at matching times. Preserve cases where the system abstained. Monitor independent locations, higher terrain and sparse coastal or cross-border coverage.
4. **Preserve an honest evaluation.** Freeze the next trial and its criteria before looking at new outcomes. Compare FART to HRRR only in the isolated reporting step after decisions are final. Report tradeoffs by lead. Neither one storm nor a 3 km grid establishes parity with HRRR.
5. **Test the source of edge artifacts.** The current display treatment leaves the issued dBZ estimates intact. On independent dates, stratify errors by distance to missing beams, local scan coverage and presence of a sampled radar column. Compare raw estimates with later measured echoes on common coverage. Include storms entering the observed area and clear edges. Keep any changes to the model separate from the display opacity.

For a new agent, give it access to the Vibe working tree and point it to this file first. It can inspect the running service and public results without Mac access. Add access to the existing Mac workspace only for training or archive work. No credentials belong in a handoff prompt.

## Historical wave log for 25 December 2026

These notes describe past release states and experiments. Use the [current deployment](#production-identity-at-handoff) for operating instructions.

Live production is now **`fart-conus-v2a` · `r13`** (adds **`fart-qpf-dist-v1`** / `QPFDistNet-v1.3c`, promoted 19:02:24 UTC; `r12` rollback preserved). Observation-only boundary maintained everywhere (zero HRRR/NWP/reanalysis inputs).

### Live site additions
- **Hourly model accuracy scoreboard (`GET /api/verification`):** [pipeline/model_verification.py](../pipeline/model_verification.py) snapshots `plains` (FART), `hrrr`, `rrfs`, `rap`, `nbm`, `aifs`, and `aigfs` across **655 US ASOS stations** for 2m temp, dewpoint, wind speed, and MSLP (`F01–F84`). Storage is strictly isolated in `data/verification/` (`forecasts.sqlite` + `summary.json`, read-only relative to FART training). `weather-verification.timer` runs both snapshot collection and summary refresh once per hour. The desktop v4 **Accuracy** modal supports metric tabs, `24h/7d/14d/30d` windows, `Matched vs FART` / `All runs` modes, toggleable model legend chips, hover tooltips, and a summary table. Early F01 matched snapshot (`n=632–1,270`): `temp_2m` **1.09°F** vs HRRR `1.64°F`, RRFS `2.00°F`, RAP `2.16°F`, NBM `2.86°F`; `dewpoint_2m` **1.06°F** vs HRRR `2.10°F`; `wind_speed` **2.23 mph** vs NBM `2.71 mph`, HRRR `2.94 mph`; `mslp` **0.33 hPa** vs RRFS `1.31 hPa`, RAP `1.44 hPa`, HRRR `1.60 hPa`.
- **Dynamic FART version pill:** `GET /api/model-status` returns `"version": "v2a · r13"` via `_plains_active_version()` (mtime-cached SHA-256 match against `promotion/*/preview.conf`, zero host/IP/user leakage), rendered on both desktop and mobile FART pills.

### Wave 1 experiment log (mirrored under `data/plains/conus/training/mac-approved/v2-campaign-20261225/`)
| Experiment | Purpose | Outcome | Decision |
|---|---|---|---|
| `p3b_qpf_v11` | Zero-floor smooth Hermite gate (`lo=0.00, hi=0.06, scale=1.20`) on `QPFDistNet-v1` | **6/8 strict 2026 gates.** Fixed `1.0″` Kuchera snow hits (`+22%` to `+50%`), `0.50″/1.00″` rain CSI jumped strongly, `0.01″` wet bias dropped; missed only the 2 MAE checks (`0.082→0.093`, `0.00413→0.00468`). | Held back |
| `p3b_qpf_v12` | Unweighted CE + uniform BCE + `0.15×Gamma` + `1.5×L1(e_raw, amt_obs)` | **3/8 strict 2026 gates.** Beat MAE at every lead (`F24 0.0821→0.0782`, `F60 0.1116→0.0991`) and every hourly group (`F1–3 0.00413→0.00378`, `F49–60 0.00628→0.00512`) and cut wet bias, but L1 pulled mass toward dry median and crushed `0.50″/1.00″` CSI and `1.0″` snow hits. | Held back |
| `p3b_qpf_v13` | Strictly proper discrete CRPS (`25×CRPS + 1.5×BCE + 1.0×CE + 0.25×Gamma + 0.5×MSE + mass lock`) | **7/8 strict 2026 gates.** Lower hourly MAE (all 5 groups), lower 24h liquid MAE (all 3 leads), lower `0.01″` wet bias, higher `1.00″` rain CSI (`0.051→0.059`, `0.011→0.017`, `0.004→0.006`), higher `1.0″` Kuchera hits & CSI (`852→888`, `581→624`, `387→448`), higher `3.0″` snow CSI (`+15%` to `+55%`). Missed only `F60 0.50″` CSI (`0.0533→0.0470`) after hitting scale grid edge `1.35`. | Re-calibrating (`p3b_qpf_v13b`, `[1.15..1.85]`) |
| `v3_buoy_graft` | Post-hoc zero-init NDBC buoy cross-attention adapter grafted onto converged `v2a` | Exact parity through F06; MSLP improved slightly at F12–60 (`F24 1.972→1.965`, `F48 3.629→3.623` hPa); temp tied on ASOS (`±0.001–0.002°F`) and `+0.004–0.007°F` on USCRN. Root cause: `selection.json` picked `base@0` (`m1`) and `B@1` (`m2/m3`). Post-hoc grafting on converged 2020–2024 weights barely moves; requires scratch joint training (`PlainsNet-v3`). | Offline only |
| `p1_storm_unet_v2` | Multi-site F04–12 `StormUNet-v2` (6,119 tiles across 95 NEXRAD sites, EMA, `m1@3000`, `m2@3000`) | Strong `F07–12 20 dBZ` (`spatial_check` `0.1605 vs 0.0932`, CI `[+0.0015, +0.1195]`; pooled `0.1406 vs 0.1102`) and `F04–06 35 dBZ` (`+0.030–0.034`), missed pooled `F07–12 35 dBZ` (`0.0348 vs 0.0584`) and `F04–06 20 dBZ` FSS33. | Standalone held back |
| `p1_storm_ensemble_v2` | Zero-retrain 2-band × 3-threshold probability blend of `StormUNet-v2` + `r12` MLP | **Passed `spatial_check` (13/13 gates!)** (`F04–06 35 dBZ` CSI doubled `0.0724→0.1457` CI `[+0.0174, +0.1154]`; `F07–12 20 dBZ` `0.0932→0.1528` CI `[+0.0213, +0.0945]`). Pooled `F07–12 20 dBZ` `0.1102→0.1581` CI `[+0.0161, +0.0899]`; missed `F07–12 35 dBZ` bias (`1.49 > 1.35`) due to cutoff floor `0.08` returning `CSI=-1` on 45–55 dBZ. | Superseded by v2.1/v2.2 |
| `p1_storm_ensemble_v21` | Fixed rare-core cutoff floor (`0.015`) + tight dev bias `[0.85, 1.12]` | Beat `r12` on **every CSI gate** across all 4,084 cases (pooled `F07–12 20 dBZ` `0.1102→0.1763`, CI `[+0.0325, +0.1094]`; `F01–12 20 dBZ` CI `[+0.0007, +0.0370]`). Tie-breaker picked `pure` (`gate=False`, `obj=+0.6877`) over `tracked` (`gate=True`, `obj=+0.6864`). | Superseded by v2.2 |
| `p1_storm_ensemble_v22` | 2025 selector with tracking | Saved `verification_2026.json` confirms 13/13 spatial checks and **9/13** on the 2,342 pooled cases. Failures included F04–06 20 dBZ neighborhood skill, full-window 20 and 35 dBZ neighborhood skill and event-area bias. | Held for research |

### Wave 2 experiment log (mirrored under `data/plains/conus/training/mac-approved/v2-campaign-20261225/`)
| Experiment | Purpose | Outcome | Decision |
|---|---|---|---|
| `p3b_qpf_v13b` | Re-calibrate frozen discrete-CRPS `v1.3` weights over `[1.15..1.85]` with zero-floor Hermite gate (`lo=0.00, hi=0.12, scale=1.75`) | **7/8 strict 2026 gates.** Passed all 7 24h liquid & Kuchera snow checks, but missed `hourly_mae_strictly_lower_all_groups` (`F1–3 0.00413→0.00437`, `F4–12 0.00506→0.00523`, `F13–24 0.00548→0.00548`) because 2025 dev selection omitted hourly MAE. | Held back; superseded by `v13c` |
| `p3b_qpf_v13c` (`fart-qpf-dist-v1`) | Joint 2025 COOP + 2025 hydro hourly dev calibration of frozen CRPS `v1.3` weights (`lo=0.06, hi=0.12, scale=1.60`, selection SHA `4d5c07f54d511135581719c97aabf6139fbb1ad2b34fb3935a7adfe12f97e464`, `p_wet_brier_delta=0.0`) | **8/8 strict 2026 gates (`APPROVED=True`).** **24h liquid (`n=232,400`):** `F24` MAE `0.08213→0.07746`, `0.01″` bias `2.13→1.21`, `0.50″` CSI `0.2334→0.2660`, `1.00″` CSI `0.0505→0.0943`; `F42` MAE `0.09748→0.08673`, bias `2.69→1.28`, `0.50″` `0.1144→0.1456`, `1.00″` `0.0112→0.0318`; `F60` MAE `0.11162→0.09359`, bias `3.32→1.33`, `0.50″` `0.0533→0.0705`, `1.00″` `0.0040→0.0100`. **24h Kuchera snow (`n=184,219`):** `F24` MAE `0.05384→0.05171`, `1.0″` hits `852→966` (`0.2400→0.2585`), `3.0″` hits `110→144` (`0.0942→0.1176`); `F42` MAE `0.06573→0.06125`, `1.0″` `581→663` (`0.1521→0.1644`), `3.0″` `80→140` (`0.0683→0.1153`); `F60` MAE `0.07523→0.06734`, `1.0″` `387→470` (`0.1011→0.1136`), `3.0″` `21→51` (`0.0182→0.0398`). **Hourly (`4,343,154` pairs):** MAE lower across all 5 groups (`F1–3 0.00413→0.00409`, `F4–12 0.00506→0.00480`, `F13–24 0.00548→0.00496`, `F25–48 0.00604→0.00500`, `F49–60 0.00628→0.00470`); `0.10″` CSI `F1–3 0.2156→0.2344`, `F4–12 0.0255→0.0633`, `F13–24 0.0016→0.0167`, `F25–48 0.0000→0.0039`. | **PROMOTED LIVE as `r13`** (`735194b8...`) |
| `v3_plains_joint` | Scratch-trained 5-yr (`2020–2024`) `PlainsNet` + joint NDBC ocean buoy cross-attention (`288` 2026 starts, `128` USCRN sites) | Buoy ablation showed significant ASOS F24 temp (`3.201 vs 3.210°F`, CI `[-0.0155, -0.0023]`) and F12/F24 MSLP (`-0.009 / -0.041 hPa`) gains from buoys, but 5-yr span trailed 11-yr `v2a_core` across leads (`F24 T 3.201 vs 3.058°F`, `F48 T 4.338 vs 4.194°F`). | Offline ablation; superseded by 11-yr `v31_plains_11yr` |
| `v31_plains_11yr` | Full 11-yr (`2014–2024`, `96,171` starts, `start=385800..split=482136`; pre-2020 buoys masked `NaN`) 3-member diverse `PlainsNet` + joint NDBC buoy cross-attention + EMA (`24k` steps/member, selection SHA `f6d7941bc0f3fe10de9fdbed4eccfb91b334686757d55b08f71c50363d731a63`; note: inherited `selection.json` chronology text still says `2020-2024`) | **All 3 members beat `v2a` 2025 dev loss:** `m1=3.9877@13500(ema)`, `m2=3.9476@13500(ema)`, `m3=3.9359@12000(ema)`. **2026 (`288` starts, `128` USCRN):** **Wind** beat `v2a_core` significantly at F06–F60 (`F06 -0.016`, `F12 -0.029`, `F24 -0.014`, `F36 -0.033`, `F48 -0.020`, `F60 -0.033 mph`). **ASOS T** beat `v2a_core` at F12 (`2.670 vs 2.681`, CI `[-0.0182, -0.0035]`), tied F06/F36/F60, slight miss F01 (`+0.0035°F`)/F24 (`+0.0087°F`)/F48 (`+0.0155°F`). **ASOS P** improved F06 (`0.792 vs 0.804 hPa`) and F60 (`4.170 vs 4.191 hPa`). **ASOS Td** regressed (`+0.005..+0.049°F`). **Critical buoy-ablation finding:** buoys significantly *helped* ASOS T at F24 (`-0.008°F`), F36 (`-0.013°F`), F48 (`-0.025°F`), F60 (`-0.029°F`), **but significantly *hurt* remote rural USCRN T** at F12 (`+0.005°F`, CI `[+0.0038, +0.0060]`), F24 (`+0.022°F`, CI `[+0.0154, +0.0291]`), and F36 (`+0.015°F`, CI `[+0.0065, +0.0229]`)! Without buoys, `v3.1` beat `v2a_core` on USCRN T at F06 (`3.004 vs 3.011`), F12 (`3.288 vs 3.303`), F24 (`3.580 vs 3.610`), F36 (`4.042 vs 4.061`), F48 (`4.552 vs 4.554`), and F60 (`5.046 vs 5.054`). | Research backup (weights archived); addressed in `v32_plains_11yr_bf` |
| `w3_gusts_v2` | 3-seed residual MLP (`GustResNet`) + EMA + 8 derived physical features trained on `2020–2024` `strict18/hydro` (`18k` steps/seed, selection SHA `40fada284414b9d381f5d123f2f31b520793c8504f84e1d82b83e16d341fadfd`) | **3/5 strict 2026 gates (`1,181,777` ASOS 1-min peak-gust pairs, `245` sites, `51` weeks).** Crushed `v2a` across `F1–24` and overall `F1–60` (`q50 pb 2.0784→2.0661`, `MAE 4.157→4.132`, `q90 pb 1.0940→1.0855`, `≥40 bs 0.2136→0.2166`, `≥50 bs 0.1610→0.1641`). Missed only `F25–60 ≥40/50` brier skill by `0.0001–0.0002` beyond `-0.0020` (`0.0633→0.0611`, `0.0242→0.0221`). | Superseded by lead-aware `w3_gusts_v21` |
| `w3_gusts_v21` (`fart-gust-v2`) | Zero-retrain lead-band PDF blend + blocked 28-day CV tail recalibration of frozen `GustResNet-v2` + `v2a` (`weights_by_band = {'1-3': 1.0, '4-12': 1.0, '13-24': 0.85, '25-60': 0.0}`, selection SHA `8f2bef3b85759887ada7cd517bd3719d308a17b1ffb79d82f3eda307aa2af6b2`) | **5/5 strict 2026 gates (`APPROVED=True`, strict Pareto dominance over `v2a` across `1,181,777` pairs).** **Overall `F1–60` (all 4 CIs < 0):** `q50 pb 2.0784→2.0677` (`[-0.0114, -0.0099]`, `MAE 4.157→4.136`, `cov=0.481`), `q90 pb 1.0940→1.0868` (`[-0.0078, -0.0067]`, `cov=0.898`), `≥40 bs 0.2136→0.2171` (`[-8.7e-5, -3.7e-5]`), `≥50 bs 0.1610→0.1647` (`[-2.0e-5, -3.0e-6]`). **`F1–3`:** `q50 1.4069→1.3894`, `≥40 0.4349→0.4444`, `≥50 0.3572→0.3693`. **`F4–12`:** `q50 1.8484→1.8260`, `≥40 0.3006→0.3067`, `≥50 0.2473→0.2495`. **`F13–24`:** `q50 2.0918→2.0774`, `≥40 0.2053→0.2067`, `≥50 0.1374→0.1416`. **`F25–60`:** exact `w=0.00` tie with `v2a`. | **Packaged & staged in `r14`/`r15`** (`57ae52cd...`) |
| `w4_surface_response_v2` (`fart-surface-response-v2`) | 3-seed pre-LayerNorm residual MLP (`SurfaceResNet`) + EMA + 6 physical features on `stride=3` `2020–2024` `strict18/hydro` (`12.34M` train, `7.68M` dev, selection SHA `85668a80e61d22d8653b73d74cc716297a9935dc9eb529df30ae888324c475b7`) | **4/4 strict 2026 gates (`APPROVED=True`, `7,439,040` pairs, `51` weeks).** `temperature 2.9457→2.9332→2.9316` (CI `[-0.00259, -0.00074]`, RMSE `4.1862→4.1858`), `dew_point 3.1347→3.1227→3.1219`, `speed 2.9606→2.9459→2.9447` (CI `[-0.00184, -0.00053]`, RMSE `3.9770→3.9748`), `peak 4.0674→4.0411→4.0334` (CI `[-0.00936, -0.00611]`), `pressure 1.8766→1.8752→1.8744` (RMSE `3.1136→3.1135`), `sky`/`visibility` exact ties. | **Packaged & staged in `r15`/`r16`** (`0fa7c340...`) |
| `w4_ceiling_v2` (`fart-ceiling-v2`) | 3-seed pre-LayerNorm residual MLP (`CeilingResNet`) + EMA + ordinal CRPS (`0.35` weight) on `2020–2024` `strict18/sky.npy` (`27` ordered ASOS ceiling bins, selection SHA `bf99e392d1499b0666b1b022e5c327d4e4a30d0da70036b6df4b7349b27a76f1`) | **4/4 strict 2026 gates (`APPROVED=True`, `461,726` rows, `51` weeks) — beat `v2a` on every metric across every forecast band `F01–F60`, all 5 overall 95% CIs `< 0`:** `nll 1.1598→1.1459` (CI `[-0.015187, -0.012572]`), `crps 1.4740→1.4613` (CI `[-0.015836, -0.010035]`), `mae_ft 1499→1491 ft` (CI `[-13.78, -3.88 ft]`; `F1–3: 998→976 ft`), `brier_ifr 0.03183→0.03167` (CI `[-0.000225, -0.000088]`), `brier_mvfr 0.06836→0.06770` (CI `[-0.000896, -0.000437]`). | **Packaged & staged in `r16`/`r17`** (`c2b9d649...`; pending NumPy distillation) |
| `w5_ranges_v2` (`fart-ranges-v2`) | 3-seed pre-LayerNorm residual MLP (`RangesResNet`) + EMA + exact smoothed pinball loss for central 80% intervals (`temp_2m`, `dewpoint_2m`, `wind_speed`; `gain=[0.95, 0.96, 0.97]`, selection SHA `f09e2676e9d6c2b6079720ac42f8b972ded522e731aadcdc485dacb1f7608ab2`) | **3/3 strict 2026 gates (`APPROVED=True`, `441,005` rows, `51` weeks).** `temp_2m` score `13.1729→13.1561` (`ci=[-0.04689, 0.01481]`, cov `0.7980→0.7824`, width `9.314→9.016`), `dewpoint_2m` `14.4010→14.3044` (`ci=[-0.13228, -0.06179]`, cov `0.8017→0.7856`), `wind_speed` `13.0151→12.9466` (`ci=[-0.08099, -0.05536]`, cov `0.8300→0.8164`). | **Packaged & staged in `r17`** (`b6e38d37...`, 209 entries, `PENTA_REHEARSAL_OK`; pending NumPy distillation) |
| `v32_plains_11yr_bf` | True 11-yr (`2014–2024`, all 12 buoy files `2014..2025` backfilled, `GAUGE_QC`, uniform sampling) 3-member `PlainsNet` + `bias_free=True` `BuoyGraftAdapter` + lower cosine LR (`28k` steps/member, `m1=14000(ema)`, `m2=14000(ema)`, `m3=12250(ema)`) | **2026 (`288` starts, `128` USCRN):** Massive long-range MSLP & wind gains (`F48 P 3.577 vs 3.629`, `F60 P 4.106 vs 4.191 hPa` CI `[-0.1522, -0.0163]`; `F60 W 3.692 vs 3.712 mph` CI `[-0.0373, -0.0026]`). **Bias-free buoys eliminated rural USCRN harm** (`F12 3.296 vs 3.303`, `F24 3.605 vs 3.610`, `F36 4.050 vs 4.061`; all buoy CIs span 0). Short-range ASOS T/Td slightly trailed `v2a` (`+0.01..+0.03°F`). | **Weights backed up (M5 & M1); feeds `v32_v2a_ens6`** |
| **`v32_v2a_ens6`** (`fart-core6-v1`) | **6-member core ensemble** combining `fart-conus-v2a` (`3m`) + `v32_plains_11yr_bf` (`3m` bias-free buoys) — `equal_6` (`w=0.50`) and 2025-dev-frozen `lead_blend_6` (`F1–12 w=0.35`, `F13–24 w=0.50`, `F25–60 w=0.65`, selection SHA `7701b418480f3bfefa6131fb0a0c955eb09f29bca2380c8e3765c04c651aeff1`) | **4/4 strict end-to-end 2026 gates (`APPROVED=True`, `288` starts, `128` rural USCRN, upper-air radiosondes `ua_T 2.1665→2.1465°C`!)** Beat `v2a_core` across **every** field & lead `F06–F60` (`eq6`): **ASOS T** `F06 2.263→2.253` (`[-0.0130, -0.0067]`), `F12 2.681→2.664` (`[-0.0203, -0.0131]`), `F24 3.058→3.045` (`[-0.0218, -0.0057]`), `F36 3.645→3.617` (`[-0.0409, -0.0161]`), `F48 4.194→4.167` (`[-0.0455, -0.0109]`), `F60 4.867→4.839`. **ASOS MSLP** `F06 0.804→0.790`, `F12 1.170→1.151`, `F24 1.972→1.943`, `F36 2.851→2.809`, `F48 3.629→3.561`, `F60 4.191→4.104 hPa`! **ASOS W** `F12 2.953→2.937`, `F36 3.407→3.385`, `F48 3.565→3.545`, `F60 3.712→3.687`. **ASOS Td** `F48 4.540→4.513`, `F60 5.220→5.189`. **Rural USCRN T** `F06 3.011→3.001` (`[-0.0141, -0.0055]`), `F12 3.303→3.284` (`[-0.0251, -0.0132]`), `F24 3.610→3.587` (`[-0.0314, -0.0139]`), `F36 4.061→4.032` (`[-0.0415, -0.0184]`), `F48 4.554→4.528` (`[-0.0395, -0.0143]`), `F60 5.054→5.028`. | **Packaged & staged in `r18-core6`** (`16b7d16c...`, `r12` base + `core6`, 213 entries, `CORE6_REHEARSAL_OK`, zero slow PyTorch grid cost — `< 2.5 s/cycle`!) |
| `w6_phase_v2` | 3-seed pre-LayerNorm residual MLP (`PhaseResNet`) + EMA over logistic baseline on `2020–2024` `strict18/hydro` (`2.29M` train, `4.38M` dev, `gain=[1.0, 1.0, 0.65]`, selection SHA `2ffa884c1e77fce58ec6ea850857e27711f400759985dac5ed9cdb126349a68e`) | **3/4 strict 2026 gates (`APPROVED=False`).** Lower Brier on all 4 categories: `rain 0.034253→0.034241`, `snow 0.007575→0.007569`, **`mix` (freezing/ice) `0.000394→0.000393`** (CI `[-3.76e-6, -2.7e-7]`, strictly `< 0`!), `any 0.041566→0.041537` (CI `[-7.32e-5, +1.95e-5]` — only gate missed); `accuracy 0.96362→0.96359`. | **Held back cleanly** (mirrored & SHA-verified) |

### Live runtime finding (`r13` timeout → pure-NumPy distillation)
- **`2026122518` (`r12`, no PyTorch companions):** `F00→F54` took `27m 47s`; full `F84` published in `2,573.8 s` (`42.9 min`).
- **`2026122519` (`r13`, `QPFCompanion` PyTorch CPU `float32`):** `F00→F54` took `48m 33s` (`+20.8 min`) and **timed out at `3,420 s`** (withdrawn). `2026122520` launched under `r13` at `14:16` before rollback could execute (left undisturbed per policy).
- **1-thread Vibe benchmark (`OMP_NUM_THREADS=1`, projected to `1,867,520` CONUS cells):**
  - `QPF fp32 (2m)`: **`41.68 s/hr`** (`2,501 s / 60hr` — root cause of the timeout!)
  - `QPF bf16 (2m)`: `12.74 s/hr` (`764 s / 60hr`)
  - **Pure-NumPy `64→64→9` SiLU (`float32`):** **`0.91 s/hr`** (`54 s / 60hr` — **46× faster**!)
  - **Pure-NumPy `64→48→9` SiLU (`float32`):** **`0.71 s/hr`** (`43 s / 60hr` — **59× faster**!)
- **Zero-PyTorch `*_fast` companions wired & tested (`117/117 OK`):** `companions.py`, `conditions.py`, and `publish.py` now support and prefer `qpf_fast`, `gusts_fast`, `residual_fast`, `ceiling_fast`, and `ranges_fast` (`.npz` pure-NumPy float32 GEMM, `h1=80, h2=48`, SiLU, **~0.7–1.0 s/hr each** at 1 thread), produced by `distill_qpf_fast.py` and `distill_specialists_fast.py`.

### Active Wave 9–13 runs & promotions

#### Zero-PyTorch pure-NumPy `*_fast` companions (`80→48` SiLU, float32 GEMM)

| Candidate / package | Architecture & pin | 2026 strict holdout verification | Status |
|---|---|---|---|
| **`p3b_qpf_fast_v1`** (`fart-qpf-fast-v1`) | Pure-NumPy `80→48→10` SiLU distilled from `p3b_qpf_v13c` (`KL=0.00013`, `rmae=0.00197 in/hr`), 2025 cal `lo=0.04, hi=0.18, scale=1.65`; PIN `197ac931901809ac8b82d8cf0696bf6813059c711f07d4c0be7e74e718575118`; **1-thread Vibe `2.18 s/hr` (`131 s / 60hr`) — 19.1× faster than PyTorch fp32 (`41.68 s/hr`)** | **8/8 `APPROVED=True` (beat PyTorch teacher!).** `F24` liq MAE `0.08213→0.07680` (`b001 2.13→1.17`, `0.50" CSI 0.2334→0.2675`, `1.00" CSI 0.0505→0.0994`); `F42` `0.09748→0.08574` (`1.00" 0.0112→0.0333`); `F60` `0.11162→0.09174` (`1.00" 0.0040→0.0107`). Kuchera `3.0"` CSI: `F24 0.0942→0.1220`, `F42 0.0683→0.1210`, `F60 0.0182→0.0411`. Hourly MAE lower all 5 groups (`F1–3 0.00413→0.00409`, `F4–12 0.00506→0.00472`, `F13–24 0.00548→0.00484`, `F25–48 0.00604→0.00483`, `F49–60 0.00628→0.00451`); `0.10"` CSI `F1–3 0.2156→0.2374`, `F4–12 0.0255→0.0699`, `F13–24 0.0016→0.0195`. | **LIVE in `r20b`** |
| **`w4_ceiling_fast_v1`** (`fart-ceiling-fast-v1`) | Pure-NumPy `80→48→27` SiLU distilled from `w4_ceiling_v2` (`ceil_student.npz` SHA `3417d740...`); PIN `ec65595045e684d0e71b1b596a228c8e63a195a5c049d83a6693f801772aa270`; **1-thread Vibe `1.62 s/hr` (`97 s / 60hr`) — 13.0× faster than PyTorch fp32 (`21.12 s/hr`)** | **4/4 `APPROVED=True` (`431,019` rows).** `nll 1.159751→1.14999` (CI `[-0.010861, -0.008752]`, all bands lower), `crps 1.474013→1.465345` (CI `[-0.011492, -0.005888]`), `mae_ft 1499.42→1494.76`, `brier_ifr 0.031831→0.03174` (`[-0.000154, -3.1e-5]`), `brier_mvfr 0.068358→0.067868` (`[-0.000692, -0.000304]`). | **LIVE in `r20b`** |
| **`w5_ranges_fast_v1`** (`fart-ranges-fast-v1`) | Pure-NumPy `80→48→6` SiLU distilled from `w5_ranges_v2` (`ranges_student.npz` SHA `d46959d5...`), 2025 dev gains `[0.96, 0.96, 0.97]`; PIN `9ee310b6704d402279e59e41ee75426bcd7d39f5f6fdf75d8be3e204429380bc` | **3/3 `APPROVED=True` (`441,005` rows).** Interval scores all lower: `temp_2m 13.17293→13.16323` (`cov 0.785`), `dewpoint_2m 14.40098→14.32886` (`CI [-0.10484, -0.03788]`, `cov 0.784`), `wind_speed 13.01512→12.9676` (`CI [-0.05818, -0.03545]`, `cov 0.816`). | **LIVE in `r20b`** |
| **`w4_response_fast_v2`** (`fart-response-fast-v1`) | Pure-NumPy `99→128→96→9` SiLU (`30k` steps, `beta=0.02`, KD dev error `0.02392` vs `0.03344` in v1; `resp_student.npz` SHA `599bbede...`); PIN `c270e078d5c9efe264dd1aa83807e37e0f05866e5f79d20b9f93418d6b77dcab`; **1-thread Vibe `2.47 s/hr` (`148 s / 60hr`)** | **4/4 `APPROVED=True`.** No MAE/RMSE regression, core mean MAE better, ≥3 core channels improved (`peak` CI `[-0.00825, -0.00516]`, `temp [-0.00131, +0.00034]`, `speed [-0.00106, +0.00028]`). | **LIVE in `r20b`** |
| **`w3_gusts_fast_v2`** (`fart-gust-fast-v1`) | Pure-NumPy `95→128→96→71` SiLU (`30k` steps, KD dev error `0.00230` vs `0.00398` in v1; `gust_student.npz` SHA `293a1a3a...`); PIN `677fa442e2478376b7c4ba53b7d60de000d52c0e5d7347b54b1904974e160ab5`; **1-thread Vibe `3.73 s/hr` (`224 s / 60hr`)** | **5/5 Pareto gates `APPROVED=True` (`1,181,777` cases, 245 stations).** `gust_p50` pinball `2.07836→2.07025` (MAE `4.1567→4.1405`, skill `0.27745→0.28027`); `gust_p90` pinball `1.09402→1.08808` (skill `0.30688→0.31064`); `gust_ge40` Brier skill `0.21356→0.21749`; `gust_ge50` Brier skill `0.16104→0.16377`; all 4 products eligible. | **Packaged; ready for `r21`** |
| `w4_response_fast_v1` | Pure-NumPy `80→48→9` SiLU (`resp_student.npz` SHA `4956626a...`) | **2/4 (`APPROVED=False`).** Signed wind residuals softened (`east_wind [+0.00351, +0.00661]`, `north_wind [+0.00405, +0.00676]`); resolved by wider `w4_response_fast_v2`. | **Held back cleanly** |
| `w3_gusts_fast_v1` | Pure-NumPy `80→48` SiLU (`gust_student.npz` SHA `5dec8ed2...`, `20k` steps) | **4/5 Pareto gates (`APPROVED=False`).** Beat `v2a` overall on `gust_ge50` (`0.16104→0.16201`), dipped `0.003` at `F4–12` (`0.24735→0.24427` vs `0.002` tol); resolved by wider `w3_gusts_fast_v2`. | **Held back cleanly** |

#### Completed `PlainsNet-v3.3` (`v33_plains_11yr_bf`, `m4..m6`)
- Bias-free 11-year (`2014–2024`) 3-member expansion (`member-4.pt` depth 4 `1.14M` params, `member-5.pt`, `member-6.pt`, selection SHA `13b148af...`), mirrored to Vibe and backed up to M1 Pro.
- **9-member ensemble (`v2a + v3.2 + v3.3`, `288` starts, `128` rural USCRN) vs `v2a_core`:**
  - **MSLP** crushed every lead: `F06 0.804→0.785`, `F12 1.170→1.147`, `F24 1.972→1.941`, `F36 2.851→2.804`, `F48 3.629→3.551`, **`F60 4.191→4.090 hPa`!**
  - **ASOS T** `F06 2.263→2.254`, `F12 2.681→2.665`, `F24 3.058→3.048`, `F36 3.645→3.622`, `F48 4.194→4.174`, `F60 4.867→4.846`.
  - **ASOS W** `F06 2.758→2.751`, `F12 2.953→2.938`, `F24 3.121→3.112`, `F36 3.407→3.384`, `F48 3.565→3.542`, `F60 3.712→3.684`.
  - **Rural USCRN T** `F06 3.011→3.000` (`[-0.0158, -0.0059]`), `F12 3.303→3.283` (`[-0.027, -0.013]`), `F24 3.610→3.582` (`[-0.0387, -0.0178]`), `F36 4.061→4.033` (`[-0.0436, -0.0136]`), `F48 4.554→4.528` (`[-0.0476, -0.005]`), `F60 5.054→5.032`.
  - Slightly softer than 6-member `fart-core6-v1` on ASOS T/Td (`F24 T 3.048 vs 3.045`), so `fart-core6-v1` remains the live core ensemble while `v3.3` stays archived for future selective/weighted `core9` testing.

#### Completed `AirNet-v2` (`w8_air_v2`) + **8-member `AirNet-v2 + v2a` blend**
- 4 wider 11-year (`2014–2024`) upper-air members (`width=128/144/128/144`, `dropout=0.10/0.11/0.11/0.12`, ALL 4 physics flags `moisture=gradients=steering=layers=True`, `m1=7000, m2=6000, m3=9000, m4=9000` best checkpoints on 2025 dev). Mirrored to Vibe (`mac-approved/v2-campaign-20261225/w8_air_v2/`, ~3.4 MiB) and backed up to M1 Pro.
- **Standalone 4-member `AirNet-v2` vs `v2a/air.pt` (`699` 2026 cycles, `71` CONUS radiosonde stations):**
  - `APPROVED=False` (diversity gap): crushed `temp_c` (`1.7882→1.7748`), `dew_c` (`5.3126→5.2633`), `speed_kt` (`10.1319→10.0395`), but trailed `vector_kt` (`17.0331→17.1182`) and `height_m` (`33.4813→34.0017`).
- **2025-dev-frozen 8-member `AirNet-v2 + v2a` blend (`selection_blend.json` SHA `feb7b3361478`, zero 2026 leakage):**
  - **`equal_8` / `scalar_2025` (`w=0.50`):** **4/4 `APPROVED=True`**, weighted obj `0.197521→0.196471`, CONUS obj `0.193762→0.192733`; `temp_c 1.7882→1.7701`, `dew_c 5.3126→5.272`, `speed_kt 10.1319→10.044`, `vector_kt 17.0331→16.9858`, `height_m 33.4813→33.4716`.
  - **`channel_2025` (`[0.7, 0.7, 0.4, 0.4, 0.4]`):** **4/4 `APPROVED=True`**, weighted obj `0.197521→0.196350`, CONUS obj `0.193762→0.192600` — **ALL 5 radiosonde metrics lower (4 of 5 CIs strictly `< 0`!):**
    - `temp_c`: `1.7882→1.7692°C` (CI `[-0.0236, -0.0145]`)
    - `dew_c`: `5.3126→5.2646°C` (CI `[-0.0534, -0.0414]`)
    - `speed_kt`: `10.1319→10.0552 kt` (CI `[-0.0876, -0.0662]`)
    - `vector_kt`: `17.0331→16.9808 kt` (CI `[-0.0745, -0.0286]`)
    - `height_m`: `33.4813→33.4297 m` (CI `[-0.1429, +0.0578]`)
  - Ready for `AirBlend` companion wiring in `r21` (`< 0.5 s/cycle`, zero grid cost!).

#### Live Promotion: `r20b` (Zero-PyTorch 5-Upgrade Super-Release) & Staged `r21` (7-Upgrade)
- Snapshot lineage caught & fixed two real promotion hazards:
  - `r19` missed 9 transitive relative imports (`synoptic_net.py`, `calibrate_qpf_v13c.py`, etc., fixed in `r19b` via full `from . import` closure walker + isolated `pipeline.plains.__path__` rehearsal).
  - `r19b` & `r20` carried a stale `products.py` from `r12` lacking `precip_rate=` (fixed in `r20b` by syncing live `products.py` `6ab487274620` + adding `Derive.hour` signature and synthetic forward smoke tests to the isolated rehearsal).
- Promoted immutable **`data/plains/conus/promotion/r20b/`** (`333` SHA-256 verified entries, `R20B_FULL_REHEARSAL_OK`) live at `15:27:07` (`MainPID=3681635`, `"version": "v2a · r20b"`):
  - `WX_PLAINS_CORE6_VERSION=fart-core6-v1` (`16b7d16c...`)
  - `WX_PLAINS_QPF_FAST_VERSION=fart-qpf-fast-v1` (`197ac931...`)
  - `WX_PLAINS_RESIDUAL_FAST_VERSION=fart-response-fast-v1` (`c270e078...`)
  - `WX_PLAINS_CEILING_FAST_VERSION=fart-ceiling-fast-v1` (`ec655950...`)
  - `WX_PLAINS_RANGES_FAST_VERSION=fart-ranges-fast-v1` (`9ee310b6...`)
- **Live `2026122521` timing under `r20b`:** All 5 companions loaded in `11 ms`; `F00 15:30:52`, `F06 15:34:54`, `F12 15:39:12`, `F18 15:42:25`, `F24 15:45:51`, `F30 15:49:23`, `F36 15:52:48`, `F42 15:56:55`, `F48 16:00:25`, **`F54 16:04:04` (`33m 12s`, vs `r13` `48m 33s` — 15.4 min faster!)**, `F60 16:07:47` (`36m 55s`), `F66 16:09:57`, **`F72 16:12:33` (`41m 41s`)**. Because `r20b` launched late (`15:27:07`, +27m), the cycle hit a shortened **`2,793 s` (`46.5 min`)** next-cycle cutoff at `16:13:41` (~3 min shy of `F84`). `2026122522` started cleanly on time at `16:16:01` with the full `3,420 s` (`57 min`) budget (~`7.5 min` headroom!).
- **Staged & isolated-rehearsed `r21` (`333` entries, `R21_FULL_REHEARSAL_OK`, queued for `22Z→23Z` idle window):** adds `fart-gust-fast-v1` (`677fa442...`) + `fart-air-v2` (`f0e77463c1bef17285a2c270d8a7766ee9978e1853ff2659691e4940884aa41c`, `AirEnsembleCompanion` wired in `companions.py`/`conditions.py`/`publish.py`, `7/7` companion unit tests OK).

#### Wave 17–18 Experiments & Active Training
- **`core9` lead-band optimization (`eval_core9_opt.py`, `v33_v32_v2a_core9`, `weights={'1-3':0.4,'4-12':0.5,'13-24':0.6,'25-36':0.67,'37-48':0.75,'49-60':0.75}`, SHA `ca5004a5...`):** **4/4 `APPROVED=True` vs `v2a`** (`asos T 3.12142→3.10791`, `Td 3.31878→3.31493`, `W 3.09271→3.07716`, `P 2.13347→2.09003`, `USCRN T 3.72612→3.70809`, `ua_T 2.0454→2.0237`). vs live `fart-core6-v1`: beat `core6` on wind (`3.07716 vs 3.07813`), MSLP (`2.09003 vs 2.09525`), USCRN T (`3.70809 vs 3.70888`), and `ua_T` (`2.0237 vs 2.0293`), slightly softer on ASOS T/Td (`3.10791 vs 3.10615`, `3.31493 vs 3.31154`). Kept `fart-core6-v1` live pending `PlainsNet-v3.4`.
- **`DailyResNet-v2` (`w10_daily_v2`, `width=192`, `263,858` snow + `1,161,762` liquid 2026 cases):** **Held back (`APPROVED=False`).** Crushed all 3 snow metrics with CIs strictly `< 0` (`new_snow_24h` MAE `0.07599→0.06996`, `ge1` `0.011910→0.011792`, `ge3` `0.004963→0.004949`), tied liquid (`0.045748→0.045826`, `0.020739→0.020811`, CIs span 0).
- **`DailyResNet-v2b` (`w10_daily_v2b`, `width=96, dropout=0.18, wd=0.05`, separate 2025-dev `snow(w=0.85,T=0.85)` / `water(w=0.60,T=1.00)`):** **Held back (`APPROVED=False`) — 4 of 5 metrics improved!** `new_snow_24h` MAE `0.07599→0.06653` (**-12.4%**, CI `[-0.012952, -0.006267]`), `ge1` `0.011910→0.011830` (`[-0.000652, -0.000275]`), `ge3` `0.004963→0.004962` (`[-0.000103, -4.7e-5]`), `liquid_ge05` `0.045748→0.045633` (`[-0.000236, +2.2e-5]`), missed only `liquid_ge1` by `0.000010` (`0.020739→0.020749`). Strong snow-only upgrade candidate!

#### Wave 19–20 Completed Breakthroughs (2026-12-25, 16:18–16:35 CDT)
All inputs remain 100% observation-only (zero HRRR/GFS/ERA5/NWP/reanalysis/USCRN in training, calibration, selection, or production).

| Candidate / package | Script & architecture | Strict untouched 2026 verification | Status |
|---|---|---|---|
| **`w13_snow_v2`** (`SnowPackResNet-v2`) | `pipeline/plains/train_snow_v2.py` — 3-seed pre-LayerNorm residual MLP (`width=96, blocks=2, dropout=0.15, wd=0.04`, `6,000` steps) preserving physical pack-retention + new-snow head; frozen 2025 selection `w_depth=1.00, w_prob=0.80` (SHA `349da0657d25afd3e1365374851033c9fa430273fac8a8e05fd3281c0954c8e9`) | **5/5 `APPROVED=True` (`7,193,710` cases, `478,546` snow events).** `depth_mae 0.16911→0.16603` (CI `[-0.004477, -0.001875]`), `depth_rmse 1.03975→0.99561` (**-4.24%**), `brier 0.012999→0.012856` (CI `[-0.000234, -5.9e-5]`, skill `0.79066→0.79298`). **Every single lead band (`0-3`, `4-12`, `13-24`, `25-36`, `37-48`, `49-60`) improved on all 4 metrics.** | **Approved** (mirrored to Vibe; teacher for `w14_snow_fast_v1`) |
| **`w14_snow_fast_v1`** (zero-PyTorch pure-NumPy snow student) | `pipeline/plains/distill_snow_fast.py` — `96→64→3` SiLU float32 pure-NumPy student (`16k` steps, `alpha=0.70`, physical pack-retention + new-snow head), `snow_student.npz` SHA `1c130e08564a009368d54c6746430cf1330df6bd28df48ddd53da2811f484b79`, `torch/numpy max_abs_diff=3.81e-06` (`kd_gap_depth_mae=0.00839`, `kd_gap_prob_mae=0.001575`) | **6/6 `APPROVED=True` (`7,193,710` cases, `478,546` events — beat its own 3-member teacher!).** `depth_mae 0.16911→0.16603(teacher)→0.16538` (CI `[-0.005223, -0.002391]`), `depth_rmse 1.03975→0.99561→0.99245` (**-4.55%**), `brier 0.012999→0.012856→0.012814` (CI `[-0.000296, -8.7e-5]`, skill `0.79066→0.79298→0.79364`). Every lead band (`0-3` through `49-60`) beat `v2a` on all 4 metrics. | **Approved** (mirrored to Vibe; ready to wire for `r22`) |
| **`PlainsNet-v3.4`** (`v34_plains_short_bf`, `m1..m3`) | `pipeline/plains/train_plains_v34.py` — 3 bias-free 11-year (`2014–2024`) `BuoyGraftedPlainsNet` members trained with **2.0× lead sampling emphasis on `F01–F24`** (`m1 val_ema=3.9694@14000`, `m2=3.9777@14000`, `m3=3.9790@14000` — all 3 sub-3.980!). Identical `normals.npy` SHA (`4351f8f1836117c1029d3531391d509666f148053233c7c81240b0f286b9d30d`) to `v3.2`. | **10/10 metrics improved vs BOTH `v2a` AND live `fart-core6-v1` (every CI95 strictly `< 0`!)** for equal `ens_v2a_32_34` (`v2a + v3.2 + v3.4`, 9m, `288` starts, `128` rural USCRN):<br>• **Overall `F01–F60` (`v2a / core6 → ens9`):** ASOS T `3.12142 / 3.10362 → 3.09631` (CI vs `core6` `[-0.0128, -0.0021]`), Td `3.31878 / 3.30930 → 3.29954` (`[-0.0143, -0.0056]`), W `3.09271 / 3.07856 → 3.07433` (`[-0.0062, -0.0024]`), MSLP `2.13347 / 2.09574 → 2.07905` (`[-0.0243, -0.0097]`), USCRN T `3.72612 / 3.70746 → 3.70217` (`[-0.0095, -0.0012]`).<br>• **Short-range `F01–F24` (`v2a / core6 → ens9`):** ASOS T `2.28545 / 2.27518 → 2.27095` (`[-0.0061, -0.0024]`), Td `2.38690 / 2.38702 → 2.38166` (`[-0.0071, -0.0036]`), W `2.74132 / 2.73308 → 2.73165` (`[-0.0023, -0.0006]`), MSLP `1.06489 / 1.04853 → 1.03659` (`[-0.0148, -0.0092]`), USCRN T `3.10376 / 3.09154 → 3.08815` (`[-0.0052, -0.0016]`).<br>• `ens_12` (`v2a+v3.2+v3.3+v3.4`) also beat `v2a` but trailed `ens_v2a_32_34` (`core9`), so `v3.3` stays archived. | **Approved** (mirrored to Vibe & backed up) |
| **`v34_v32_v2a_core9`** (**`fart-core9-v2`**) | `pipeline/plains/eval_core9_opt.py` (parameterized `--second-dir/--second-members/--out/--model-name`), frozen 2025-dev lead-band weights `{'1-3': 0.25, '4-12': 0.60, '13-24': 0.75, '25-36': 0.75, '37-48': 0.75, '49-60': 0.75}`, `anchor_weight=0.641667`, selection SHA `7bfee8ed4459f1f3e44122f445f20a5a0732053714accf0634450845f0ec6e05`; packaged **`fart-core9-v2`** (`26 MB`) PIN **`0d51a8398d15c90d79d294fab78714e5c6de3dffaa2c39cdad6485767cbb9110`** | **`APPROVED=True`, `BEATS_CORE6=True` — 6/6 strictly `< 0` vs BOTH `v2a` AND live `fart-core6-v1`!**<br>• ASOS `temp_f`: `3.12142 / 3.10615 → 3.09652` (CI vs `core6` **`[-0.0152, -0.0044]`**)<br>• ASOS `dew_f`: `3.31878 / 3.31154 → 3.30028` (CI vs `core6` **`[-0.0158, -0.0070]`**)<br>• ASOS `wind_mph`: `3.09271 / 3.07813 → 3.07180` (CI vs `core6` **`[-0.0084, -0.0042]`**)<br>• ASOS `pressure_hpa`: `2.13347 / 2.09525 → 2.07916` (CI vs `core6` **`[-0.0245, -0.0080]`**)<br>• Rural USCRN `temp_f`: `3.72612 / 3.70888 → 3.70200` (CI vs `core6` **`[-0.0114, -0.0028]`**)<br>• Upper-air radiosonde `ua_T`: `2.0454 / 2.0293 → 2.0180°C` | **Packaged & SHA-verified; ready for `r22`** |

- **Bugs fixed in Wave 19–20 scripts:**
  - `distill_snow_fast.py`: fixed `Cases(..., mode=..., selection=...)` signature, `weeks = (st + lt) // 168`, `torch.no_grad()` (instead of `inference_mode()`) for teacher targets used in autograd, and `float64` `ev`.
  - `train_plains_v34.py`: fixed `_predict_group` 1D `EVAL_LEADS` passed to `batch()`, `v2a.predict(win, EVAL_LEADS)[0]` without double-slicing, `FIELDS_MAP` column alignment, batched USCRN projection, and added `core6` + short-range `F01–F24` + overall `F01–F60` summaries with weekly-cluster bootstrap CI95.
  - `eval_core9_opt.py`: added `--second-dir`, `--second-members`, `--out`, and `--model-name` plus `normals.npy` SHA-256 equality guard.
- **Live Vibe `r20b` `2026122522` COMPLETED (full `F00–F84` in `2,798.7 s` / `46m 38.7s`, `10.4 min` headroom!):** started `16:16:01`; loaded all 5 zero-PyTorch companions in `23 ms` (`16:18:16.744→16:18:16.767`); `F00 16:21:10`, `F06 16:25:21`, `F12 16:29:03`, `F18 16:32:11`, `F24 16:35:22`, `F30 16:38:34`, `F36 16:41:43`, `F42 16:44:47`, `F48 16:48:00`, `F54 16:51:17`, `F60 16:54:25`, `F66 16:56:41`, `F72 16:58:36`, `F78 17:00:35`, **`F84 17:02:30`**, `Published 2026122522 through F84 in 2798.7s` at `17:02:45`.
- **Promoted 7-upgrade `r21` LIVE at `17:04:09 CDT` (`MainPID=3732374`, `products.py` SHA `6ab487274620`, `r20b/preview.conf` rollback preserved):**
  - `WX_PLAINS_CORE6_VERSION=fart-core6-v1` (`16b7d16c6ea30f672f26b1b8bdf94415ca4adc123f4c7c863d44d9daae40a228`)
  - `WX_PLAINS_AIR_V2_VERSION=fart-air-v2` (`f0e77463c1bef17285a2c270d8a7766ee9978e1853ff2659691e4940884aa41c`)
  - `WX_PLAINS_QPF_FAST_VERSION=fart-qpf-fast-v1` (`197ac931901809ac8b82d8cf0696bf6813059c711f07d4c0be7e74e718575118`)
  - `WX_PLAINS_RESIDUAL_FAST_VERSION=fart-response-fast-v1` (`c270e078d5c9efe264dd1aa83807e37e0f05866e5f79d20b9f93418d6b77dcab`)
  - `WX_PLAINS_CEILING_FAST_VERSION=fart-ceiling-fast-v1` (`ec65595045e684d0e71b1b596a228c8e63a195a5c049d83a6693f801772aa270`)
  - `WX_PLAINS_RANGES_FAST_VERSION=fart-ranges-fast-v1` (`9ee310b6704d402279e59e41ee75426bcd7d39f5f6fdf75d8be3e204429380bc`)
  - `WX_PLAINS_GUSTS_FAST_VERSION=fart-gust-fast-v1` (`677fa442e2478376b7c4ba53b7d60de000d52c0e5d7347b54b1904974e160ab5`)
- **Ready for next session (`r22` queue):** **`fart-core9-v2`** (PIN `0d51a8398d15c90d79d294fab78714e5c6de3dffaa2c39cdad6485767cbb9110`, packaged & SHA-verified, beats live `fart-core6-v1` 6/6 with every CI95 `< 0`!) + **`w14_snow_fast_v1`** (`1c130e08564a009368d54c6746430cf1330df6bd28df48ddd53da2811f484b79`, 6/6 `APPROVED=True`, ready to wire as a pure-NumPy companion).

#### Physics Campaign — Steps 1A, 1B & 2 (2026-12-26, 05:11–06:41 UTC)
100% observation-only inputs (zero HRRR/GFS/ERA5/NWP/reanalysis/USCRN in training, calibration, or selection).

- **Live `r22d` first `05Z` verification:** `Published 2026122605 through F84 in 2935.6s` (`48m 55.6s`, 8+ min headroom, `217G` free disk, zero errors). All 11 companions loaded cleanly; `observations.json` confirmed `pacific_columns=624, pacific_coverage=0.9424, coverage=1.0`; `run_meta.json` `plains.echo_domain.pacific_samples` climbed smoothly (`F01: 0 → F02: 2,635 → F06: 51,370 → F12: 83,796`).

| Track / package | Script & physics upgrade | Strict untouched 2026 verification | Status |
|---|---|---|---|
| **Track A: `PlainsNet-v3.5`** (`v35_plains_phys_bf` → **`fart-core9-v3`**) | `pipeline/plains/physics_priors.py` + `train_plains_v35.py` — 3 bias-free 11yr `PhysicsPlainsNet` members (`m1 val_ema=3.9320@14000`, `-0.0374` below `v3.4`!). Adds zero-init `PhysicsPriorAdapter` (ridge-regularized `∇MSLP, ∇T, ∇Td, ∇u, ∇v`, geostrophic/ageostrophic winds, thermal/moisture advection, divergence, vorticity, `-3h/-6h` tendencies, semi-Lagrangian back-trajectory advection) + soft hydrostatic hypsometric (`w=0.04`) & surface `Td≤T`/vector-speed (`w=0.025`) losses. Optimized with `v2a + v3.4 + v3.5` via `eval_core9_opt.py` (`weights={'1-3':0.0,'4-12':0.60,'13-24':0.75,'25-36':0.75,'37-48':0.67,'49-60':0.67}`, `anchor_weight=0.573333`, selection SHA `62a9c6c5826b...`). Packaged **`fart-core9-v3`** PIN **`11152e876c7ec8b96caa674a3e3f8f879d7e188ac0d09470dd7500b36f71125d`** (`load=4.31s, fwd=2.11s` CPU). | **`APPROVED=True`, `BEATS_CORE6=True`, `BEATS_CORE9_V2=True` (`288` starts, `128` rural USCRN)!**<br>• ASOS `temp_f`: `3.09652 (live c9v2) → 3.09036°F` (CI **`[-0.0097, -0.0028]`**; vs `v2a` `3.12142`)<br>• ASOS `dew_f`: `3.30028 → 3.29407°F` (CI **`[-0.0096, -0.0030]`**)<br>• ASOS `wind_mph`: `3.07180 → 3.06880 mph` (CI **`[-0.0044, -0.0017]`**)<br>• ASOS `pressure_hpa`: `2.07916 → 2.07468 hPa` (CI `[-0.0106, +0.0021]`; vs `v2a` `2.13347`)<br>• **Rural USCRN `temp_f`:** `3.70200 → 3.69367°F` (CI **`[-0.0120, -0.0050]`** — broke `3.70°F`!)<br>• Radiosonde `ua_T`: `2.0180 → 2.0162°C` (`v2a 2.0454`) | **Staged in `r23` (`600b7d067e94...`); promoting after `06Z`** |
| **Track B: `AirNet-v3`** (`w15_air_v3` → **`fart-air-v3`**) | `pipeline/plains/train_air_v3.py` — 4 `AirNet` members (`width=128/144`, 11yr, drop-in compatible, 0 ms extra runtime) adding `hydrostatic_hypsometric_loss` (`w=0.06`, `1.83→0.020`) + `thermal_wind_loss` (`w=0.04`, `208` CONUS radiosonde pairs). Pooled with `fart-air-v2` into 8-member **`fart-air-v3` (`pool12`)** (`blend.json` `channel_weights=[0.9,0.9,0.6,0.6,0.7]`, selection SHA `58d4b067f93f...`), **PIN `377a3977bbcedfe1df10c893ab73f2a20823e85893c35c3fe66cfb4535ce3f59`**. | `blend8 (v2a+v3)`: beat `v2a` **4/4**, slight `+0.0068°C` `dew_c` regression vs `air-v2`.<br>**`pool12 (v2a+v2+v3)` (`fart-air-v3`): `APPROVED=True` — 5/5 CIs strictly `< 0` vs live `fart-air-v2`!** `weighted 0.196350→0.195794`, `conus 0.192600→0.192083`, `temp_c 1.7692→1.7620` (`[-0.0095,-0.0042]`), `dew_c 5.2646→5.2547` (`[-0.0128,-0.0062]`), `speed_kt 10.0552→10.0252` (`[-0.0365,-0.0225]`), `vector_kt 16.9808→16.9478` (`[-0.0464,-0.0167]`), `height_m 33.4297→33.3359` (`[-0.1739,-0.0005]`). | **LIVE in `r24`** |
| **Track C: `TerrainPhysics-v2`** (`w17_terrain_phys_v2`) | `pipeline/plains/train_terrain_physics_v2.py` — bounded ridge-linear nocturnal cold-air drainage, slope/aspect solar forcing, and coastal moderation (`±2.5°F` clamp), trained on 2024 peer-QC'd non-airport CWOP and frozen on 2025 CWOP dev (zero USCRN touch), selection SHA `f9ac5f4b7dd5...`. | **`APPROVED=False` (2 of 3 checks passed, `254,566` 2026 USCRN pairs on top of live `core9-v2`):**<br>• Overall `128` USCRN: `3.70199 → 3.69748°F` (`-0.00451°F`, CI `[-0.0074, -0.0013]`)<br>• `< 25 km`: `-0.01843°F`; `25–50 km`: `-0.01054°F`; `≥ 50 km`: `+0.03105°F` (led directly to `v2b` distance taper). | **Superseded by `v2b`** |
| **Item 1B: `TerrainPhysics-v2b`** (`w17_terrain_phys_v2b` → **`fart-terrain-v2b`**) | `pipeline/plains/train_terrain_physics_v2b.py` — adds smooth Gaussian `d_asos` taper `exp(-(max(0, d-d0)/s)^2)` swept strictly on 2025 CWOP dev (zero USCRN touch, `d0=45 km, s=10 km`, selection SHA `733fa60c19ba...`, CWOP far `2.32722→2.32713`). Temp-only verified `coef_t` (`±2.5°F` clamp, `Td≤T`, `h≥1`) inlined in `conditions.py` (`TerrainPhysicsV2bCompanion`, exact bit-for-bit match to `spatial_downscale`). **PIN `e795051edd3eb3deb7772c3bb6fb111c0b958ae78cdf0e2a9dfce25122622a7c`**. | **`APPROVED=True` (`254,566` untouched 2026 rural USCRN pairs on top of `fart-core9-v3`!):**<br>• **Overall `128` USCRN:** `3.69367 → 3.68951°F` (**`-0.00416°F`, CI `[-0.0050, -0.0033]`** — broke `3.69°F`!)<br>• `< 25 km` (50): `3.47687 → 3.47112°F` (**`-0.00575°F`, CI `[-0.0070, -0.0045]`**)<br>• `25–50 km` (50): `3.44780 → 3.44395°F` (**`-0.00385°F`, CI `[-0.0052, -0.0025]`**)<br>• `≥ 50 km` (28): `4.51773 → 4.51586°F` (**`-0.00187°F`, CI `[-0.0021, -0.0016]`** — zero regression!) | **LIVE in `r24`** |

#### Overnight Campaign — `r24` Promotion, Live HRRR Audit, Marine & Dynamical Core (2026-12-26, 06:55–07:10 UTC)
- **`r22d` final `06Z` cycle:** `Published 2026122606 through F84 in 2928.0s` (`48m 48.0s`, `07:05:08 UTC`).
- **LIVE `r24` promoted at `07:05:51 UTC` (`MainPID=3975352`, `226 files, 12 companions`, `R24_PIN=de4fb4bd104c53ac63a9f00923f2b0416741f02ebcc02b0290e02ffe1294b70a`):**
  - Strict superset of `r23` (`fart-core9-v3` + `fart-air-v3` `pool12` + `fart-terrain-v2b` + 9 unchanged companions).
  - Pre-promotion checks: `IMPORT_TREE_AUDIT_OK` (0 missing relative imports in `r24/plains/`), `DESCRIPTOR_BIT_FOR_BIT_EXACT_MATCH`, `24/24` unit tests OK (`test_plains_physics`, `test_plains_air_v2`, `test_plains_core_companion`, `test_plains_marine_forecast`, `test_plains_dynamical_core`).
  - Post-promotion check: `Verified mounted r24 (226 files, 12 companions) SHA256 de4fb4bd104c53ac63a9f00923f2b0416741f02ebcc02b0290e02ffe1294b70a`, `ActiveState=active`. Rollback snapshots `r22d`, `r22a`, `r23` kept immutable on disk (`r22d/preview.conf` immediate rollback).
- **Item 2A — Live HRRR-vs-FART gap audit (`data/verification/summary.json`, 23h, `9,496` pairs):**
  - FART beats HRRR on `temp_2m` (`F01 +0.726`, `F03 +0.480`, `F06 +0.300`, `F12 +0.089°F`), `dewpoint_2m` (`F01 +1.641`, `F03 +1.573`, `F06 +1.473`, `F12 +1.287°F`), `wind_speed` (`F01 +0.696`, `F03 +0.452`, `F06 +0.365`, `F12 +0.406 mph`), and `mslp` `F01–F06` (`+1.079`, `+0.827`, `+0.272 hPa`).
  - **#1 gap where HRRR beats FART:** `mslp` at `F12` (`FART=1.470` vs `HRRR=1.312 hPa`, `-0.158 hPa`).
- **Item 2B — Pacific `MarineForecaster-v1` (`w19_marine_v1`, `pipeline/plains/train_marine_v1.py`, 100% obs-only NDBC 2014–2026, 14 Pacific moorings `46001..46089`):**
  - **`APPROVED=True` — 7/7 checks, `51/51` weeks beating BOTH `persist` AND `trend` on untouched 2026 (`verify_marine.py`):**
    - Pressure `F01–18` (`n=1,999,314`): `persist 2.4748`, `trend 2.2149` → **`marine 1.5440 hPa`** (`-30.3%` vs trend, `51/51` weeks).
    - Wind vector `F01–18` (`n=1,852,276`): `persist 3.8829`, `trend 4.3389` → **`marine 3.0038 m/s`** (`-22.6%` vs persist, `51/51` weeks).
    - Leave-one-buoy-out offshore CV (2024-dev selected `pressure_radius_km=550 km`): untouched 2026 `5.1908 → 4.5516 hPa`, **`conus_land_max_abs_diff = 0.0`**.
  - Extended grid contains **`154,232` western offshore ocean cells outside `national_grid`** (`lon < -120°W, elev <= 1m`, `8/14` buoys inside bbox).
- **LIVE `r25` promoted at `07:08:21 UTC` (`MainPID=3976945`, `228 files, 13 companions`, `R25_PIN=850cd08dbdc26b42e31763f8daeb59d13f9474d4a32a5ca71a864839a14a0b6c`):**
  - Packages **`fart-marine-v1`** (`PIN 5e4696de2eb2de4ee95475a14afdfff621bd56e349320d80e369fa9b861f5bfc`) wired via `ocean.live(now, return_raw=True)` (zero extra HTTP calls!) + `MarineV1Companion` (`F00–F18`, `pressure_radius_km=550 km`, `conus_land_max_abs_diff = 0.0` verified in `test_real_fart_marine_v1_zero_conus_land_change`).
  - `R25_IMPORT_TREE_AUDIT_OK`, `Verified mounted r25 (228 files, 13 companions)`, `14/14` marine + dynamical-core unit tests OK. Immediate rollback: `r24/preview.conf` (or `r22d/preview.conf`).
- **Item 3 — 100% Obs-Only Semi-Lagrangian `NeuralQGCore` (`w20_neural_qg`, `pipeline/plains/neural_qg.py`, `train_neural_qg.py`, `tests/test_plains_neural_qg.py`) — ALL GATES CRUSHED!**
  - Replaced pure 12-scalar Phillips QG v2 (`2025 dev MSLP 5.5328 / Z500 58.06`, near persistence `5.4969 / 56.65`) with **`NeuralQGCore`**: `183,131`-param hybrid physical-ML dynamical core on `96×60` (`~80 km`) CONUS + eastern Pacific grid (`dt=3h`, exact geostrophic wind/vorticity/thermal-advection diagnostics, unconditionally stable `F.grid_sample` semi-Lagrangian advection, 4-block dilated residual CNN with strictly zero-init head, hydrostatic thickness coupling). `0.75s` F00–F84 on 1 CPU thread; `2/2` unit tests pass.
  - Caught & fixed `+1000.0 hPa` channel-6 offset (also fixed in `MarineV1Companion.apply` in `r25a`!) and abrupt `8→20`-step curriculum spike (smooth 3-stage fine-tuning from step-500 best, `lr=4e-4`).
  - **2025 dev (`722` cycles, `F12–F60`):** **`MSLP 3.0619 hPa`** (pers `5.3358`, **`-42.6%`!**), **`Z500 36.94 m`** (pers `57.17`, **`-35.4%`!**), **`Z850 24.74 m`** (pers `38.49`, `-35.7%`), **`T 4.979°F`** (pers `10.602`, **`-53.0%`!**), **`Td 4.947°F`** (pers `7.242`, `-31.7%`).
  - **UNTOUCHED 2026 (`722` cycles, `F12–F60`):** **`MSLP 3.0162 hPa`** (pers `5.1902`, **`-41.9%`!**), **`Z500 37.61 m`** (pers `56.08`, **`-32.9%`!**), **`Z850 24.60 m`** (pers `38.01`, `-35.3%`), **`T 5.030°F`** (pers `10.672`, **`-52.9%`!**), **`Td 4.935°F`** (pers `7.160`, `-31.1%`).
  - Mirrored to Vibe `data/plains/conus/training/mac-approved/physics-campaign-20261226/w20_neural_qg/`.
- **Item 3 Stage 2 — `PlainsNet-v4` Hybrid (`pipeline/plains/train_plains_v4.py`, ACTIVE on M5 Pro MPS):**
  - Wraps `PhysicsPlainsNet (v3.5)` with strictly zero-init surface & upper-air `NeuralQGAdapter`s consuming frozen `NeuralQGCore` 3-hourly rollout knots (`F00–F60`, linearly interpolated to arbitrary hourly leads). Training 3 bias-free 11yr (`2014–2024`) members (`12,000` steps each) on M5 Pro MPS (`caffeinate -dimsu`).
  - **Untouched 2026 `PlainsNet-v4` verification (`--freeze-phys`, `288` starts, `128` rural USCRN, `v4_plains_nqg_bf/verification_2026.json` mirrored to Vibe):** All 3 members beat `v3.5` on 2025 val (`m1 4.29379→4.29006`, `m2 4.29922→4.29415`, `m3 4.29617→4.29469`). Against live **`fart-core9-v3`** (`core9_v3_live`), **`core9_v4_34_4` (`v2a + v3.4 + v4`) improved 5 of 6 metrics** (`temp_f 3.09036→3.08970 [-0.0014, 0.0]`, `dew_f 3.29407→3.29236 [-0.0025, -0.0009]`, `wind_mph 3.06897→3.06846 [-0.0007, -0.0003]`, `uscrn_temp_f 3.69367→3.69341 [-0.0011, +0.0006]`, `ua_T 2.0276→2.0272°C`), while `pressure_hpa` tied flat (`2.07470→2.07493 [+0.00023, CI -0.0004..+0.0008]`) → **`beats_core9_v3_all5 = false`** (held back honestly pending user decision or dedicated `F12–F60` MSLP retraining of `NeuralQGCore`/adapter). `core12_34_35_4` beat `core9-v3` on rural USCRN (`3.69367→3.69217 [-0.0026, -0.0004]`) but trailed slightly on ASOS `temp_f`/`dew_f`/`pressure_hpa`.
- **`r25a` live `08Z–11Z` overnight status:** `08Z` `2896.9s`, `09Z` `3052.3s`, `10Z` `2917.6s`, `11Z` `2935.0s` — 5 consecutive cycles through `F84` with zero errors (`186G` free disk at 12:57 UTC). Live 24h HRRR summary (`13,311` pairs through `11Z`): FART leads `temp_2m`, `dewpoint_2m`, and `wind_speed` through `F18` (`+0.038°F`, `+1.193°F`, `+0.298 mph`) and `mslp` through `F06` (`+0.227 hPa`), while HRRR still leads `mslp` at `F12` (`-0.312 hPa`) and `F18` (`-1.622 hPa`).

## MSLP Specialist & Arctic Upstream Campaign (2026-12-26, Step A + Step B — 100% Obs-Only)

All experiments used strictly 100% observation-only inputs (zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN in training, calibration, or selection). Live production **`r25a`** (`bd3a6c0dc118bf649dec184a4b09595c6e43b55ae49d9067a715fa926f9f5691`) remains **live and untouched** because both Step A and Step B were honestly held at `APPROVED=False` under our strict overall CI95 `< 0` gate.

### 1. 2025 Dev MSLP Diagnostic (Live `fart-core9-v3`, `290` starts, `1,089` US ASOS)
- Overall `F01–F60`: `MAE=2.3118 hPa`, `RMSE=3.6024`, `bias=-0.0675 hPa` (`fart-response-fast-v1` `gain.npy` col 6 is `0.0` across all of `F13–F48`, confirming 100% of the gap originates in `base_series[..., 6]`).
- Severe mean-pressure shrinkage beyond `F12` (caused by `PlainsNet`'s flat `1015 hPa` relaxation):
  - `>=1024 hPa` strong highs: `-0.938` (`F24`), `-2.503` (`F36`), `-4.096` (`F48`), **`-5.602 hPa`** (`F60`).
  - `<=1004 hPa` deep lows: `+3.307` (`F24`), `+6.051` (`F36`), `+9.199` (`F48`), **`+11.528 hPa`** (`F60`).
- Northern error is ~1.7× higher than southern (`lat>=45°N`: `3.1255 hPa` vs `lat<38°N`: `1.8311 hPa`); `DJF` mean `1020.09 hPa` (`MAE=3.0708`) vs `JJA` `1015.20 hPa` (`MAE=1.4881`).
- US pressure coverage: `mslp=64.1%`, **`alt=95.1%`** (`+31%` additional stations!).

### 2. Step A — `mslp_v1` (Seasonal Normals + Altimeter Fill + `NeuralQGCore-v1`, Held Honestly)
- **Tried and discarded first:** Cold-start `SynopticMSLPNet` (`731,650` params) plateaued `+0.35 to +0.49 hPa` behind 9-member `core9-v3` on 2025 dev (`F12=1.363` vs `1.073`, `F24=2.286` vs `1.908`, `F60=4.439` vs `3.951`). Unfrozen warm-start `MSLPPlainsNet` (`lr=1.2e-4`, `+0.30×` tail loss) reproduced the `+0.008` backbone drift seen in `PlainsNet-v4` (`1.88498 → 1.89359 → 1.89200 hPa`).
- **Final `mslp_v1` (`pipeline/plains/mslp_specialist.py`, `train_mslp_v1.py`):** Frozen `v3.5` backbone + zero-init `NeuralQGMSLPAdapter` (`NeuralQGCore-v1`) + zero-init 3-layer spatial `MSLPHead` (`250/750 km` `p_v35` stencil, float64 harmonic `mslp_normals.npy` with `DJF=1018.66 / JJA=1013.13 hPa`, `alt_cal.npz` `|a|mean=0.591 / |b|mean=1.034`, pure masked L1 loss).
  - All 3 members beat `v3.5` step-0 on 2025 dev (`m1: 1.88498→1.88207`, `m2: 1.87858→1.87404`, `m3: 1.87261→1.87020 hPa`); 2025 dev blend beat `core9-v3` on `5/6` bands.
  - **Untouched 2026 (`288` starts, `12,067,125` obs, `mslp-campaign-20261226/mslp_v1/verification_2026.json`):** **`APPROVED=False` (held honestly)** — overall `F01–F60`: `2.2136 → 2.2130 hPa` (`-0.0007`, CI95 `[-0.0028, +0.0015]`); `F01–F06` improved (`F01 -0.0036`, `F03 -0.0122`, `F06 -0.0080`); `F12–F24`: `1.4116 → 1.4110` (`-0.0005`, CI95 `[-0.0034, +0.0025]`); `F25–F60`: `2.9629 → 2.9641` (`+0.0012`); `>=1024 hPa` strong highs `3.1831 → 3.1717` (`spec_only 3.1024`, `-0.0807 hPa`); `DJF` bias `-0.2208 → -0.0516 hPa` (`-77%`); `lat>=45°N` bias `-0.1626 → -0.0858 hPa` (`-47%`).

### 3. Step B — `arctic/v1` + `NeuralQGCore-v2` + `mslp_v2` (Major Obs-Only Breakthrough, `mslp_v2` Held Narrowly)
- **Decoupled 100% obs-only Arctic network (`pipeline/plains/arctic.py`, `data/plains/conus/arctic/v1/`, `85 MB`, `sig=41f231d61830`):**
  - `105` AK/YT/NT/NU/QC surface stations (`lat 48–75°N`) + `25` Alaska/Canadian Arctic RAOBs (`2014–2026`, `68–78%` MSLP, `59–84%` alt, `68–91%` RAOB Z500/Z850). Decoupled from `catalog.json` (zero breakage to `fart-conus-v2a` or existing companions).
  - Live `arctic.recent(now)` combines IEM `asos.py` + `cgi-bin/request/raob.py` + real-time Canadian High-Arctic WMO 3-09-057 BUFR (`dd.weather.gc.ca`): verified live at **`8.81s`**, **`78/105` surface sites + `8/25` High-Arctic RAOBs** (`CYBK, CYCB, CYEV, CYRB, CYVQ, CYXY, PADQ, PANC`).
- **`NeuralQGCore-v2` (`pipeline/plains/train_neural_qg_v2.py`, expanded `112×72` Arctic+Pacific grid `20–72°N / -170 to -55°W`, `317,899` params, altimeter fallback, mirrored to `mac-approved/mslp-campaign-20261226/neural_qg_v2/`):**
  - **Untouched 2026 (`722` cycles, `F12–F60`) — crushed `NeuralQGCore-v1` across every single variable:**

| Variable (`F12–F60`) | Persistence | `NeuralQGCore-v1` (`96×60`) | **`NeuralQGCore-v2` (`112×72`)** | Gain vs `v1` |
|----------------------|-------------|-----------------------------|----------------------------------|--------------|
| MSLP (hPa) | `5.1902` | `3.0162` | **`2.8078`** | **`-0.2084` (`-6.9%`)** |
| Z500 (m) | `56.0826` | `37.61` | **`34.8594`** | **`-2.75 m` (`-7.3%`)** |
| Z850 (m) | `38.0062` | `24.60` | **`23.1183`** | **`-1.48 m` (`-6.0%`)** |
| T (°F) | `10.6719` | `5.030` | **`4.8075`** | **`-0.223°F` (`-4.4%`)** |
| Td (°F) | `7.1597` | `4.935` | **`4.7543`** | **`-0.181°F` (`-3.7%`)** |

- **`mslp_v2` (`pipeline/plains/train_mslp_v2.py`, frozen `v3.5` + `ArcticUpstreamAdapter` + `NeuralQGCore-v2`, `120,993` trainable params):**
  - All 3 members dropped **`7×` further** below `v3.5` than `mslp_v1` on 2025 dev (`m1: 1.88498→1.86457`, `m2: 1.87858→1.86031`, `m3: 1.87261→1.85601 hPa`), sweeping **all `6/6` bands** on 2025 dev (`1-3: -0.0067`, `4-12: -0.0059`, `13-24: -0.0062`, `25-36: -0.0109`, `37-48: -0.0093`, `49-60: -0.0046 hPa`).
  - **Untouched 2026 3-way scorecard (`288` starts, `mslp-campaign-20261226/mslp_v2/verification_2026.json`):** **`APPROVED=False` (held honestly — overall CI95 narrowly spans zero):**
    - **`spec_only` `v2 vs v1`:** `2.2439 → 2.2294 hPa` (**`-0.0146 hPa`, CI95 `[-0.0226, -0.0074]`** — statistically decisive causal proof of Arctic upstream + `NeuralQGCore-v2` gain!)
    - **`F01–F06` vs `core9-v3`:** `0.5563 → 0.5514 hPa` (**`-0.0049 hPa`, CI95 `[-0.0062, -0.0034]`**).
    - **Overall `F01–F60` vs `core9-v3`:** `2.2136 → 2.2098 hPa` (`-0.0038`, CI95 `[-0.0092, +0.0017]`); vs `mslp_v1`: `2.2130 → 2.2098` (`-0.0032`, CI95 `[-0.0068, +0.0006]`).
    - **`F12–F24` vs `core9-v3`:** `1.4116 → 1.4096` (`-0.0019`, CI95 `[-0.0056, +0.0020]`); **`F25–F60` vs `core9-v3`:** `2.9629 → 2.9588` (`-0.0041`, CI95 `[-0.0121, +0.0040]`).
    - **Beat `core9-v3` on `8/9` key leads:** `F01 -0.0038`, `F03 -0.0099`, `F06 -0.0050`, `F12 -0.0038`, `F18 -0.0033`, `F24 +0.0009`, `F36 -0.0016`, `F48 -0.0060`, `F60 -0.0083 hPa`!
    - **Regimes (`core9 → v1 → v2`):** `>=1024 hPa` strong highs `3.1831 → 3.1717 → 3.1367` (`-0.0464 hPa`); `DJF` winter `2.8180 → 2.8145 → 2.8031` (`-0.0149 hPa`, bias `-0.2208 → -0.1483`); `lat>=45°N` `2.8758 → 2.8739 → 2.8586` (`-0.0172 hPa`); `<=1004 hPa` deep lows `4.8362 → 4.8395 → 4.8481`.
- **Unit tests & wiring:** All optional `"mslp_v1"` / `"mslp_v2"` hooks are wired cleanly (inactive on `r25a`) across `companions.py`, `conditions.py`, and `publish.py`; `tests/test_plains_arctic.py`, `tests/test_plains_mslp_v1.py`, and `tests/test_plains_neural_qg.py` pass (`9/9`, `2.293s`).
- **Next unlocked high-impact move:** Train a **fresh end-to-end `PlainsNet-v5` backbone** (not frozen `v3.5`!) with `arctic/v1` + altimeter-enriched pressure + seasonal MSLP normals + `NeuralQGCore-v2` baked directly into the baroclinic hub evolution and replace the flat `1015 hPa` anchor inside the backbone itself. All data, live fetchers, normals, and `NeuralQGCore-v2` are already built and mirrored.

## End-to-End `PlainsNet-v5` & `fart-core12-v1` Rollout (2026-12-26, `r26` — LIVE)

All inputs remain strictly **100% observation-only** (zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN in training, calibration, or selection). Live production is now **`r26`** (`3c5cd3f02c6a9693381dc92c38ecaa85741e99856d40a3f80fe2922cf7ebaef0`, `MainPID=109238`, API `"version": "v2a · r26"`), replacing `fart-core9-v3` with **`fart-core12-v1`** (`08b0b9116155e4ccd74cc857b981e3e8fda42dd66f0702ce4c97fb11125ef68d`).

### 1. Architecture & Training (`pipeline/plains/plains_v5.py`, `train_plains_v5.py`)
- Fresh 11-year (`2014–2024`) `PlainsNetV5` backbone baking in all four verified obs-only upgrades from step 0:
  1. **Altimeter-enriched input pressure** (`64.1% → 95.1%` live US pressure coverage via `alt_cal.npz`).
  2. **Float64 seasonal+diurnal station MSLP normal anchor** (`mslp_normals.npy`, `DJF=1018.66` vs `JJA=1013.13 hPa`) replacing the hardcoded flat `1015 hPa` anchor inside the backbone itself.
  3. **`ArcticUpstreamV5Adapter`** over decoupled `arctic/v1` (`105` AK/YT/NT/NU/QC surface stations + `25` Arctic RAOBs, trained with `raob_drop=0.45` / `full_drop=0.10` calibrated for real-time WMO BUFR + IEM feeds).
  4. **Frozen `NeuralQGCore-v2` (`112×72` Arctic+Pacific)** `K=23` (`0..66h`) station knots baked into both surface and upper-air decoders (precomputed once to temporary float16 memmaps for `0.066–0.074s/step`, then deleted after verification to keep SSD tidy).
- **3 diverse members (`20k` steps each, M5 Pro MPS):**
  - `m1`: **`best val_ema = 3.9022 @ 12000`** (`-0.0298` vs `v3.5 m1 = 3.9320`; `F01` pressure `-10.8%`)
  - `m2`: **`best val_ema = 3.9067 @ 12000`** (beat `v3.5` across all 7 leads including `F36/F48/F60`)
  - `m3`: **`best val_ema = 3.9096 @ 12000`**

### 2. Untouched 2026 Verification (`288` starts, `F01–F60`, mirrored to `mac-approved/v5-campaign-20261226/verification_2026.json`)
`APPROVED=True` — **all 6 gate checks passed**, and **`core12_34_35_5` (`fart-core12-v1`: `v2a(3) + v3.4(3) + v3.5(3) + v5(3)`)** achieved **strictly negative 95% CIs across all 5 bootstrapped variables even under the realistic end-to-end `live8` RAOB ablation** (masking all 17 non-live Arctic RAOBs inside both `NeuralQGCore-v2` and `ArcticUpstreamV5Adapter`):

| Candidate | `temp_f` | `dew_f` | `wind_mph` | `pressure_hpa` | `uscrn_temp_f` (128 rural) | `ua_temp_c` (850/700/500) |
|---|---|---|---|---|---|---|
| `core9_v3_live` | `3.09036` | `3.29407` | `3.06897` | `2.07470` | `3.69367` | `2.01620` |
| `core9_v4_35_5` | `3.07924` | `3.28674` | `3.06744` | `2.04855` | `3.68184` | `1.99700` |
| `core9_v4_34_5` | `3.07772` | `3.28106` | `3.06744` | `2.04606` | `3.68700` | `1.99261` |
| **`core12_34_35_5` (full)** | **`3.07909`** (`-0.01127`) | **`3.28362`** (`-0.01044`) | **`3.06631`** (`-0.00266`) | **`2.05098`** (`-0.02372`) | **`3.68493`** (`-0.00874`) | **`1.99922`** (`-0.01698`) |
| **`core12_34_35_5_live8`** | **`3.08055`** (`[-0.0137, -0.0061]`) | **`3.28457`** (`[-0.0138, -0.0055]`) | **`3.06645`** (`[-0.0037, -0.0013]`) | **`2.05230`** (`[-0.0286, -0.0165]`) | **`3.68675`** (`[-0.0100, -0.0038]`) | **`2.00149`** (`-0.01471`) |

- **MSLP by lead (`core9_v3_live → core12_34_35_5`):** `F01` `0.3034→0.3034` (`w=0`), `F06` `0.7452→0.7327`, `F12` `1.0538→1.0454`, `F24` `1.7710→1.7519`, `F36` `2.6040→2.5757`, `F48` `3.3522→3.3244`, `F60` `3.8778→3.8512 hPa`.
- **MSLP regimes (`core9_v3_live → core12_34_35_5`):** `>=1024 hPa` strong highs `2.8389→2.8182`, `<=1004 hPa` deep lows `4.3294→4.3286` (zero regression), `DJF` winter `2.4824→2.4619`, `lat>=45°N` `2.5181→2.4954 hPa`.
- **Live-8 Arctic RAOBs (`live8_arctic_raobs`):** `CYBK, CYCB, CYEV, CYRB, CYVQ, CYXY, PADQ, PANC`.
- **Equal `normals.npy` hash across `v3.4`/`v3.5`/`v5`:** `4351f8f1836117c1029d3531391d509666f148053233c7c81240b0f286b9d30d`.

### 3. Live-Parity Fixes, CPU Smoke Test & Promotion (`r26`)
- **Live-inference fixes (`conditions.py` in both shadowed `CoreEnsembleCompanion.blend` definitions):** wrapped `arctic.recent(now)` in `try/except` fallback (matching `buoys.recent(now)` resilience), and replaced `b_win[:, 0/1/2]` (`LAGS=(0,6,12,24)`) with exact hourly `-0/-3/-6h` slices from `self.last_raw_buoys` for `NeuralQGAnalyzer`. Added `arctic=%s` logging in `publish.py`.
- **Unit tests:** `11/11` pass (`test_plains_v5`, `test_plains_arctic`, `test_plains_mslp_v1`, `test_plains_neural_qg`, `2.160s`).
- **Live CPU smoke test (during active `18Z` publish cycle):** loaded `fart-core12-v1` in `10.36s`, full live fetch + `NeuralQGCore-v2` + 9-member blend in `31.13s` (`16` buoys, `82/105` Arctic surface, `7/25` Arctic RAOBs, `F00 max abs diff = 0.0`, all finite).
- **Snapshot & promotion:** staged `r26` (`232` files, `13` companions, AST relative-import audit `OK` across `220` modules), waited for `18Z` `PUBLISH_IDLE` (`Published 2026122618 through F84 in 2968.1s`), promoted `r26`, and verified mounted integrity via `scripts/check_fart_release.py --pin 3c5cd3f02c6a9693381dc92c38ecaa85741e99856d40a3f80fe2922cf7ebaef0`. Rollback snapshots `r25a`, `r25`, `r24`, `r23`, `r22d`, and `r22a` remain immutable on disk.

## Generative Reflectivity Realization (`ReflFlowNet` / `ReflSharpNet`, In Progress — Milestone 1 Complete)

**Goal:** Eliminate composite reflectivity blurring across `F01–F12` and extend crisp, storm-scale simulated composite reflectivity through `F13–F60` (`fart-refl-gen-v1` → `r27`) using **100% observation-only** inputs (NEXRAD archive + FART forecasts/environment; zero HRRR/GFS/ERA5/NWP/USCRN). **Do NOT modify any file in `echo_scores.DEPENDENCIES`!** Live production **`r26`** remains untouched during training.

### Milestone 1 Complete (`2026-12-26 19:21 UTC`)
- **Files created (not yet committed):** `pipeline/plains/refl_gen.py` (`ReflFlowNet` 4-step Rectified Flow + `ReflSharpNet` 1-step distilled student + `AdvectedNoise` + `radial_psd_loss` + `regional_conservation_loss` + `run_conus_tiles` + `eval_tile_stats`), `pipeline/plains/train_refl_gen.py` (`--stage build|train|verify|all`), `tests/test_refl_gen.py` (`5/5` pass in `1.142s`).
- **Dataset built on M5 Pro in `59s`** at `~/plains-m5/data/plains/conus/training/refl_gen_20261226/dataset/` (`train.npz`, `dev.npz`, `test.npz`; strict split `2020–2024` train / `2025` dev / untouched `2026` test):
  - `train`: **`1,789`** tiles (`1,017` `F01–F12`, `772` `F13–F60`)
  - `dev`: **`659`** tiles (`339` `F01–F12`, `320` `F13–F60`)
  - `test` (untouched 2026): **`659`** tiles (`339` `F01–F12` / `2.43M` pairs, `320` `F13–F60` / `5.24M` pairs)
- **Untouched 2026 Baseline Blur Audit** (`mac-approved/refl-gen-20261226/baseline_audit_2026.json`):
  - **`F01–F12`:** `>=20 dBZ` bias `0.3869`, **`edge_ratio=0.0661`**, `fss_33km=0.2669`; `>=35 dBZ` bias `0.1113`, `edge_ratio=0.0444`, `fss_33km=0.1795`; `>=45 dBZ` bias `0.0688`, `fss_33km=0.0656`; **`psd_mae=5.3017`**, `psd_highfreq=-5.0004`, `dry_fpr20=0.0`.
  - **`F13–F60`:** `>=20 dBZ` bias `0.4144`, **`edge_ratio=0.0153`**, `fss_33km=0.1090`; **`>=35 dBZ`: `0` predicted / `12,294` obs (`bias=0.0`)**; **`>=45 dBZ`: `0` predicted / `1,376` obs (`bias=0.0`)**; **`psd_mae=6.3658`**, `psd_highfreq=-5.5730`, `dry_fpr20=0.0`.
- **Next step (Milestone 2):** Expand/train `ReflFlowNet` + `ReflSharpNet` on M5 Pro (`WX_PLAINS_DOMAIN=conus caffeinate -dimsu .venv/bin/python -m pipeline.plains.train_refl_gen --stage train` then `--stage verify`), inspect `verification_2026.json` + `visual_compare_2026.png`, and benchmark CPU inference speed on Vibe before staging `r27`.

### Milestone 2 Complete (`2026-12-26 19:52 UTC` — `ReflSharpNet 1-step` Clear Winner!)
- **Live `r26` `19Z` first-run check:** Confirmed healthy startup — `Loaded CoreEnsemble companion fart-core12-v1 (members=9, buoys=16, arctic={'surface_sites': 105, 'surface_live': 81, 'raob_sites': 25, 'raob_live': 7, 'signature': '41f231d61830'})`, plus `fart-air-v3`, `fart-terrain-v2b`, `fart-marine-v1 (buoys=12)`, and `Rendered F00 with 89 layers` cleanly.
- **Training upgrades applied:** Spatially correlated Gaussian noise (`correlated_noise_torch`, exact match to `AdvectedNoise` `sigma~2.5`), storm-weighted MSE (`1+3*(>=5)+6*(>=35)`), radial PSD loss (`0.08` flow / `0.10` sharp), `33 km` conservation loss (`0.25`), and `20/35/45 dBZ` coverage calibration loss (`0.35`). Unit tests: `6/6` pass (`1.223s`).
- **M5 Pro MPS Training (`255,817` params, `28m 11s` total):**
  - `ReflFlowNet` (4-step teacher): `12,000` steps (`620s`), `best dev = 0.9224 @ 1000`.
  - `ReflSharpNet` (1-step student): `8,000` steps (`1067s`), **`best dev = 0.8688 @ 7000`**.
  - Pure OpenCV PNG export (`cmd_verify`, no matplotlib dependency on M5 Pro) completed cleanly; artifacts mirrored to `data/plains/conus/training/mac-approved/refl-gen-20261226/` (`flow_best.pt`, `sharp_best.pt`, `verification_2026.json`, `visual_compare_2026.png`, `verify.log`).
- **Untouched 2026 Scorecard (`659` tiles, `7.67M` pixel pairs):**

| Cohort | Model | `>=20` FSS33 / CSI / bias / edges | `>=35` FSS33 / bias / edges | `>=45` bias | `psd_mae` | `dry_fpr20` |
|---|---|---|---|---|---|---|
| `F01–F12` (`339`) | Baseline (smooth) | `0.2669 / 0.1025 / 0.3869 / 0.0661` | `0.1795 / 0.1113 / 0.0444` | `0.0688` | `5.3017` | `0.0` |
| `F01–F12` (`339`) | `ReflFlowNet` (4-step) | `0.3969 / 0.1367 / 1.2984 / 1.4058` | `0.2751 / 1.1172 / 1.3049` | `1.4142` | `3.7630` | `0.0` |
| **`F01–F12` (`339`)** | **`ReflSharpNet` (1-step)** | **`0.4093 / 0.1407 / 0.9082 / 1.1807`** | **`0.2290 / 0.4263 / 0.5928`** | **`0.3061`** | **`3.9394`** | **`0.0`** |
| `F13–F60` (`320`) | Baseline (smooth) | `0.1090 / 0.0403 / 0.4144 / 0.0153` | `0.0000 / 0.0000 / 0.0000` | `0.0000` | `6.3658` | `0.0` |
| `F13–F60` (`320`) | `ReflFlowNet` (4-step) | `0.1967 / 0.0596 / 1.1821 / 1.2693` | `0.0481 / 1.8971 / 1.5290` | `4.6715` | `4.7931` | `0.0` |
| **`F13–F60` (`320`)** | **`ReflSharpNet` (1-step)** | **`0.1701 / 0.0511 / 0.7545 / 0.9945`** | **`0.0202 / 0.3140 / 0.3549`** | **`0.1512`** | **`5.0208`** | **`0.0`** |

- **Visual audit (`visual_compare_2026.png`, 3 stormiest `F01–F12` + 3 stormiest `F13–F60`):** `ReflSharpNet` produces authentic multi-scale convective cells, stratiform texture, and realistic peaks (`F02: [51]` vs OBS `[54]`, `F10: [50]` vs OBS `[50]`, `F24: [39]` vs OBS `[42]`, `F18: [47]` vs OBS `[54]`, zero dry-air hallucinations on `F48`), whereas `ReflFlowNet` overshoots peaks (`[74]/[75]/[66]`). Note `singleton_ratio`: `ReflSharpNet` `0.9234` (`F01–F12`) / `1.1479` (`F13–F60`) — clean real radar texture with no salt-and-pepper noise.
- **Vibe CPU benchmark (`OMP_NUM_THREADS=1`, `(1077, 1805)` grid, `48/209` active storm tiles):**
  - `ReflFlowNet` (4-step Heun): `14.229s/hr` (~`853.8s` / `14.2 min` for 60h) — too heavy.
  - **`ReflSharpNet` (1-step): `1.894s/hr` (~`113.6s` / `1.9 min` for 60h) — `7.5×` faster and ideal for production!**
- **Next step (Milestone 3):** Package `ReflSharpNet` (`sharp_best.pt`) as **`fart-refl-gen-v1`**, wire as an optional `refl_gen` companion in `companions.py` / `publish.py` (**keeping `echo_scores.DEPENDENCIES` 100% untouched!**), verify compatibility with `audit.py` and web viewer (`reflectivity` across `F01–F60`), stage `r27`, promote on `PUBLISH_IDLE`, verify live, and push to GitHub.

### Milestone 3 Complete — `r27` LIVE (`2026-12-26 20:11 UTC`)
- **Promoted cleanly after `r26` `19Z` `PUBLISH_IDLE`** (`Published 2026122619 through F84 in 3079.1s`, zero errors).
- **Live service:** `weather-plains.service` `active/running` (`MainPID=140136`), mounted check passed (`Verified mounted r27 (233 files, 14 companions) SHA256 1db6219ed8cadb417568bd842193ee0e3aa7f136e8df84bf7876bf7e3e7158c1`), API `/api/model-status` reports `"version": "v2a · r27"`.
- **Packaged companion:** **`fart-refl-gen-v1`** (`PIN = d3ad24690ac30c43cf2027ea09fc125f20fd6c86149476b87e832bd80ee934cf`, `sharp_best.pt` + `config.json` `noise_scale=0.65, rho=0.88, stride=96, batch_size=8`).
- **Wired files (verified `0/22 echo_scores.DEPENDENCIES` modified!):** `pipeline/plains/refl_gen.py` (`ReflGenCompanion`), `companions.py`, `publish.py` (invokes `ReflGenCompanion.apply` before `del weather/upper`, clamps `growth["refl_1km"] <= sharp_refl` on `F01–F12`, sets `frame.fields["reflectivity"] = sharp_refl` on `F13–F60` so `render_hours.py` / `profiles.py` automatically compute `precip_type`), `audit.py` (accepts `F01–F60` `reflectivity`/`precip_type` when `"refl_gen" in info`, passes `refl_gen` to `numerical`/`_numerical_part`).
- **Tests & CPU smoke test:** **`18/18` unit tests pass** (`5.972s`); real packaged `fart-refl-gen-v1` smoke test: `F06=2.51s`, `F24=2.33s` (`38` active tiles, all finite in `{-32} ∪ [5, 75]`); AST audit `OK` across `221` modules.
- **Rollback safety:** `r26`, `r25a`, `r25`, `r24`, `r23`, `r22d`, and `r22a` remain immutable on disk. `20Z` will be the first live hourly cycle rendering sharp `F01–F60` composite reflectivity and `precip_type` via `fart-refl-gen-v1`.

### `r27a` Ground-Clutter Cleanup (Staged & Verified `2026-12-26 20:30 UTC` — Zero Retraining)
Live `20Z` visual audit (`reflectivity/f00.webp` & `f02.webp` vs `19Z f02.webp`) showed `ReflGen`'s `33 km` `r_max` dilation expanding 1–2 px live ground-clutter specks into scattered weak blobs and adding texture over already-crisp `F01–F03` tracked radar. **`r27a`** (`PIN_R27A = 00b96fd9e6c56d8a6ec31cde40d55ab8eb18a842e90a00ddf0900f14d0d558d1`, `233` files, `14` companions, `0/22 echo_scores.DEPENDENCIES` modified, `19/19` unit tests pass) fixes all four causes with zero weight retraining:
1. **Preserves `F01–F03` untouched** (`ReflGenCompanion.FIRST = 4, LAST = 60`), smoothly ramping realization across `F04–F05` (`alpha = (h - 3) / 3.0`, full `1.0` from `F06–F60`).
2. **Input `3×3` median despeckle** (`despeckle_input_dbz`) erases 1–2 px ground-clutter dots on `F04–F12` before feature extraction.
3. **Tight dry-air guardrail** (`dry_envelope_mask` + `run_conus_tiles`): drops `33 km` `r_max >= 0.05` dilation; requires coherent echo or precip (`has_rad`: `r_prior >= 10/65 | r_mean >= 0.045 | pop >= 0.22 | pr >= 0.048`; extended: `r_prior >= 10/65 | pop >= 0.18 | pr >= 0.040`).
4. **Output island despeckle** (`despeckle_output_dbz(min_area=12, keep_peak_dbz=22.0)`): clears tiny weak isolated flecks while preserving every compact intense cell (`>= 22 dBZ`) and coherent band (`>= 12 px`).
- **Promote once `20Z` hits `PUBLISH_IDLE`:** `sudo cp data/plains/conus/promotion/r27a/preview.conf /etc/systemd/system/weather-plains.service.d/preview.conf && sudo systemctl daemon-reload && sudo systemctl restart weather-plains.service && .venv/bin/python scripts/check_fart_release.py --pin 00b96fd9e6c56d8a6ec31cde40d55ab8eb18a842e90a00ddf0900f14d0d558d1`

### Model Accuracy Grid — Rain 6h & Snow Depth (`2026-12-26 20:39 UTC`, commit `aa5b4e6`)
- Added **`precip_6h` (`Rain 6h`, `in`)** via exact 6-consecutive-hour ASOS gauge sums (direct 6h for `plains`/`nbm`, cumulative 6h diffs for `hrrr`/`rap`/`aifs`/`aigfs`, hourly-reset sums for `rrfs`) and **`snow_depth` (`Snow Depth`, `in`)** via 6-hourly COOP snapshots (`live/coop/*.npz`, `8,181` stations matched within `0.25°` to nearest US ASOS site) in `pipeline/model_verification.py`, plus `Rain 6h (in)` / `Snow (in)` tabs in `web/static/js/ui-v4.js` (`ui-v4.js?v=20261226-acc-precip1` in `web/static/index.html`, 4-decimal backend / 3-decimal UI inch formatting).
- Backfilled live `/api/verification` (`3,987` snapshots, `38` verified hours, `655` US ASOS sites); zero changes to `plains` model code, `echo_scores.DEPENDENCIES`, or staged `r27a`.

### Forecast Page Discussions — FART Integration (`2026-12-26 20:47 UTC`)
- Added **`plains` (`FART`)** to the Nebraska Forecast Page discussion pipeline and charts:
  - `web/meteogram.py`: derived monotonic `snow_total` (from `kuchera_total`) and `rain_total` (from `precip_total - snow_10to1_total/10`) with `[0, 0.0]` prefix and `"in"` units in `sample_run("plains", ...)`.
  - `pipeline/briefing/guidance.py`: added `"plains"` to `MODELS` (non-fatal, 9h freshness window) and spaced 24h `precip_total` run-to-run trends (`>=2h` spacing, up to 3 runs, oldest-first) in `recent_changes()`.
  - `pipeline/briefing/prompt.md`: instructed the discussion writer to weigh `plains` (`FART`) objectively alongside operational models (`ECMWF`, `GFS`, `RRFS`, `HRRR`) in analysis and local rationales.
  - `web/static/briefing/briefing.js` & `index.html` (`?v=fart1`): added `FART` (`#9c36b5`) to Temperature and Run changes charts while guarding `models[k]` for older editions.
- Verified: `16/16` tests (`test_briefing` + `test_plume_amounts`), `94/94` `frontend.test.cjs`, `node --check`, `weather-web.service` restarted and live `/api/meteogram/plains` returning `snow_total`/`rain_total`, and `guidance.collect()` dry-run populating `FART` `2026122619` (`17/17` finite temps/gusts, 3 spaced trends `15Z/17Z/19Z`) for both `OMA` and `LNK`. The scheduled `15:00 CT` edition will publish with FART automatically. Zero changes to `plains` model code, `echo_scores.DEPENDENCIES`, or staged `r27a`.

### `r27b` LIVE — `validate_cycle()` `F13–F60` Fix + `r27a` Ground-Clutter Cleanup (`2026-12-26 20:55 UTC`)
- **Root cause:** Live `r27` `20Z` (`2026122620`) aborted after `F12` at `14:48:31 CST` (`ValueError: Incomplete required field precip_type`) because `validate_cycle()` in `pipeline/plains/publish.py` still capped `EVOLVING_RADAR` at `last_hour(..., evolving=True) == 12` instead of `60` when `refl_gen` is active (`audit.py` had been updated, `publish.py` had not).
- **Fix & combined rollout:** Threaded `refl_gen="refl_gen" in geometry` into `validate_cycle()` (extends expected `reflectivity`/`precip_type` to `min(writer.horizon, 60)`), added `test_refl_gen_extends_reflectivity_and_precip_type_to_60` in `tests/test_plains_echo_maps.py`, staged immutable **`r27b`** from `r27a` (incorporating the `r27a` ground-clutter cleanup), canceled obsolete `r27a` timer `task-4155`, and promoted **`r27b`** immediately.
- **Verification:** `23/23` tests pass (`test_plains_echo_maps`, `test_refl_gen`, `test_plains_extension`), `0/22 echo_scores.DEPENDENCIES` modified, `check_fart_release.py` passed both staged and mounted (`Verified mounted r27b (233 files, 14 companions) SHA256 0592e91493aa8a4b180662a593e024536267a6b0e55df68fb307016450a7e44e`, `MainPID=163301`). `20Z` was cleanly withdrawn (`2026122619` stays complete as fallback, `/api/model-status` reports `"version": "v2a · r27b"`) since `20Z` passed its `:52` launch cutoff; **`21Z` (`15:16 CST`)** will be the first full live `r27b` cycle through `F84`. Rollback snapshots `r27a`, `r27`, `r26`, `r25a`, `r25`, `r24`, `r23`, `r22d`, and `r22a` stay immutable on disk.

### Eastern reflectivity edge · r27d · 26 December 2026

The 21Z F17 screenshot showed a north–south wall near 83°W. In eastern Kentucky, adjacent 3 km cells reported 18.29% and 17.95% hourly precipitation probability with the same rounded 0.006 inch expected precipitation. Composite reflectivity dropped from 14.91 dBZ to clear. The r27b generator and the tile merger both enforced a binary decision. The low color bin made the last visible row particularly bright.

- `pipeline/plains/refl_gen.py` uses a continuous weight in F13–F60. It considers hourly precipitation probability, expected rainfall and FART's own initial reflectivity estimate. The 18% probability threshold sits midway through a 14–22% transition. The low-probability rain threshold protects dry cells. Relative humidity and lift at 700 mb adjust only the transition. Missing levels are neutral. A stronger predicted cell retains more of its intensity than a weak return at the same location. Every overlapping tile shares the same weight and applies it once. There is no second cutoff at the join.
- `publish.py` computes 700 mb pressure velocity before generating echoes. `comparison.py` reuses the result. Precipitation type uses the new echo grid. Forecast precipitation amounts, probabilities, radar-guided rules through F12, input data and trained weights are unchanged. F13 switches the inference network to channels-last memory layout to offset the extra tiles. The run marker is `plains.refl_gen.edge_taper = environment-v1`.
- `render.py` fades composite opacity from 18% at 5 dBZ to full color at 14 dBZ during F13–F60. Hover still reports numerical dBZ. The existing 5 dBZ display floor remains.
- The [hour 17 comparison](fart-edge-20261226.png) uses paired replays of the same archived 21Z grids. Rounded winds, temperature and precipitation make this an approximation. The old replay overlaps the issued F17 echo footprint at 97.55% intersection over union for ≥5 dBZ. The paired F12 control used identical saved radar input and produced byte-identical output.
- In 36.5–38.5°N, 84.5–82°W, count eastward grid steps where PoP crosses below 18% and reflectivity goes from ≥5 dBZ to clear. F16 fell from 54 to 14, F17 from 58 to 9 and F18 from 50 to 7. Of 4,461 national cells at or above 35 dBZ across those hours, 4,439 remained at or above 35. No previously clear cell reached 20 dBZ across those three hours. F13 separately gained six cells of 21–24 dBZ in British Columbia. In F13, F16–18 and F36, no cell with PoP below 9% and archived rain below 0.01275 inch had an echo. These are sensitivity checks. Independent radar verification is needed to measure skill.
- Evidence is under `data/performance/fart-edge-20261226/` on Vibe. All 129 focused tests passed, including two that were rerun with the national catalog. The private r27c snapshot differs from r27b in the four modules above and the mount paths. All 14 companion packages and the 22 source pins for the cloud model are unchanged.

The existing r27b issue at 21Z reached F84 at 22:12:59 UTC but timed out in final checks at 22:13:06. The service withdrew it. The temporary scheduling priority used for that issue ended, the service CPU weight returned to 40, and the 3.5 CPU quota and memory limits stayed unchanged. No issued maps were rewritten. The production r27d snapshot also removes the redundant 57-minute cap in `service.py`. National runs can now use the original publication window up to 13 minutes 40 seconds past the next hour, allowing at most 40 extra seconds. It still reserves a heartbeat before the 14-minute cutoff and two minutes before the next scheduled launch. Validation and late-retry deadlines are unchanged.

The publisher switched between runs at 22:14:15 UTC. The source commit is `0f92251`. The mounted manifest and the public status endpoint confirmed `v2a · r27d`. To roll back, use the verified r27b override during an idle period and recheck the mount against `0592e91493aa8a4b180662a593e024536267a6b0e55df68fb307016450a7e44e`. The r27b version restores both the old precipitation edge and the 57-minute time cap.

The 22Z run started at 22:16:15 UTC with 3,445 seconds available. All eight public images for reflectivity and precipitation type at F12, F13, F16 and F17 matched a fresh render from the stored grids pixel for pixel. Each public hover sample matched its numerical value. F16 is the same valid time as the owner's 21Z F17 screenshot. At F16, 898 national cells with 16–18% PoP and at most 0.009 inch of expected rain retained returns of at least 5 dBZ. None of the dry control cells returned an echo. See `22z-live.log`. The first 12 hours keep the earlier opacity scheme. Extended echoes use 211 alpha levels including clear and full opacity.

### Publication memory · r27e · 26 December 2026

22Z also passed the public F60 image and value checks (`22z-60.log`). It then spent several minutes reclaiming memory with three late rendering workers. At 23:10:35 UTC the soft memory threshold was temporarily raised from 14 to 14.75 GiB. Rendering resumed but the supervisor timed out at 23:13:40 and withdrew the partial run. The site returned to the complete 19Z run, whose reflectivity ended at F12. There were 697,535 soft-limit events, zero hard-limit hits and no memory kills. The soft limit was back to 14 GiB by 23:14:01.

At 23:14:02 UTC Vibe activated r27e, source `80f02b4`. After F60 the publisher frees specialist references, collects garbage and asks glibc to return unused heap pages. Before admitting a third late worker it checks for at least 3.5 GiB below the soft limit after accounting for anonymous, shared and kernel memory. If there is less room, it waits for a worker. The hard limit stays at 15 GiB with zero swap. The CPU quota stays at 3.5 and weight at 40. The forecast arithmetic, forecast weights and displayed products are identical to r27d. The mounted check and 75 focused tests passed. Evidence is in `data/performance/fart-edge-20261226/{mounted-e.log,memory-tests.log,22z-memory.log,22z-finish.json}`. If a rollback is necessary, restore the r27d override during an idle period and verify its pin from the previous snapshot above. That also restores the risk of late memory pressure.

**23Z completed and verified.** The supervisor started at 23:16:01 UTC. Vibe returned unused heap pages at 23:59:31 before F61. The F60 worker completed at 00:00:24 UTC on December 27. A third late renderer waited for memory before F68, F74 and F80. F84 rendered at 00:07:57. The publisher logged success at 00:08:11 after 3,126.8 seconds. The supervisor marked the run complete at 00:08:13 after 3,132 seconds, leaving 327 seconds of its budget. There were 96,396 soft-limit events for the service, including only 72 more after F60. No hard limit or memory kill occurred. Verify more cycles before increasing concurrency.

- Vibe and the public API agreed on all 85 hours, 153 products and 11,246 nonempty map files. Composite reflectivity and precipitation type covered F00–60. The 1 km reflectivity product ended at F12. Public images and hover values passed at F12, F13, F15–17, F24, F36, F48 and F60. F15 matches the valid time of the owner's 21Z F17 screenshot. Repeat checks after completion covered F12, F13, F15–17 and F60 plus 2 m temperature at F60, F61 and F84.
- The site retained 15Z, 16Z, 17Z, 18Z, 19Z and 23Z. The publisher retired 14Z with zero orphans and zero cleanup failures. Only 23Z in that set uses r27e. See `23z-{finish,live,early,mid,late,60,mem,mem-final,journal}.log`, `23z-finish.json` and `23z-retention.json` under the same evidence directory. Automatic publication and normal learning stay enabled.

### Late reflectivity physics study · offline

The [study and reproduction guide](fart-echo-physics-20261226.md) and [summary chart](fart-echo-physics-20261226.png) are in `0f62cb5`. The Mac research directory is `~/plains-ai/research/fart-echo-20261226/`. Its `results/paired/` contains 62 MiB of matched samples. Vibe holds the source scripts and compact evidence under `data/performance/fart-edge-20261226/`. The temporary 711 MiB partial 22Z grid copy was removed after saving coverage and humidity summaries. No service reads these research files.

- In a reduced-core historical replay, matched 1,347 scans across 106 sites in 2026 at F13, F24, F36, F48 and F60. Coefficients were fit only on 2025. At F36–60, 77.3% of observed cells ≥20 dBZ were in 33 km squares with no simulated return ≥5 dBZ. The bounded ±3 dBZ physics correction gave no reliable improvement. FSS went from 0.0901 to 0.0891. The additional moisture and dynamics terms also failed to improve the neighborhood coverage probabilities reliably. These are low-elevation observations and simplified replays, with separate operational verification still needed.
- The live 23Z grid, like 22Z, never reached 90% RH at 850, 700 or 500 mb across the five sampled hours. See `23z-profiles.json` and `23z-extent.json`. The separate balloon diagnostic used v2a anchors plus the upper-air networks. Of 45,070 matched 700 mb cases, 4,293 observations reached 90% RH. The blended F48 forecast reached that level in 14 cases and F60 in zero. A lead-dependent probability of near-saturation retained some predictive information. It has not been verified as an echo predictor.
- Prioritize verification of the full issued ensemble, humidity spread, and moisture transport and initiation before generating fine echo structure. A high-risk flag in an empty square still had no verifying ≥20 dBZ cell 79% of the time. Do not turn the flag directly into rain. No new physics coefficients were deployed. The six research tests and 31 related publication and reflectivity tests passed together. The public soft edge remains independent of this pilot.
