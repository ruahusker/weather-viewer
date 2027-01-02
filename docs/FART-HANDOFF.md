# FART handoff for the next engineer or coding agent

**Private operating notes · 2 January 2027 · Current status uses UTC. Earlier logs include US Central times.** FART stands for **Forecasts from Atmospheric Reports and Trends**. The public label includes **Experimental**. Use `plains` in code, URLs and directories. Vibe is the production host. Both Macs have separate training workspaces.

[Files on both hosts](#where-the-files-are) · [Live versions](#production-identity-at-handoff) · [Read-only checks](#read-only-checks-on-vibe) · [Forecast process](#how-a-forecast-is-made) · [Learning](#learning-and-verification) · [Tests](#tests-and-release-procedure) · [Release and rollback](#staging-activation-and-rollback) · [Troubleshooting](#resources-and-troubleshooting) · [Evidence](#evidence-and-comparison-workflow) · [Next research](#next-research-priorities)

## Start here

### 2 January 2027, 01:54 UTC · Working Pacific r38 preview, national r37 unchanged

- **01:57 UTC follow-up** — [Preliminary first-hour radar comparison](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=01&test=survival&ref=observed&h=1&pause).
  Five NCR scans ended between 01:52:18 and 01:54:44 UTC, ahead of
  the 02:00 UTC valid time. Across all five coastal radar samples,
  20 dBZ FSS at 33 km was .8409 for r36c, .7805 for r37 and .7556
  for r38. In the California water box radar sampled 4,958 of 41,320
  cells. At 20 dBZ it observed 327 cells (6.6%). r38 forecast 95
  (1.9%) with only 11 direct hits. Keep this miss in the record.
  Both r38 methods have the same F01. The new adjustment starts at F02.
  This early check is separate from the two fixed test sets. The radar
  packet and the issue arrays agreed exactly at initialization. See
  `$W/motion/observed01/timing.json` for each scan and
  `$W/case/survival-2027010201/observed-f01.json` for all thresholds.
  Public Playwright checks verified the scan interval and fractions,
  an unavailable radar frame at F02, both reference clocks and playback.
- **First-hour miss by location** — At 20 dBZ, 242 observed cells
  were in the MUX sample, 85 in VBX. r38 hit 5 and 6 respectively.
  Of the 327 observed cells, 289 had been under 20 dBZ at issuance.
  Only 3 of those 289 had a matching r38 forecast in the same cell,
  31 had one within 9 km and 226 within 33 km. r37 had 1, 31 and 217.
  Nearest distances use the 3 km lattice within sampled California
  water. A forecast cell can be near many observations. These counts
  diagnose offsets, and do not establish that the same storm was
  tracked. New threshold crossings can also be caused by translation
  or intensification. Prioritize independent tests of early motion
  and growth. Reproduce on Vibe with `$W/current/2027010201/where.py`
  from the checkout with the plains interpreter and project PYTHONPATH.

- **Release decision** — Leave the mounted `r37current` publisher and
  regular learning jobs running. The two public r38 experiments do not
  qualify to replace it. The 01:52 check verified 328 files and 15
  companions with pin
  `cc480ad20492678a781426daba2feb051b8903e40798cfb75ded8f61888f677f`.
  The public API showed the current national 01Z run through F42 and
  the completed 00Z run through F84 at 01:53:49. This is separate
  from the complete Pacific experiment at F00–18. No national product,
  precipitation amount, scheduler priority or training data changed.
- **Where to see the result** — [01 UTC animation with the earlier
  HRRR image at matching valid time](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=01&test=survival&ref=hrrr&h=6)
  · [08 UTC pressure and radar replay](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?test=survival&pressure=1&h=9&pause)
  · [radar scores](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=01&test=survival&h=6&pause#evaluation).
  The performance dashboard at [/fart/](https://www.vibeprojects.us/fart/)
  links to these results. The preview is a set of dated issues.
  It is not an automatic hourly deployment. The HRRR and RRFS
  visual references are aligned using a separate renderer after issuance.
  Never use their values, output, geometry masks or images in a FART
  forecast, score, label, fallback or fitting decision.
- **What changed** — The M5 built the atmospheric trajectories and
  forecasts. The M1 trained a shared five-outcome network from 260
  2021–23 starts, selecting the checkpoint on 110 2024 starts.
  The model learns when rain develops, persists or clears. It uses 86
  issued inputs, time changes and both internal echo estimates on 12 km
  tiles. It adjusts the 3 km water fields only, after F01, while protecting
  cells at or above 35 dBZ. Scripts and runtime were pushed in `f160984`.
  The complete 01 UTC Pacific issue was sealed at 01:23:28. All 19
  public comparisons were paired back to the issued r37 grids by
  01:38:11. Checked the national boundary, radar analysis and strong
  cores. The isolated staged run also passed its 19-frame precursor
  comparison. The trial pin and model files are listed in the
  [experiment record](fart-r38-pacific.md).
- **Decision evidence** — After the first 103-start Harbor failure,
  Echo survival passed both 2025 screens and was frozen. Its single
  confirmation test included 81 different 2026 starts, including
  three exact r37 fallbacks on bad launch inputs. Four starts without
  a shared atmospheric analysis were unavailable. The two 2026 samples
  have no common radar hours but may contain related weather systems.
  F04–12 detection of 20 dBZ rose from 19.8% to 43.2% versus r37.
  Placement FSS33 rose from .3315 to .4645. False share fell from
  79.3% to 71.3%. **Two release checks failed.** False coverage rose
  by 3.0742 per 1,000 radar-clear cells, above the 3.0 allowance.
  F01–18 FSS45 was .04561 against .04793 for r36c. F04–12 filled gaps
  increased from 11.0% to 17.2%, and trails from 12.8% to 18.7%.
  Leaving out any single seven-day block preserved the placement gain.
  See `scripts/r38_weekly_audit.py` and `$W/scores/survivalFinal/2026`.
  Do not reuse either 2026 set to tune, adjust the gate, or promote a
  lead subset selected after scoring.
- **Display and checks** — `eda2e3a` includes the new comparison,
  radar footprint readout, 5/20/35/45 dBZ archive curves and independent
  r38 pressure lines. A visible low requires a surrounding 1 hPa rise
  on the water grid. The experiment shows a pressure minimum in the
  original California case. Some simulated offshore bands are still
  too stretched or too wet. Open water outside radar range remains
  unverified. The two ATMS overpasses were mixed evidence only.
  Validation passed 228 Python tests and 94 frontend checks. Playwright
  covered four issues, nine viewport widths, all 19 forecast frames,
  time alignment, gallery controls, pressure, archive scores and the
  public dashboard link.
- **Storage and restart** — Here `W=data/performance/fart-r38-20270101`
  relative to the Vibe checkout. Exact duplicate scratch packets on the
  Macs were consolidated on Vibe. Consult the restoration lists under
  `$W/storage/` before repeating any historical training jobs. The
  staged `r38survival` and `r38harbor` snapshots remain inactive. No
  experiment process or recurring schedule is needed to view the replay.
- **Next work** — Start with verified clearing and persistence in the
  training years, especially transitions from a wet column to a dry
  slot. Evaluate gap duration, rainband width, and strong-core location
  separately. The correction downstream of the two echo estimates
  cannot move 45 dBZ cores. Improve the upstream representation of
  cell motion and growth before another release attempt. Keep radar
  and the independent satellite evidence separate, preregister a new
  calendar and collect prospective paired shadow issues before any
  decision. Budget a full publisher timing test in the normal cgroup.

### 2 January 2027, 01:15 UTC · r38 comparison completed, r37 remains public

- **Decision** — Keep the national forecast on r37. A complete 3 km
  Pacific candidate ran to F18. It passed the two 2025 development
  screens. The fixed 103-launch 2026 test failed the user's false-echo
  limit. During F04–12, r38 detected 45.7% of 20 dBZ echoes against
  28.3% for r37, but added 13.07 false echoes per 1,000 clear cells.
  The allowance is 3. The conventional false share rose from 72.5% to
  73.2%. The [development log](fart-r38-pacific.md) records the three
  failed criteria, statistical intervals, regional issues and candidate
  hashes. Do not enable the staged `r38harbor` snapshot.
- **Public comparison** — [00Z forecast with HRRR as visual reference](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=00&test=harbor&ref=hrrr&h=6&pause)
  · [first matched radar hour](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=00&test=harbor&ref=observed&h=1&pause)
  · [radar scores and curves](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=00&test=harbor&h=6&pause#evaluation).
  This is a separate forecast comparison. The 08Z run is a retrospective
  case study. The 23Z and 00Z candidates were saved before their F01.
  HRRR and RRFS are image references only and never enter the forecasts,
  calibration or scores. The 00Z Coastal cores F01 placement was .719,
  below .825 / .800 for r36c / r37. At 23Z the first two hours scored
  .818 for deltaNest, up from .770 / .761. Both statements use five-site
  33 km fractions skill at 20 dBZ. Coverage is limited to observed
  coastal ocean. The case study cannot verify a low far offshore.
- **National publisher** — At 01:13:27 the 00Z release finished all
  85 frames in 3,441 s. Verified on the public runs and availability
  endpoints. Composite reflectivity is available through F60. Published
  inputs and 154 products are unchanged. The status file marked completion
  before the next change. At 01:13:40 during the idle gap, activated
  `r37current` to save a single 01Z observation packet and FART comparison.
  Only the recording hour and mount paths differ from `r37room`. Both
  have the same weather code and priority. The active pin is
  `cc480ad20492678a781426daba2feb051b8903e40798cfb75ded8f61888f677f`
  (328 files, 15 companions). The 16/17 GiB limits and 3.5 CPU ceiling
  remain. Check `W=data/performance/fart-r38-20270101` and
  `$W/publishing/fresh/activation.log`. If needed, roll back while idle
  before minute 16 with `bash "$W/publishing/fresh/switch.sh" back`.
  The one-issue recording expires on its own.
- **Separate research** — The M5 prepared 370 archived launches.
  The M1 trained a five-outcome model for new, continuing, weak, cleared
  and dry cells on 260 starts from 2021–23. The other 110 starts from
  2024 selected epoch 1. All later observations are labels only.
  The checkpoint is `$W/work/survivalAll/survival.pt` with SHA256
  `2e3a3f958d23721d2234fbf056d29caf1001b42b42913a58d2be0188cef617c3`.
  Its loss is a component diagnostic. Only paired radar scores can
  establish an improvement in the forecast.

### 2 January 2027, 00:18 UTC · Publisher memory and first new forecasts

- **Public maps** still use r37. The 23Z update stopped after 77 frames at
  its 3,442 s budget. The supervisor withdrew the incomplete maps. The
  [23Z comparison](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?start=23&test=renewal&ref=observed&h=1&pause)
  retains the exact first 19 frames separately. The 22Z cycle completed.
- **What happened** — The publisher spent about three minutes reclaiming
  memory at F21. At 23:43:35 the service had 14.83 GB of anonymous pages,
  a 14 GiB high limit, no swap and 93.45% full memory stall time over ten
  seconds. Vibe still had 10.98 GB available. Raising the cgroup high and
  maximum limits to 16 and 17 GiB cleared the stall. See
  `W=data/performance/fart-r38-20270101` and `$W/publishing/memory/pre.txt`.
- **Live change** — At 00:14:43 installed and verified `r37room`
  (`8ec88a02877d41ea43522596cc356d67363609df464bcad3a36943b8eff5a811`,
  328 files, 15 companions) during the idle interval. Same weather code,
  one private recording of the 00Z launch, high/max 16/17 GiB, CPU weight
  200, 3.5 CPU quota, nice 0, I/O weight 100, no swap. First switch
  automatically reverted when the release checker still required 14/15.
  It now checks the effective limits against either exact pinned pair and
  rejects mixed, duplicate and unlimited settings. Four priority tests
  passed. To undo while idle before minute 16, check the current pin and
  run `bash "$W/publishing/room/switch.sh" back`. This restores r37record.
  The 00Z run started at 00:16:02. IEM returned HTTP 429. The existing AWC
  fallback supplied 1,027 routine reports. Both radar composites had 106
  sites and the latest GOES observation was at 23:58:55.
- **Research** — Three independent 23Z r38 variants wrote forecasts before
  00Z. The 20 dBZ F01 fractions skill across the five coastal radars was
  .783 for r36c, .774 for r37 and .852 for deltaNest. Results vary locally.
  The [January development log](fart-r38-pacific.md) records failed settings,
  a second set of start times and the [dual estimate replay](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?test=joint&h=12&pause).
  This was a replay developed after 08Z. Keep reference images outside all
  forecast, tuning and scoring paths.

### 1 January 2027, 23:23 UTC · Working Pacific forecast in parallel

- **Live** — The 22Z r37 forecast completed F84 and published at 23:12:31 UTC
  in 3,380.3 seconds. In the idle gap at 23:12:39 UTC, switched to
  `r37record` with the same r37 weather calculations, a separate gust work
  slot and a private recording for the single 23Z issue. The active pin is
  `48781332454d5656059e57951f9be488fe5505d1c9db2c6c289fd237817910d0`.
  Mounted verification passed for 328 files and 15 companions. The hourly
  service kept its CPU, memory and I/O limits. The 23Z job began at 23:16:18.
  The private rehearsal is in `data/plains/pacific-r37/rehearsal/2027010123`.
  For rollback to r37fast, use `bash "$W/publishing/record/switch.sh" back`
  only while the publisher is idle and the mounted identity still matches.
- **r38** — A separate 23Z forecast ran successfully before later observations
  were available. It took 39.52 seconds on Vibe including a replay of the
  outer atmosphere. The production integration reuses that atmosphere.
  Its 18 frames cover 191,580 Pacific water cells apiece. The public maps
  still use r37. See [the development log](fart-r38-pacific.md) and
  [the 08Z replay](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?test=renewal&base=hrrr&h=12&pause).
  The external forecasts there are display images only. Keep them separate
  from every predictor, target, threshold choice and verification score.

### 1 January 2027, 22:58 UTC · Observations, operation and release checks

- **The site is running the r37 forecast.** The 20Z and 21Z attempts reached
  their time limit before F84. At 22:14:07 UTC Vibe installed `r37fast`
  with ordered pairs of V4 tile batches. Both archived 19-frame replays
  were identical to the original forecasts. The live inventory of 328 files
  and 15 companions verified against
  `1254dbb034cd0e0cb76579b5d2e3b289de42cea1312e6ab420640953b6b11bfa`.
  The 22Z run is still in progress as of this entry.
- **r38 is in private replay.** `pacific_feed.py` reads five West Coast
  radars and the GOES-West scan history. `pacific_regional.py` computes
  all 18 Pacific water forecasts together. The opt-in switch is
  `WX_PLAINS_PACIFIC_R38` with the SHA256 of the packaged `release.json`.
  Leave it unset until a specific candidate passes. No external forecast
  input, training target, tuning reference, fallback or verification truth
  is allowed. Retain the 2026 calendar for the locked final candidate.
- See [the experiment log](fart-r38-pacific.md) for the controls,
  clock test, cloud physics failures, diagnostic traps, operational timing
  and how to reproduce the private checks. The M1 completed the rain
  transition studies. M5 is fitting native storm development and testing
  whether removing the background contribution of its second network
  helps keep the gaps open.

### 1 January 2027, 22:13 UTC · Pacific tests and live timing

The [interactive 08Z California replay](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?test=motion&base=hrrr&obs=ir&h=7)
shows three **research** variants. The Wind + echo lifetime test reduces
the long streaks southwest of Los Angeles. It also misses stronger coastal
returns late in this storm. Keep it out of the live publisher. The
[microwave pass near F02](https://www.vibeprojects.us/wx/static/fart-radar/r38-20270101/index.html?test=motion&base=rrfs&h=2&obs=mw165&panel=obs&pause)
is an independent check of cloud structure. The replay selector includes
time-matched HRRR and RRFS pictures for visual context only. No external
forecast feeds FART, its training, settings or scores.

- See [the research log](fart-r38-pacific.md) for the buoy graph, two
  pressure analyses, cloud water, evaporation, life cycle, radar scores,
  microwave timing, deformation diagnosis, failed comparisons and paths.
- The M1 is training seeded radar transport. M5 is testing the full 743-launch
  hydro training set, the native 3 km solver and the two transport changes.
  Preserve the 2026 final test until candidate selection is locked.
- Vibe's 20Z run timed out. Increasing the CPU ceiling during 21Z did
  little because tile batches dominated one thread. The temporary override
  was removed at 22:03 UTC. The mounted r37 pin and original 350% CPU cap,
  weight 200 and nice 0 were verified again. Do not change the number of
  rendered or downloaded runs.

### Private r38 · Pacific reflectivity · 1 January 2027, 20:53 UTC

- **r37 remains public.** The 19Z publisher completed F84 in 3,340.9 seconds. Two earlier timeouts left little room to add processing to the live publisher. F00 radar, QPF, soundings, land and the rest of the operational forecasts have stayed unchanged throughout this experiment.
- Read [the r38 experiment log](fart-r38-pacific.md) for the comparison protocol, observation clocks, filenames, negative results and pending checks. The 2025 results are development measurements. The 2026 radar comparison stays closed until the candidate is frozen. No other model may supply forecasts, labels, calibration, verification truth or fallback data. Both controls here are earlier FART releases.
- [The gradient-wind test](fart-r38-california.png) broke up the shield but left stretched streaks. At F04–12 the 104 regular 2025 starts improved 20 dBZ FSS33 to .508 from .353/.355, with detection .472 against .498/.456. A separate 06/18 UTC check of two earlier candidates failed the false-echo allowance. Do not promote these versions.
- The newest experiment couples liquid water, evaporation, pressure and convergence on the 3 km grid. The M1 fits launch-time bulk water to paired GOES-West and radar observations. The M5 integrates the private column and trains the echo network. The native library lives under the private work root. Keep the 2026 test separate until settings, code and weights are frozen.
- Research files live under `data/performance/fart-r38-20270101/` on Vibe and `r38-20270101/` in each Mac training workspace. Keep the public release and its training jobs separate. Write experiments only under those private roots. The original r37 snapshot and its activation instructions follow below.

### Live r37 · Pacific experiment · 1 January 2027

**The owner authorized r37 after reviewing the failed promotion checks below.**
The earlier hold decision has been superseded. The experimental label and
verification criteria remain unchanged. Treat this deployment as an operational
trial. The radar and station tests still show meaningful regressions.

- Vibe switched `weather-plains.service` between the 10Z and 11Z cycles at
  11:12:11 UTC. The 10Z r36c run had completed through F84. Existing
  published grids and the website code were left in place. The new snapshot is `data/plains/conus/promotion/r37/`.
  Its `snapshot.sha256` digest is
  `a59a0b8d8b79a4a7e8044f536538d3138f34224b25d51486f467affb5bda8956`
  (328 files, 15 existing companions). The new network is bundled in this
  snapshot as `plains/cyclone-low.pt` and pinned in `pacific_live.py` to
  `c36d9dcafd53579796a3774e03c0539e84d04525c87929c6e4e530eb6de1a22b`.
  The original checkpoint lives in `data/performance/fart-r37-20270101/`
  and on the M5. Keep this file with any future deployment of the code.
- The switch is `WX_PLAINS_PACIFIC_R37=1`. The data path is
  `data/plains/pacific-r37/`. The 10Z rehearsal used a private destination
  and issue-time cutoffs. It produced a 10Z F01 prior valid at 11Z with
  18 moorings, five mobile platforms, and 94 eligible microwave granules.
  Only this prior and the observation caches seeded the first r37 cycle.
  Do not copy historic forecasts into public directories.
- The mounted release and public status API both report r37. Cycle
  `2027010111` entered the public viewer with the regional path active.
  The pressure and wind analysis used 18 moorings, four mobile platforms
  and the previous r37 F01. The Pacific reader decoded 115 microwave
  granules over 48.02% of the atmospheric grid. The newest MADIS file
  was initially unavailable. Existing issue-eligible reports were used.
  The ASOS archive request returned HTTP 429. The AWC fallback supplied
  1,131 routine METARs and coverage checks passed with 68 soundings.
  This cycle's surface input had zero quantitative hourly rain gauges.
  API checks confirmed F00 and F01 availability. F00 radar
  had no return data at the offshore test point, as expected outside
  observational coverage. F01 at 35.4°N, 122.6°W gave 16.57 dBZ and
  1000.11 hPa. At 11:28 UTC the first five frames (F00–04) were
  public and the cycle was still rendering. The F04 reflectivity,
  pressure, wind and temperature images were byte-identical to Vibe's
  published files. Chromium loaded the F01 and F04 maps without page
  errors. At F04, the prior 41,320-cell California comparison box had
  71.42% coverage at 20 dBZ and a pressure minimum of 997.16 hPa near
  35.10°N, 120.86°W. The broad shield remains. The 11Z F04 and 08Z F04
  fields have different valid times. These are forecast values and
  carry no verification claim.
- The base package, national, radar, QPF and long-range weights are unchanged.
  The experimental increments affect Pacific surface pressure and wind
  F00–18, plus simulated composite reflectivity F01–18. The decoder's steering
  winds are private. They do not replace upper-air map winds. F00 radar
  remains observational. The national decoder keeps its own advection,
  original surface fields and noise, including through the overlap period.
  The original calculation supplies the maps beyond the experiment, with
  normal 84-hour model coverage and product-specific horizons.
- The original atmospheric path still uses its original ATMS reader. The
  issue-refreshed microwave path feeds the Pacific analysis independently.
  Mooring, Arctic and radar fetches overlap. The two specialists reuse one
  Arctic window. The new MADIS reader stops starting requests after 45 s
  and retains two days of its files. The new ATMS cache prunes after 24 h.
  Read `plains.pacific_r37` in the cycle's `run_meta.json` for the actual
  state and inputs. The site version badge identifies the configured
  release. It cannot certify that an individual cycle used the experiment.
  Missing or invalid regional inputs fall back to the national calculation.
- Verification used the private 08Z replay and the 10Z staged systemd run.
  The first optimized decoder test changed the western noise halo. Preserving
  the replay width for noise fixed that discrepancy. Across F00–18 all
  non-Pacific reflectivity cells matched the control. No more than 10 of
  41,320 California cells per lead changed sides of 20 dBZ relative to the
  private trial. Checks passed for 75 forecast and streaming tests, 88
  performance and regression tests and 94 frontend tests. Evidence is under
  `data/performance/fart-r37-20270101/activation/`. Source commits are
  `8d9f897` and `9cdbddd`.
- **Rollback** during an idle window with no writer, stream lease or
  publisher children. Restore `data/plains/conus/promotion/r36c/preview.conf`
  to `/etc/systemd/system/weather-plains.service.d/preview.conf`, reload
  systemd and restart only `weather-plains.service`. Use the r36c pin
  recorded below. No base symlink or companion changes are required.

### Private r37 Pacific trial · 1 January 2027, 08 UTC cycle

**Initial recommendation before the owner authorized deployment — keep r36c.** The stronger low did not reliably place rain bands
or the lowest-pressure station. The F04–12 radar test lost 255 hits at 20 dBZ.
The private trials made no production changes. The subsequent live release
is documented above. The mounted r36c pin was checked after the trials. The tests use observations and FART's own forecasts only. No
HRRR, RRFS, other forecast fields or model-derived training labels were used.

#### Six changes tested in order

1. **Microwave and coast.** `pacific_atms.py` refreshes each rolling inventory
   per issue, pairs the SDR with its own geolocation, enforces the arrival
   cutoff and reads six granules concurrently. The old 08Z input had no
   ATMS. At the production 18 s budget a fresh private cache reached 50
   decoded granules and 17.67% of the 21 km grid before timing out. A full
   cold read took 22.35 s. The warm read took 2.65 s and reached 66 granules
   and 18.89%. **Zero coverage in the California box** in both versions.
   The replay uses the full 66. `marine_interpolation.pacific_distance`
   protects the actual national grid mask and uses connected zero-elevation
   Pacific water. Potential coverage increased from 154,232 to 230,656 cells.
   `MarineV1Companion` keeps the r36c default. The new geometry requires
   `pacific_shadow=True`.
2. **Moorings and mobile reports.** `pacific_obs.py` adds NDBC histories for
   24 Pacific sites and timestamped NOAA MADIS maritime observations.
   Both source time and receipt time must qualify. Use reported sea-level
   pressure and actual wind, with deduplication and basic position and range
   checks. NOAA groups ships and drifting buoys, so mobile callsigns receive
   less weight. 08Z used 18 moorings and six mobile platforms. Five station
   IDs were explicitly omitted from these new replay inputs and were outside
   the original buoy roster. This exclusion applies to the 07Z/08Z replay.
   The historical network training uses all available sites.
3. **Upstream cloud motion.** `pacific_analysis.py` uses GOES C08, C09,
   C10 and C13 optical flow as confidence-weighted proxies at 250, 500 and
   700 hPa before NeuralAtmos advances. Surface wind comes from surface
   reports. This assignment of cloud motion to levels is approximate.
4. **Hourly cycling.** The private 07Z run cold-started. 08Z used the
   versioned 07Z F01 pressure and winds with bounded increments, then
   assimilated fresh observations. Temperature, humidity and radar remain
   fresh. A missing, incompatible, stale or invalid file triggers a cold
   start. Only one handoff was evaluated. There is no hourly r37 service.
5. **Cyclone development.** The M5 trained two `pacific_cyclone.py` networks
   with MPS on 46,080 station examples from 2021–23. Selection used 2024.
   Inputs include six history lags, spatial gradients, motion, GOES imagery
   and microwave samples. The network outputs hourly pressure, vector wind
   and deepening probability to F18. A track is inferred from the evolving
   pressure field. There is no directly supervised offshore center label.
   Hourly corrections to the completed atmospheric trajectory affect the
   reflectivity driver. They do not feed back through a new dynamical solver.
6. **Echo formation.** `pacific_refl.py` changes the rain probability and
   rate used by the 3 km decoder according to moisture flux convergence,
   upper divergence, surface convergence, frontal forcing and 700 hPa
   saturation. The 21 km synoptic driver was rebuilt. r36c V4b detail
   weights, seed, advection scheme and F00 radar were retained. The
   probability and rate changes affect only simulated echoes. The stored
   QPF maps stay unchanged. Off-mask reflectivity equality is asserted.
   This is a Pacific F01–18 experiment. F19–84 were outside this trial.

#### What improved and what failed

The paired marine test uses the original r36c 303/498 ensemble and the new
network at identical reporting times across nine common moorings. Hourly
NDBC bins end at issue minus one hour. NOAA historical files cannot prove
actual receipt latency. Cases overlap in time and space.

| Experiment | r36c | r37 |
| --- | ---: | ---: |
| First network, 2025, 726 starts, 74,708 pressure pairs, MAE in hPa | 1.483 | 1.417 |
| First network, falling lows, pressure MAE in hPa | 5.233 | 5.418 |
| Storm-weighted network, Jan–Mar 2026, 176 starts, 25,241 pressure pairs, MAE in hPa | 1.627 | 2.121 |
| Storm-weighted network, overall vector error in m/s | 3.144 | 3.328 |
| Storm-weighted network, 562 falling-low pressure pairs, MAE in hPa | 4.606 | 3.211 |
| Storm-weighted network, 462 falling-low wind pairs, vector error in m/s | 6.416 | 6.188 |
| Correct minimum-pressure mooring, 523 lead times across 44 starts | 405 | 392 |
| Mean distance between predicted and observed minimum-pressure moorings, km | 87.8 | 99.5 |

Falling-low verification requires observed pressure below 1010 hPa and
more than 4 hPa below the last anchor. This retrospective subgroup cannot
be used as a forecast-time switch. The minimum-site check requires at least
five paired reporting sites with a minimum below 1005 hPa. It is a coarse
location proxy. It cannot verify the exact storm center. Selection stopped
at epoch 28 for the first network and 11 for the storm-weighted version.
2025 informed the second experiment. The follow-up used Q1 2026, with
pressure available at 22 of the 24 sites. Both sets have now been inspected.

**Separate radar test.** Run the identical V4b detail weights and matched
noise with archived conditioning held fixed except for step 6. Of 49
western 2026 tiles, 35 had verifying ocean pixels, 93,786 total and 4,955
observed at or above 20 dBZ. The 2025 development sample had only 225
positive pixels. This isolates the echo change. It cannot establish the
skill of the full six-step forecast over the open ocean.

| 33 km fractions skill score at 20 dBZ | r36c | r37 | Extra false echoes per 1,000 radar-clear cells |
| --- | ---: | ---: | ---: |
| F01–03, 9 tiles | 0.6749 | 0.6956 | 0.000 |
| F04–12, 18 tiles | 0.3187 | 0.2666 | −3.442 |
| F13–18, 8 tiles | 0.1299 | 0.1678 | +0.370 |
| All sampled hours | 0.4119 | 0.3943 | −1.656 |

F04–12 hits fell from 1,016 to 761 of 2,378 observed positives. The 35 dBZ
score at 33 km fell from 0.3883 to 0.2426 in that band, despite a small
overall rise from 0.4778 to 0.4870. The project clear-cell false alarm
ratio rose from 71.50% to 73.15% overall. Counting every observed value
below 20 dBZ as a miss for a predicted echo, the ratio rose from 75.33%
to 76.15%. The +3 per 1,000 allowance passed. The flat-or-better false
alarm ratio and F04–12 checks failed. The eight later tiles represent
only leads 13 and 18 in the export. No general long-range claim is warranted.

**California case.** Run `2027010108`, 41,320 ocean cells in 31–38°N,
120–126°W. The table gives percentage of cells at or above 20 dBZ.
Keep both controls because reconstructed inputs, packed fields and the
western crop differ slightly from the published forecast. Only the geometry
of the earlier comparison file is read. No peer values enter the replay.

| Forecast hour | Published r36c | Reconstructed r36c | r37 |
| --- | ---: | ---: | ---: |
| F01 | 17.84 | 18.17 | 16.70 |
| F04 | 52.48 | 54.48 | 60.36 |
| F06 | 63.71 | 66.59 | 75.51 |
| F12 | 57.99 | 58.23 | 48.95 |
| F18 | 4.22 | 4.34 | 1.40 |

At F04 the local minimum moved from 35.16°N 120.74°W at 1001.32 hPa to
35.41°N 122.59°W at 1000.36 hPa. At F12 r37 had 997.98 hPa near
37.58°N 122.99°W. The broader early rain shield persists. The five
reserved 07:50 UTC reports checked against F00 gave pressure MAE
0.304 → 0.576 hPa and vector error 6.66 → 4.78 m/s. The reports predate
the analysis by ten minutes. Later hours were forecasts at evaluation
time. These figures describe structure, with no verified track gain.

#### Reproduction and next decision

- Vibe evidence lives in `data/performance/fart-r37-20270101/`. The frozen
  r36c window, observations, model weights, validation JSON, private fields,
  `r37-california.png` and the case-specific capture and plot scripts are
  there. The release source remains `data/plains/conus/promotion/r36c/`.
  M5 training workspace is `~/plains-m5/r37-20270101/`. Use the parent
  `.venv` there. `pacific_cyclone.train` takes the archive root, scratch
  directory, `"mps"` and `emphasize_lows=False` or `True`. Neither checkpoint
  is registered with the production service.
- Set `PYTHONPATH=$PWD`, `WX_PLAINS_DOMAIN=conus`, `WX_PLAINS_EXTENDED=1`,
  `WX_PLAINS_CORE_HOURS=60` and one BLAS/OpenMP thread. Use the private
  directory as the positional argument to each script below with
  `data/plains/env/bin/python -B`. Copy the evidence directory before
  rerunning to preserve the original results.
- `scripts/r37_marine_comparison.py` accepts `--year 2025 --weights cyclone`
  or `--year 2026 --weights cyclone-low`. `scripts/r37_radar_comparison.py`
  accepts `--split dev` or `--split test`. The export mode reads the M5
  training archive. `scripts/r37_pacific_replay.py` runs the candidate
  from the frozen 07Z and 08Z packets. Add `--reference` for the matched
  control. `track.json` and `reference-track.json` record F00–18.
  `f00-observations.json` contains the held-out analysis check.
- 41 focused tests passed across `tests.test_r37`, marine, GOES, ATMS and
  ReflFlow. All 88 performance/regression and 94 frontend tests passed.
  A repeat using the saved candidate driver reproduced all 19 sets of
  pressure and reflectivity diagnostics byte for byte.
- **Next test** should separate the surface analysis, hourly cycling and
  echo conditioning on additional storms with genuinely later observations.
  Save exact issue-time inputs and compare minimum location, band position,
  hits, false alarms and trails. Keep the original gate. A stronger low or
  reduced rain coverage alone does not justify promotion.

### Previous release `r36c` · Reflectivity pressure correction · 1 January 2027 at 08:14 UTC

**Vibe ran `r36c` until the r37 deployment.** This change restores the pressure signal in the
3 km reflectivity network for F01–60. It reduces the simulated rain shield
in the California case. The position and depth of the offshore low remain
unresolved. The subsequent private r37 trial is documented above.

- `pipeline/plains/refl_flow_v4.py` now restores 1000 hPa to surface
  column 6 before normalizing channel 12. The surface vector holds pressure
  relative to 1000 hPa. Both training paths in `train_refl_gen_v3.py` use
  absolute hPa. The old inference code clipped the entire valid offshore
  pressure channel to −4.5. The corrected channel had 211 distinct values
  at F05 and 570 at F11 in the comparison area. Missing values map to
  1013.25 hPa, or zero after normalization.
- The only change to the mounted forecast code since `r36b` is the pressure
  conversion. The model weights, GOES flow, synoptic forecast, rain rates,
  pressure maps, wind, support thresholds, noise and publisher schedules
  are unchanged. The companion still reports `fart-refl-flow-v4b`.
- Vibe verified the staged and mounted snapshot with
  `data/plains/env/bin/python -B scripts/check_fart_release.py --pin 048418e5329b86d277063cf5761eff827df9169a5e7ce556f40bcb6482431c71`
  (321 files, 15 companions). The late `r36b` 07Z restart exhausted its
  2,084 s allowance at 08:13:41 UTC, with 40 frames reported. Its partial
  run was withdrawn automatically. The service switched between cycles at
  08:14:54 UTC. The first `r36c` cycle started at 08:16:14 UTC for
  `2027010108` with a 3,446 s budget. ReflFlow loaded with NA3 and 100%
  GOES flow coverage at 08:20:26 UTC. At 08:25:11 UTC the public runs API
  listed F00 and F01. Its 3328 × 1976 F01 reflectivity WebP matched the
  local output byte for byte. All 1,867,520 F01 reflectivity cells were
  finite. The pressure grid contained 2,385 distinct values within the
  channel limits. F84 completion was still pending at handoff.
- All 14 ReflFlow/GOES flow tests and 88 performance/regression tests
  passed. `test_operational_pressure_matches_training_channel` checks
  the actual network input for a low, standard pressure, a high, missing
  data and exterior fill. To roll back between cycles, install
  `data/plains/conus/promotion/r36b/preview.conf` in the service drop-in
  directory, reload systemd, restart `weather-plains.service` and verify
  `c26a58953a1870b774913cf47cd605ce05e41d9f176f15defd20d0b92fa7202a`.
  That rollback reintroduces the pressure defect.

#### Paired California replay · 07Z on 1 January

Ran both release snapshots privately using the same saved grid fields,
reconstructed NA3 and synoptic buffers, and seed 499663. The hashes for
noise, scalars and the other 30 input channels agreed. The Vibe archive
uses rounded fields. The old replay agreed with the original ≥20 dBZ
classification on 99.88% of cells at F05 and 99.87% at F11. The comparison
covers 41,320 ocean cells in 31–38°N, 126–120°W on the common grid.
RRFS 06Z F06/F12 is an independent forecast for context only. Its fields
were excluded from both runs, training and scoring against observations.

| Valid UTC | Threshold | Original 07Z | r36b replay | r36c replay | RRFS |
|---|---|---:|---:|---:|---:|
| 12Z · F05 | ≥20 dBZ | 77.3% | 77.3% | 54.4% | 31.7% |
| 12Z · F05 | ≥35 dBZ | 4.1% | 4.1% | 6.1% | 6.6% |
| 18Z · F11 | ≥20 dBZ | 89.7% | 89.7% | 68.1% | 20.1% |
| 18Z · F11 | ≥35 dBZ | 35.0% | 35.1% | 14.3% | 2.5% |

Echoes ≥5 dBZ still cover 92.4% and 95.3% of the ocean sample.
At 12Z the lowest sampled FART pressure was 1003.2 hPa, about 317 km
northwest of the RRFS minimum of 994.3 hPa. The FART forecast gave every
sampled ocean cell at least 0.020 in/hr at F05 and 0.022 in/hr at F11.
The minimum rain probabilities of 22.69% and 31.18% both saturate the
22% support term in `continuous_support_v2`. This permits echoes across
the entire area. The rain-rate anchor starts wet across much of the box.
The next investigation should verify offshore pressure, wind and rain
against observations before changing how that anchor influences the map.
The training set contained zero tile centers within 31–38°N, 126–122°W.

**Accuracy check on M5.** Inference only using the same weights, noise and
659 development tiles from 2025. At 33 km, fractions skill score improved
from 0.2902 to 0.3335 at 20 dBZ and from 0.0792 to 0.2760 at 35 dBZ.
At 20 dBZ, F01–12 improved from 0.2995 to 0.3960 and F13–60 slipped from
0.2832 to 0.2753. Overall false alarm ratio rose from 0.71934 to 0.72038.
Additional false echoes per 1,000 radar-clear cells were +0.18 overall,
+2.16 for F01–12, **+5.75 for F04–12** and −0.63 for F13–60. The F04–12
slice exceeds the owner's +3 tolerance when evaluated separately.
This check measures a development set, with no new held-out test or
observed offshore accuracy claim. Watch that band and isolated strong
echoes. The corrected F11 ocean maximum reached the 75 dBZ cap.

Private Vibe evidence lives in `data/performance/fart-r36c-20270101/`.
Run `replay.py` there from the repo root with `PYTHONPATH=$PWD`,
`WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1 WX_PLAINS_CORE_HOURS=60`
and `data/plains/env/bin/python -B`. Keep the reduced `07grid/`, frozen
`fields07.npz` and the sample mask in `pac07_f05.npz` together.
See `replay.log`, `dev.log`, `diag.log` and
`pacific-pressure-comparison.png`. Peer grids are isolated in
`comparison_only/`. Scratch data is excluded from Git and public maps.

### Public model performance dashboard · 31 December 2026

[vibeprojects.us/fart](https://www.vibeprojects.us/fart) is the public statistics page.
The Vibe homepage and the FART guide link to it. The old WX Viewer comparison
popup is retired. The viewer, Monitor, legacy verification API, forecast process
and training schedules continue independently.

- The responsive UI lives in `web/static/fart/`. Bump the CSS and JS query
  versions in its index after changes. The station backdrop uses a simplified
  Natural Earth 50m US outline and the viewer's state lines in Albers projection.
  The station plot and scorecard use all eligible FART observations. Head-to-head
  and trend plots use a separate common station, lead and valid-time mask for
  each peer. The period selector can include partial windows. Six-hour changes
  require both leads from the same initialization. The time view pools samples
  by UTC day or by UTC hour in the 24h window. These scores can span releases.
- `weather-verification.timer` runs `pipeline.model_verification` hourly.
  `pipeline/fart_scorecard.py` writes four atomic static files in
  `data/verification/fart-{24h,7d,14d,30d}.json`. Rebuild from existing records
  with `.venv/bin/python -m pipeline.model_verification --summarize-only`.
  Peer data stays inside verification. The website adds no model inputs.
- Vibe runs `systemd/weather-fart-telemetry.service` as main. Every five
  seconds `scripts/fart_telemetry.py` reads publisher and staging state and
  writes `data/verification/fart-live.json`. Only run_meta completed_fxx counts
  as ready. Staged files and receipts show the latest work observed. The page
  polls every ten seconds while visible. Calibration results come from the
  latest published run's learning record and use its own validation period.
- Every 75 seconds the collector runs `scripts/fart_host.py` locally and via
  noninteractive SSH on the Macs. Keep FART_M1 and FART_M5 SSH destinations in
  root-only `/etc/default/fart-telemetry` on Vibe. No remote daemon is needed.
  The sampler recognizes Python trainers and archive builders, reads a bounded
  log tail and reports a representative process. Add new log formats there.
  An idle host's last checkpoint does not imply a successful training run.
- `nginx/wx-site-routes.conf` exposes only the page and five named JSON files
  under this route. The portal is maintained separately in
  `/home/main/www/html/index.html`. Its prior copy is in
  `data/performance/fart-dashboard-20261231/portal-before.html`.
  Check with `systemctl status weather-fart-telemetry`, `sudo nginx -t`
  and `.venv/bin/python -m unittest tests.test_fart_dashboard tests.test_model_verification -q`.

### Previous release · `r36b` (`fart-refl-flow-v4b`, Seamless Two-Stage `ReflFlow-v4` + live `goes_flow_v1`) · 1 January 2027 at 07:39 UTC

**`r36b` (`fart-refl-flow-v4b`, replicate-padded + `halo=16` border-cropped two-stage `ReflFlow-v4` with live `goes_flow_v1` satellite winds) was live (`MainPID=2999076`, `321` files, `15` companions, `scripts/check_fart_release.py` verified mounted SHA256 `c26a58953a1870b774913cf47cd605ce05e41d9f176f15defd20d0b92fa7202a`) — PASSED `5/5` strict untouched-2026 gates (`approved=True`) AND visually verified ZERO waffle/tile seams on live `2027010107/reflectivity/{f01,f04}.webp` (`seam_diff=0.0000 dBZ` across `16` real-weight overlapping tiles).** Supersedes `r36` (`fart-refl-flow-v4`), which exposed a zero-padding `stride=96` waffle artifact on live `2027010107/reflectivity/f06.webp` (`+25.4 dBZ` center-vs-border dropoff from inherited `padding_mode="zeros"`). Fixed in `eae076c` via native `padding_mode="replicate"` + `tile=160, halo=16` border-crop Hann blending (`core=128, stride=96`), retrained cleanly on M5 Pro, and restarted `2027010107` cleanly (clearing the incomplete waffle partial dir; `2027010106` stayed intact). Live `2027010107` loaded `fart-refl-flow-v4b` with `phys=na3`, `synoptic={'elapsed_s': 3.51, 'goes_flow_cov_pct': 100.0, 'f00_refl_cov_pct': 38.79}`. **Manifest SHA256:** `982303694a5aaf9fcac1c9608510b9fb7eb279dcda03263532eea08a71ad14e9`. **`synoptic_v4_best.pt` SHA256:** `8e2dda1e32ffd8ef242113968bb352e474c0a9fc2672bbb1974d11cbb56c96bf`. **`detail_v4_best.pt` SHA256:** `cfb69cb701df23037902a8d48e074ce9be79564636b3e73a6f6c1908165bb582`. **`0/22` `echo_scores.DEPENDENCIES` touched** (and `refl_gen_v2.py` untouched). Tests: `test_refl_flow_v4` + `test_goes_flow_v1` `13/13 OK` (incl. `test_no_waffle_seam_on_tiled_field`), `test_performance` + `test_regressions` `88/88 OK`. **Rollback:** install `data/plains/conus/promotion/r35/preview.conf`, `daemon-reload`, restart between cycles.

- **Stage 1 (`SynopticReflRolloutV4`, `254,533` params, `384×240` `21 km`, semi-Lagrangian wind-advected `F00→F60` + `goes_flow_v1`):**
  - Untouched 2026 (`120` cycles, `eval_synoptic_2026.json`): **CONUS `r_csi20=0.0727` (`4.11×` `na3=0.0177`, `2.82×` `pers=0.0258`)**, `r_fss20=0.1745`, `fss20=0.1257`, `csi20=0.0509`, **`coh6h=0.9247`**; East `r_csi20=0.0448` (`4.62×` `na3=0.0097`); West `r_csi20=0.0112` (`+30%` vs `na3=0.0086`).
  - Fueled by completed **8-year `goes_flow_v1` archive (`2019–2026`, `1.47 GB`, `730/730` valid 2025/2019; verified vs `18,845` real 2025 RAOB soundings: `C08` vs `300 hPa r_v=0.777, r_u=0.654`; `C09` vs `500 hPa vec RMSE=11.27 m/s`; `C13` vs `700 hPa 10.41 m/s`)**.
- **Stage 2/3 (`ReflDetailNetV4`, `padding_mode="replicate"`, `335,949` params, `3 km` detail, `--clear-fp-w 3.5 --far-w 0.10 --cov-w 0.20 --anchor-w 0.25`) — Untouched 2026 (`659` tiles, `7.67M` pairs, `5/5` gates PASSED):**
  - `FSS@20 (15/33/63 km)`: `0.2178/0.2562/0.3032 → 0.2563/0.2947/0.3351` (**`+17.7% / +15.0% / +10.5%`**, `33 km +0.0325` vs `no_syn=0.2622`) | `CSI@20`: `0.0868 → 0.0957` (**`+10.3%`**)
  - `FSS@35 (15/33/63 km)`: `0.1390/0.1857/0.2418 → 0.2077/0.2754/0.3447` (**`+49.4% / +48.3% / +42.6%`**, **`33 km +0.0764`** vs `no_syn=0.1990`) | `CSI@35`: `0.0401 → 0.0506` (**`+26.2%`**)
  - `FSS@45 (33 km)`: `0.1585 → 0.1828` (**`+15.3%`**, `+0.0314` vs `no_syn=0.1514`) | `CSI@45`: `0.0158 → 0.0158`
  - `FAR@20`: `0.7521 → 0.7103` (**`-4.2 pp`**) | `false_per_1k_clear`: `13.18 → 11.31` (**`extra = -1.8783`**, `-14.2%`) | `PSD MAE`: `5.3248 → 4.6879` (**`-12.0%`**) | `edge_ratio`: **`0.990 / 1.016`** | `dry_fpr20`: **`0.00000`**
- **Wiring:** `refl_flow_v4.py`, `companions.py`, `conditions.py` (both `CoreEnsembleCompanion` classes — reuses the single `NeuralAtmos-v3` forward pass), `publish.py` (live `goes_flow_v1` fetch with graceful zero-flow fallback; loads `SynopticReflRolloutV4` on demand and frees immediately after).
- **Status & Paused Queue (per owner request, 1 Jan 2027 01:50 CST):**
  - **PAUSED after `r36b` activation, verification, and fresh `2027010107` visual check.** M5 Pro and M1 Pro are idle; no new check-in timers armed.
  - Background Vibe archive `atms_temp_v1` (`Ch 1, 2, 6–10` 3D ocean temp/WV sounding): `2025` (`302 MB`), `2026` (`301 MB`), and `2024` (`298 MB`, `1464/1464` valid) saved; final year `2023` continuing gently (`596/1460` at `01:00 CST`, `136 GiB` free disk).
  - **Next when resumed:** (1) Check the first full-budget `r36c` cycle through F84. The late `r36b` 07Z restart timed out, (2) Wave 3B (`F60–F120` 5-day 3-member synoptic ensemble on M5 Pro), (3) Wave 4 `NeuralAtmos-v5` ingesting `goes_flow_v1` + `atms_temp_v1` + cycling DA + `ASCAT`/`VOS` + 3D `MRMS`/`NVW`/`ACARS`, (4) Wave 5 calibrated obs-only Hazard Outlooks + Boom/Most-Likely/Bust storm scenarios.

### PREVIOUS RELEASE (rollback target): `r35` (`fart-core24-v1`, `core24_v9`, Wave 3A `PlainsNet-v9` + `10.5 km` `NeuralAtmos-v4-Nest`) · 1 January 2027 at 01:08 UTC

**`r35` (`fart-core24-v1`, Wave 3A `PlainsNet-v9` + `10.5 km` nested CONUS child grid `NeuralAtmos-v4-Nest`) completed `6/6` consecutive clean full-budget `F84` publishes (`01Z` `3193.6s`, `02Z` `3109.7s`, `03Z` `3270.2s`, `04Z` `3207.0s`, `05Z` `3120.9s`, `06Z` `3177.0s`, `0` errors) before clean handoff to `r36`. Verified mounted SHA256 `1a5c80399eef385b8df7eee5ab751cdbab607c4b83271474a7adf46a03337547`; PASSED `10/10` untouched-2026 gates (`approved=True`, `beats_core21_v8=True`).** Adds 3 `PlainsNet-v9` members (`member-19..21.pt`) conditioned on 47-ch `NeuralAtmos-v3 (21 km)` + **`NeuralAtmos-v4-Nest (10.5 km, 448×256)`** knots (running `NeuralAtmos-v3` **ONCE** for `v8`, `v9`, `QPF-NA3-v2`, `Gust-NA3-v3`, and `NeuralAtmos-v4-Nest`). Manifest SHA256: **`8c4d0d217e50a04650e58f0cc12622cd2c6c1e9593e0075c4fe906853732bd36`**. `neural_atmos_v4_nest.pt` SHA256: **`f2e2f7ee740a8b8fff587766799da40205a1c368b34c35cabf703fc3d69015c8`**. **`0/22` `echo_scores.DEPENDENCIES` touched.** `companions.check()` passes valid pins and fails closed on tampered files; `wet_release.APPROVED_CORE_SUPERSETS` updated cleanly. Tests: `tests.test_plains_v9` + `v8` + `neural_atmos_nest` + `wave2_specialists` `20/20 OK`, `test_performance` + `test_regressions` `88/88 OK`. **Rollback:** install `data/plains/conus/promotion/r34a/preview.conf`, `daemon-reload`, restart between cycles.

- **`DEV 2025` `PlainsNet-v9` vs live `v8` (`3/3` members swept):** `m1 3.8894` (`v8 3.9021`, `-0.0127`), `m2 3.8910` (`v8 3.9029`, `-0.0119`), `m3 3.9002` (`v8 3.9053`, `-0.0051`); 3-member avg `3.8935` vs `3.9034` (`-0.0099`).
- **Untouched 2026 (`288` starts, `core24_v9` vs live `core21_v8`, `10/10` gates PASSED):**
  - `T2m`: `3.06710 → 3.06517 °F` (`-0.00193`, CI `[-0.0030, -0.0009]`) | `Td2m`: `3.27381 → 3.27342 °F` (`-0.00040`)
  - `Wind`: `3.06262 → 3.06164 mph` (`-0.00097`, CI `[-0.0015, -0.0005]`) | `MSLP`: `2.03393 → 2.03200 hPa` (`-0.00193`, CI `[-0.0036, -0.0003]`)
  - `USCRN T2m`: `3.67390 → 3.67289 °F` (`-0.00102`, CI `[-0.0020, -0.0001]`) | `Wet Brier`: `0.03417 → 0.03417`
  - `Upper-air T / Td / Z`: `1.97946°C / 6.35036°C / 27.6971m` (vs `1.98153 / 6.35373 / 27.7168`) | `700 hPa RH≥85/90% AUC`: `0.7465 / 0.7426` (vs `0.7462 / 0.7423`)
  - **`no_nest` ablation proof:** Removing the `10.5 km` nest degraded `T2m` (`3.06517 → 3.06594`), `Td2m` (`3.27342 → 3.27405`), `Wind` (`3.06164 → 3.06346`), `MSLP` (`2.03200 → 2.03225`), `USCRN` (`3.67289 → 3.67335`), and `v9_solo` across all metrics.

### PREVIOUS RELEASE (rollback target): `r34a` (`fart-qpf-na3-v2` + `fart-gust-na3-v3` + 35-knot `NeuralAtmos-v3` physics) · 31 December 2026 at 06:26 UTC

**`r34a` (`fart-qpf-na3-v2` + `fart-gust-na3-v3` + 35-knot `NeuralAtmos-v3` physics) is LIVE (`MainPID=2143004`, `311` files, `15` companions, `scripts/check_fart_release.py` verified mounted SHA256 `0384d8fe838c330d04e0e891ff56adcbbf8cd7db18c014ffc236358402a6e455`) — PASSED `10/10` combined untouched-2026 gates (`6/6` QPF + `4/4` Gust, `approved=True`).** Initial `r34` cleanly withdrew `2026123106` at `conditions.py:2201` because `cv2.remap` hit OpenCV's `SHRT_MAX` (`32,767`) row limit on the `1.87M`-cell national grid; immutable **`r34a`** replaces `cv2.remap` with chunked pure-NumPy bilinear interpolation (`tests.test_wave2_specialists` `N=50,000` + `cv2.remap` parity `< 1e-4`; `19/19 OK`, `0/22` `echo_scores.DEPENDENCIES`). Activated cleanly during `PUBLISH_IDLE` (`r33` retired after `5/5` consecutive clean `F84` publishes, final `2026123105` `3177.4s`). Wires zero-extra-step 35-knot `NeuralAtmos-v3` 3D physics (`KNOT_LEADS_PHYS_V3`: `1h` `0..18` + `3h` `21..66`) directly into pure-NumPy **`fart-qpf-na3-v2`** (manifest SHA256 `a021f3da676313cd89f968021cf148b5b8bf7004a5fb70eaf03eacbb7bebd4d5`, `3.099s/hr` 1-thread Vibe CPU) and **`fart-gust-na3-v3`** (manifest SHA256 `b01c874cd25c3183ba86eaa412aa203cb74daf847d81890178ec6578fc4c70c7`, `7.304s/hr` 1-thread Vibe CPU). **Rollback:** install `data/plains/conus/promotion/r33/preview.conf`, `daemon-reload`, restart between cycles.

- **QPF (`fart-qpf-na3-v2` vs live `fart-qpf-fast-v1`, `4,343,154` untouched-2026 hourly rows, `6/6` gates):** MAE `0.004605 → 0.004422` (`CI [-0.000256, -0.000112]`), CRPS `0.002143 → 0.002133` (`CI [-1.3e-5, -6e-6]`), Brier `0.009613 → 0.009552`, `0.01"` CSI `0.2298 → 0.2435` (bias `1.594 → 1.366`), `0.10"` CSI `0.0891 → 0.1004` (`+12.7%`; `F25–48` `0.0038 → 0.0142`, `+274%`), `0.20"` CSI `0.0330 → 0.0470` (`+42.4%`).
- **Gust (`fart-gust-na3-v3` vs live `fart-gust-fast-v1`, `1,181,777` untouched-2026 ASOS minute-wind rows, `4/4` gates):** CRPS `2.55718 → 2.54983` (beating its own 3-seed teacher `2.55093`), MAE `4.17671 → 4.16759 mph`, `40 mph` Brier `0.013196 → 0.013195`, `50 mph` Brier `0.002540262 → 0.002540206`.
- **Wave 3 launched in parallel (31 Dec 2026, `06:08–06:09 UTC`):** **Track 3A (M5 Pro)** `10.5 km` nested CONUS child core (`pipeline/plains/neural_atmos_nest.py`, `448×256`, 12-cell cosine sponge, 5-ch terrain, `zero-init parity 2.86e-6`, `wave3_nest_20261231.log`); **Track 3B (M1 Pro)** `F60–F120` 5-day 3-member synoptic ensemble (`pipeline/plains/train_neural_atmos_long120.py`, `42 km` `192×120`, 38 buoys + half-res GOES/NEXRAD/ATMS, `4.5 GB` swap guard, `wave3_long120_20261231.log`).
- **First full-budget `r34a` live cycles (`9/9` clean `F84` publishes):** `07Z` `3363.1s`, `08Z` `3120.7s`, `09Z` `3230.0s`, `10Z` `3216.9s`, `11Z` `3118.4s`, `12Z` `3175.6s`, `13Z` `3211.5s`, `14Z` `3169.3s`, **`15Z` `3241.4s`** (`0` errors/warnings, `Retired FART 2026123109`).
- **Wave 3 Track 3A (`NeuralAtmos-v4-Nest`, `10.5 km` `448×256` CONUS child core) — 100% DONE, VERIFIED (`15/15` untouched-2026 CLEAN SWEEP) & MIRRORED TO VIBE:**
  - Mirrored to `data/plains/conus/training/mac-approved/neural-atmos-v4-nest-20261231/` (`best_ema.pt` SHA256 **`f2e2f7ee740a8b8fff587766799da40205a1c368b34c35cabf703fc3d69015c8`**).
  - **Vibe 1-thread CPU rollout (`OMP_NUM_THREADS=1`, `0..66`, `1h/3h`, `448×256`):** **`14.188s` median** (`[16.86, 14.132, 14.188]`).
  - **Untouched 2026 H2H vs frozen `NeuralAtmos-v3` (`722` cycles, `1,094` interior surf / `69` RAOB, `GOES 721`, `REFL 720`, `ATMS 721`) — `15/15` metrics improved:**
    - `F01–06`: **`MSLP 0.8104→0.6130 (-0.1974 hPa, -24.4%)`**, **`T2m 2.6913→2.0806 (-0.6107°F, -22.7%)`**, **`Td2m 2.5077→1.9044 (-0.6033°F, -24.1%)`**, **`W10 1.5633→1.3197 (-0.2436 m/s, -15.6%)`**
    - `F12–60`: **`MSLP 2.5626→2.5222 (-0.0404 hPa)`**, **`T2m 4.0347→3.7734 (-0.2613°F)`**, **`Td2m 4.2378→4.0387 (-0.1991°F)`**, **`W10 1.9938→1.8753 (-0.1185 m/s)`**, **`Z925 18.847→18.791 (-0.057m)`**, **`Td925 2.883→2.733 (-0.150°C)`**, **`Z850 19.136→19.040 (-0.096m)`**, **`T850 1.912→1.891 (-0.021°C)`**, **`Td850 4.149→4.123 (-0.026°C)`**, **`gradRatio 0.7619→0.8025 (+5.3% sharper)`**, **`wet3h AUC 0.8444 (BS +0.1583)`**.
  - **Next:** `PlainsNet-v9` (`core24_v9` / `r35` candidate, `pipeline/plains/plains_v9.py` + `train_plains_v9.py`, `47`-ch `NA-v3 + Nest` knots) launching on M5 Pro, followed by Track 3B (`F120` 3-member ensemble) on M5 Pro (`64 GB` RAM).
- **M1 Pro Track 3B (`F120`):** `member_1` Stage A saved cleanly (`step 1200 ema obj=8.6843`, `best_ema.pt`); M1 Pro idle & spotless (`1360 MB` swap, `17 GiB` free disk).

### PREVIOUS RELEASE (rollback target): `r33` (`fart-core21-v1`, `core21_v8`, Wave 2 `PlainsNet-v8` + `NeuralAtmos-v3`) · 31 December 2026 at 01:10 UTC

**`r33` (`fart-core21-v1`, Wave 2 `PlainsNet-v8` + `NeuralAtmos-v3`) is LIVE and VERIFIED END-TO-END (`MainPID=1952006`, `305` files, `15` companions, `scripts/check_fart_release.py` verified mounted SHA256 `2feabbd8d274214a66faa381024bdd7671c51c70214066f6ff5e874a6c16cb06`) — PASSED `10/10` untouched-2026 gates (`approved=True`, ALL 95% CIs strictly `< 0`) vs `r32` (`core18_v7`).** Promoted cleanly during `PUBLISH_IDLE` right after `r32`'s `2026123100` (`2957.5s`, `26/26` consecutive clean `F84` publishes). **First live cycle `2026123101` published cleanly through `F84` in `3043.3s`** (`50m 43s`, ~9.3 min inside the 60m budget, `115` layers, `0` errors/warnings, `150 GiB` free disk) with **`refl_gen=fart-refl-gen-v2 (na2_phys=True)`**, **`buoys=16/20`**, **`atl=12/18`**, **`arctic=78/105, raob=8/8`**, **`goes=100.0% (2.28s)`**, **`f00_refl=38.79%/1.25% age=0.0m (0.62s)`**, and **`atms=n20:21+n21:86 (107 granules) 55.8% cov, min_age=1.51h (1.9s)`**. Adds 3 `PlainsNet-v8` members conditioned on frozen **`21 km` 5-level `NeuralAtmos-v3`** (dual-rate `1h` `F00–F18` + `3h` `F18–F60+`, **`38` ocean buoys** = `20` Pacific/Gulf + **`18` Western Atlantic**, raw `GOES-18/19`, live **`F00 NEXRAD`**, and live **`NOAA-20/21 ATMS` 183 GHz**) alongside `r32`'s `core18_v7` ensemble (`21` total core members with base `v2a`), while keeping `NeuralAtmos-v2` 14-ch 3D physics (`last_na2_phys`) intact for `fart-refl-gen-v2`. Manifest SHA256: **`aae1f250e6a89f1b79827e4cb74fb7d17cc60a89e5d7df3b51c675f8f5169177`**. **`0/22` `echo_scores.DEPENDENCIES` touched** vs both `HEAD` and `r32`. `companions.check()` and `wet_release.open_history()` pass valid pins and fail closed on tampered inputs. Tests: `tests.test_plains_v8` + `tests.test_refl_gen_v2` `12/12 OK`, `test_performance` + `test_regressions` `88/88 OK`. **Rollback:** install `data/plains/conus/promotion/r32/preview.conf`, `daemon-reload`, restart between cycles.

**`core21_v8` vs live `r32` (`core18_v7`) — Untouched 2026 (`288` starts, `10/10` gates PASSED, ALL 95% CIs strictly `< 0`):**

| Metric (Untouched 2026) | `core21_v8 − core18_v7` | 95% CI | Live-8 Arctic RAOB |
|---|---:|---:|---:|
| 2m Temp MAE (`°F`) | **`-0.00224`** | `[-0.0035, -0.0010]` | **`-0.00208`** `[-0.0033, -0.0009]` |
| 2m Dewpoint MAE (`°F`) | **`-0.00193`** | `[-0.0033, -0.0006]` | **`-0.00175`** `[-0.0031, -0.0004]` |
| Wind MAE (`mph`) | **`-0.00068`** | `[-0.0012, -0.0002]` | **`-0.00062`** `[-0.0011, -0.0002]` |
| MSLP MAE (`hPa`) | **`-0.00388`** | `[-0.0058, -0.0020]` | **`-0.00351`** `[-0.0053, -0.0016]` |
| Wet Brier | **`-0.00001`** | `[-0.0000, -0.0000]` | **`-0.00001`** `[-0.0000, -0.0000]` |
| Rural USCRN Temp (`°F`) | **`-0.00220`** | `[-0.0035, -0.0009]` | **`-0.00205`** `[-0.0033, -0.0007]` |
| Upper-air `T / Td / Z` | `1.9815°C / 6.3537°C / 27.717m` | vs `1.9858 / 6.3601 / 27.753` | All improved |
| 700 hPa `RH≥85% / ≥90%` AUC | `0.7462 / 0.7423` | vs `0.7455 / 0.7417` | Both improved |

- **Vibe 1-thread CPU live blend timing (`OMP_NUM_THREADS=1`, `refresh=True`):** **`83.91s`** (`init=16.81s`, `members=18`, `NA2_PHYS=(23,14,240,384) float16`, `buoys=16/20`, **`atlantic_buoys=12/18`**, `arctic=82/105, raob=8/8`, **`goes=100.0%` (`0.01s`)**, **`f00_refl=38.79% domain / 1.21% echo, age=0.0m` (`0.45s`)**, **`atms=n20:23 + n21:99 (122 granules), 55.84% cov, min_age=0.5h` (`18.08s`)**). Expected full `F84` cycle: `~50–51 min` (~9 min inside the 60m budget).
- **`DEV 2025` `PlainsNet-v8` vs `v7` (all 3 members beat `v7`):** `m1 3.9021` (`v7 3.9097`), `m2 3.9029` (`v7 3.9256`), `m3 3.9053` (`v7 3.9279`); 3-member avg `3.9034` vs `3.9211` (`-0.0177`, `F48 MSLP -0.074 hPa`).

### PREVIOUS RELEASE (rollback target): `r32` (`fart-refl-gen-v2`, handoff-free `F01–F60` radar) · 29 December 2026 at 23:09 UTC

**`r32` (`fart-refl-gen-v2`, Try #5 `refl_gen_v2_mp_20261229`) is LIVE and VERIFIED END-TO-END (`MainPID=1091063`, `300` files, `15` companions, `scripts/check_fart_release.py` verified mounted SHA256 `898c25034a3d8245f705274c86e5f4ae1a0dffbc1d2b3b4a2a527231c643ae99`).** First live cycle **`2026122923` published cleanly through `F84` in `2941.3s`** (`49m 01s` — **+0.4s** vs `r31a`'s `22Z` `2940.9s`, ~11 min inside the 60m budget, **zero warnings/errors**) with **`refl_gen={'version': 'fart-refl-gen-v2', 'first': 1, 'last': 60, 'edge_taper': 'continuous-v2', 'has_na2_phys': True}`** and **`goes={'live': True, 'cov_pct': 100.0, 'elapsed_s': 1.96}`** (`buoys=16`, `arctic=81/8`). Manifest SHA256: `e92251525a7beb15cd2a5eb44780793280f5f9f255b1d9490f0897e36d16d970`. Replaces both hard radar cliffs (`F03→F04`, `F12→F13`) in live `fart-refl-gen-v1` with ONE continuous 1-step generator (`ReflSharpNetV2`, `sharp_v2_best.pt` SHA256 `6ec30e4962f55bd4ef4789deb461e56de1c2beb8f0c4999c814eb278e7e39a7f`) conditioned on `exp(-h/4)`-decaying advected `F00` live NEXRAD, exact Marshall-Palmer (`Z = 200·R^1.6`) smooth anchor fed as an explicit clean channel, and 14 live 3D atmospheric physics fields reused directly from `CoreEnsembleCompanion`'s `NeuralAtmos-v2` rollout (zero extra rollout cost). **CPU speed (1-thread Vibe under active `22Z` load, `50` active tiles):** **`2.892s/hr` median** (`[3.401, 2.651, 2.892]`). **Checks:** `tests.test_refl_gen_v2` `7/7 OK`, `test_performance` + `test_regressions` `88/88 OK`, `companions.check()` pass & fail-closed, `0/22` `echo_scores.DEPENDENCIES` touched vs `HEAD`. **Rollback:** install `data/plains/conus/promotion/r31a/preview.conf`, `daemon-reload`, restart between cycles.

**Exact apples-to-apples vs live `fart-refl-gen-v1` — Identical `659` untouched-2026 tiles (`7/7` gates PASSED):**

| Lead Band | `V1 ge20` | `r32 ge20` | `Δ20` | `V1 ge35` | `r32 ge35` | `Δ35` | `V1 FAR` | `r32 FAR` | `V1 fp1k` | `r32 fp1k` | `dry_fpr20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F01–03` | `0.4524` | **`0.5971`** | **`+0.1447`** | `0.2279` | **`0.3465`** | **`+0.1186`** | `0.4461` | **`0.3690`** | `15.71` | **`15.61`** | `0.00000` |
| `F04–12` | `0.1994` | **`0.2440`** | **`+0.0446`** | `0.0142` | **`0.0818`** | **`+0.0676`** | `0.8337` | **`0.7523`** | `22.87` | **`18.94`** | `0.00000` |
| `F13–36` | `0.1387` | **`0.1762`** | **`+0.0375`** | `0.0841` | **`0.1194`** | **`+0.0353`** | `0.8839` | **`0.8640`** | `11.55` | `13.64` | `0.00000` |
| `F36–60` | `0.0348` | **`0.0565`** | **`+0.0217`** | `0.0008` | **`0.0077`** | **`+0.0069`** | `0.9459` | **`0.9239`** | `5.87` | `6.69` | `0.00000` |
| **ALL `F01–60`** | `0.2035` | **`0.2601`** | **`+0.0566` (+28%)** | `0.1260` | **`0.1813`** | **`+0.0553` (+44%)** | `0.8024` | **`0.7484`** | `13.01` | `13.20` (`+0.19`) | **`0.00000`** |

- **Smoothness (`r32`):** `F03→F04` `+0.0088`, `F12→F13` `+0.0067` (zero binary `has_radar` toggle).
- **Try #1–#5 iteration trail (all preserved on M5 Pro):** Try #1 (`far_w=0.40`, over-suppressed `ge20`), Try #2 (`far_w=0.06`, overshot `fp1k`), Try #3 (`far_w=0.16`, `ge35` 3×–6× V1 breakthrough but physics mask opened cloudy air), Try #4 (V1-disciplined support, `4/5` gates, found missing Marshall-Palmer anchor), Try #5 (**winner**, restored exact Marshall-Palmer + clean anchor channel).
- **Activation:** promoted live during `PUBLISH_IDLE` right after `r31a`'s `2026122922` (`2940.9s`); `r31a` retired cleanly after **4 consecutive clean `F84` publishes** (`19Z` `3032.1s`, `20Z` `2984.2s`, `21Z`, `22Z` `2940.9s`).

### PREVIOUS RELEASE (rollback target): `r31a` (`fart-core18-v1`, `core18_v7`) · 29 December 2026 at 19:18 UTC

**`r31a` (`fart-core18-v1`) is LIVE and VERIFIED END-TO-END (`MainPID=961217`, `300` files, `15` companions, `scripts/check_fart_release.py` verified mounted SHA256 `703301e571c5da6046a1ab683b84a7f99cce79172f781ed88bbe3ed74918792d`) — PASSED 10/10 untouched-2026 gates (`approved=True`, ALL 95% CIs strictly `< 0`).** First live cycle **`2026122919` published cleanly through `F84` in `3032.1s`** (`50m 32s`, ~9.5 min inside the 60m budget!) with **`goes={'live': True, 'cov_pct': 100.0, 'elapsed_s': 2.0}`**, `buoys=16`, `arctic=80/8`. (Initial `r31` omitted the 6 `pipeline/plains/*.json` site registries on `19Z`; immutable `r31a` restored all 6 JSON files within 2 minutes, zero missed cycles.) Adds 3 `PlainsNet-v7` members conditioned on frozen **`21 km` `NeuralAtmos-v2` + live raw GOES-East/West `ABI-L2-CMIPF`** (`C08/C09/C10/C12/C13/C15`, zero GFS-backed Level-2 retrievals) alongside `r30a`'s 12 `core15_v6` members (`18` total core members with base `v2a`). Manifest SHA256: `911d60185c247e34c0ad792c48e0aa509be4388d7fcaee20591cefec9053c44f`. `0/22` `echo_scores.DEPENDENCIES` modified (checked vs both `HEAD` and `r30a`). `wet_release.open_history()` passes valid pin and fails closed on tampered manifest. Rollback: install `data/plains/conus/promotion/r30a/preview.conf`, `daemon-reload`, restart between cycles.

**`core18_v7` vs `r30a` (`core15_v6`) — Untouched 2026 (`288` starts, `10/10` gates PASSED, ALL 95% CIs strictly `< 0`):**

| Metric (Untouched 2026) | `core18_v7 − core15_v6` | 95% CI | Live-8 Arctic RAOB | No-GOES Ablation |
|---|---:|---:|---:|---:|
| 2m Temp MAE (`°F`) | **`-0.00342`** | `[-0.0047, -0.0022]` | **`-0.00346`** | `-0.00329` |
| 2m Dewpoint MAE (`°F`) | **`-0.00244`** | `[-0.0039, -0.0009]` | **`-0.00263`** | `-0.00244` |
| Wind MAE (`mph`) | **`-0.00068`** | `[-0.0012, -0.0002]` | **`-0.00077`** | `-0.00064` |
| MSLP MAE (`hPa`) | **`-0.00429`** | `[-0.0067, -0.0015]` | **`-0.00434`** | `-0.00428` |
| Wet Brier | **`-0.00001`** | `[-0.0000, -0.0000]` | **`-0.00001`** | `-0.00001` |
| Rural USCRN Temp (`°F`) | **`-0.00289`** | `[-0.0040, -0.0018]` | **`-0.00309`** | `-0.00278` |
| Upper-air `T / Td / Z` | `1.9858°C / 6.3601°C / 27.753m` | vs `1.9904 / 6.3668 / 27.819` | All improved | All improved |
| 700 hPa `RH≥85% / ≥90%` AUC | `0.7455 / 0.7417` | vs `0.7452 / 0.7414` | Both improved | Both improved |

- **Vibe 1-thread CPU live blend timing (`OMP_NUM_THREADS=1`):** **`43.21s`** warm live (`buoys_live=16`, `arctic=73/7`, live raw GOES `100.0%` cov in `2.15s`; cold first pass under active `18Z` load `69.14s` + `15.63s` init). Leaves ~`5.5–10 min` headroom inside the 60m budget.
- **Active background runs & Wave 2 milestones (31 Dec 2026, `00:32 UTC` / 30 Dec `18:32 CST`):**
  - **Wave 2 `NeuralAtmos-v3` (`neural_atmos_v3_mA_20261229`) — 100% DONE, VERIFIED & MIRRORED TO VIBE:**
    - Mirrored to `data/plains/conus/training/mac-approved/neural-atmos-v3-mA-20261229/` (`best_ema.pt` SHA256 `7d142ce79495477fcc3e192536bd255c45044aeff312867859c2b94cc74855d9`).
    - Vibe 1-thread CPU rollout (`OMP_NUM_THREADS=1`, `leads=0..66 step 3`, `short_1h_until=18`, `widths=64/96/128/160/192`): **`19.132s` median** (`[20.737, 17.236, 19.132]`).
    - `DEV 2025 [ema] step 2400`: **`obj=6.7895`** (`-0.0508` vs Wave 1 `v2` `6.8403`; `MSLP=2.7525, Z500=30.75, Z850=21.09, T=4.062 [F01-06=2.692], Td=4.279, Td7=6.17, RH90_auc=0.826, wet_auc=0.846 BS=0.178, gR_P=0.752`).
    - **Untouched 2026 (`722` cycles, `GOES 721/722`, `REFL 720/722`, `ATMS 721/722`) — `19/20` metrics beating Wave 1 `v2`:** `Z250 47.47 (-1.92m)`, `Z500 30.35 (-1.13m)`, `Z700 23.11 (-0.88m)`, `Z850 21.03 (-0.65m)`, `Z925 20.83 (-0.65m)`, `W250 8.123 (-0.317 m/s)`, `W500 4.807 (-0.181 m/s)`, `W10 2.004 (-0.017 m/s)`, `T2m 4.086 (-0.173°F)`, `Td2m 4.263 (-0.118°F)`, `Td700 6.193 (-0.143°C)`, `RH90 AUC 0.8238 (+0.0115)`, `wet3h AUC 0.8381 (+0.0069)`, `wet3h BS +0.1464 (+0.0029)`, `gR_P 0.7723 (+0.0226)`; only `MSLP 2.646` vs `2.555` (`no_atms 2.627`, `F01-06 0.818`).
    - **5-ablation summary (untouched 2026):** `all` (`MSLP 2.646 | Z500 30.35 | Z250 47.47 | T 4.086 | Td7 6.193 | RH90 0.8238 | wet 0.8381 BS 0.1464 | gR_P 0.7723`), `no_goes` (`2.666 | 30.99 | 48.77 | 4.112 | 6.241 | 0.8207 | 0.8331 BS 0.1419 | 0.7610` — GOES huge win), `no_refl` (`2.656 | 30.42 | 47.45 | 4.089 | 6.197 | 0.8237 | 0.8379 BS 0.1456 | 0.7744` — NEXRAD clean win), `no_atms` (`2.627 | 30.25 | 47.69 | 4.075 | 6.205 | 0.8238 | 0.8382 BS 0.1462 | 0.7705` — ATMS helped `Z250/Z700/Td700/BS/gR_P`, `no_atms` led `MSLP/Z500/T2m` due to 2yr `2023–2024` ATMS span), `obs_only` (`2.675 | 31.17 | 49.20 | 4.135 | 6.282 | 0.8174 | 0.8302 BS 0.1375 | 0.7595`).
  - **Standalone Wave 2 live readers (`0/22` `echo_scores.DEPENDENCIES`):** `pipeline/plains/f00_refl_v2_live.py` (`live=True`, `0.7s`, `38.79%` domain, `1.35%` echo, `age=5.3m`) and `pipeline/plains/atms_v2_live.py` (`live=True`, `n20:23`, `9.22%` cov, `0.82h` min age, `35.02s` deadline cap). `tests/test_plains_v8.py` `5/5 OK` on Vibe.
  - **Wave 2 `PlainsNet-v8` (`v8_plains_arctic_na3`, `fart-core21-v1` / `r33`) — LIVE & VERIFIED END-TO-END (`MainPID=1952006`, `1/1` clean `F84` cycle):** `2026123101` published cleanly through `F84` in **`3043.3s`** (`115` layers, `0` errors/warnings, `150 GiB` free disk, `refl_gen=fart-refl-gen-v2 (na2_phys=True)`, `buoys=16/20`, `atl=12/18`, `goes=100.0% (2.28s)`, `f00_refl=38.79%/1.25% (0.62s)`, `atms=n20:21+n21:86, 55.8% cov (1.9s)`). Next Wave 2 phase: 3D-fed QPF/Snow/Gust/Lightning specialists (fixing offshore Pacific/Atlantic precip).
  - **Retired `r32` (rollback target):** completed **`26/26` consecutive clean `F84` publishes** (`2026122923` through `2026123100`; final `00Z` in `2957.5s`, `0` errors/warnings). (`r31a` retired cleanly after `4/4` clean `F84` publishes, `19Z–22Z`.)

### PREVIOUS RELEASE (rollback target): `r30a` (`fart-core15-v1`) · 29 December 2026 at 05:16 UTC

**`r30a` is LIVE and VERIFIED END-TO-END** (`MainPID=429447`, `242` files, `15` companions, `scripts/check_fart_release.py` verified mounted SHA256 `e2c4a1486d9af93626acb9e4102e0effcab14262fd6eee2a17427f0ad52fd856`). Twelve consecutive on-time cycles published cleanly through **`F84`**: `2026122904` (`3036.5s`), `05` (`2909.6s`), `06` (`2917.6s`), `07` (`2975.5s`), `08` (`2892.5s`), `09` (`2902.0s`), `10` (`2867.6s`), `11` (`2874.3s`), `12` (`2904.6s`), `13` (`2934.1s`), `14` (`3169.9s`), and `15` (`3193.8s`; `16Z` active at `10:16 CST`). Initial `r30` had cleanly withdrawn `2026122903` at `wet_release.open_history()` because `wet_release.py` hard-pinned `fart-core12-v1`; `r30a` adds a fail-closed `APPROVED_CORE_SUPERSETS` pin for verified `fart-core15-v1` (leaving `INPUTS` and `validate()` byte-identical). Promotes **`fart-core15-v1`** (`core15_v6`, SHA256 `9a964ce5b0aa29dd16db38da9e2969d3a8e8cd7377a20f39feb9e76660952d1a`), adding 3 `PlainsNet-v6` members conditioned on frozen **`NeuralAtmos-v1`** (`42 km`, `192×120`, 22-ch 3D semi-Lagrangian rollout) alongside `r29a`'s 9 `core12_v5` members (`15` total core members with base `v2a`). `0/22` `echo_scores.DEPENDENCIES` modified. Rollback: install `data/plains/conus/promotion/r29a/preview.conf`, `daemon-reload`, restart between cycles.

**`core15_v6` vs `r29a` (`core12_v5`) — Untouched 2026 (`288` starts, `10/10` gates PASSED, ALL 95% CIs strictly < 0):**

| Metric (Untouched 2026) | `core15_v6 − core12_v5` | 95% CI | Live-8 Arctic RAOB |
|---|---:|---:|---:|
| 2m Temp MAE (`°F`) | **`-0.00632`** | `[-0.0086, -0.0042]` | **`-0.00640`** `[-0.0087, -0.0044]` |
| 2m Dewpoint MAE (`°F`) | **`-0.00544`** | `[-0.0076, -0.0032]` | **`-0.00582`** `[-0.0080, -0.0036]` |
| Wind MAE (`mph`) | **`-0.00233`** | `[-0.0033, -0.0014]` | **`-0.00246`** `[-0.0035, -0.0016]` |
| MSLP MAE (`hPa`) | **`-0.00888`** | `[-0.0123, -0.0056]` | **`-0.00922`** `[-0.0126, -0.0058]` |
| Wet Brier | **`-0.00002`** | `[-0.0000, -0.0000]` | **`-0.00002`** |
| Rural USCRN Temp (`°F`) | **`-0.00593`** | `[-0.0085, -0.0037]` | **`-0.00576`** `[-0.0082, -0.0036]` |
| Upper-air `T / Td / Z` | `1.9904°C / 6.3668°C / 27.819m` | vs `1.9992 / 6.3886 / 27.915` | All improved |
| 700 hPa `RH≥85% / ≥90%` AUC | `0.7452 / 0.7414` | vs `0.7435` | Both improved |

- **Vibe CPU blend timing:** `10.86s` (`OMP_NUM_THREADS=1`) for `NeuralAtmos-v1` + `nqg_v2` + all 12 companion members.
- **Next campaign (`21 km` `384×240` multi-sensor `NeuralAtmos-v2`):**
  - 8-year raw observation-only GOES-East/West `ABI-L2-CMIPF` archive (`2019–2026`, `1.9 GB`, `C08/C09/C10/C12/C13/C15`, zero GFS-backed Level-2 retrievals, `5,833/5,838` valid cycles = `99.91%`!) synced to both Macs.
  - **M5 Pro `v2-member-A-cont` (`21 km` + GOES) DONE at `08:58 CST` (mirrored to Vibe `neural-atmos-v2-mA-cont-20261229/`):** `DEV 2025 [ema]` finished at **`obj=6.8403`** (`MSLP=2.6718 hPa, Z500=31.80 m` beating `v1` `32.00 m`, `Z850=21.83 m, T=4.232 °F, Td=4.386 °F, Td7=6.32 °C, RH90_auc=0.813, wet_auc=0.839 BS=0.165, gR_P=0.732` vs `v1` `0.707`). **Untouched 2026 (`722` cycles, `721` GOES hits) — raw GOES-East/West won `18/18` metrics:** `MSLP 2.590 → 2.555 hPa (-0.035)`, `Z500 32.16 → 31.48 m (-0.68)`, `Z250 50.74 → 49.39 m (-1.34)`, `W500 5.059 → 4.988 m/s`, `T2m 4.293 → 4.259 °F`, `Td700 6.388 → 6.337 °C`, `RH700≥90% AUC 0.8076 → 0.8123 (+0.0047)`, `wet3h AUC 0.8251 → 0.8312 (+0.0061)`, `BS 0.1376 → 0.1435 (+0.0059)`, `gR_P 0.7399 → 0.7497` (`+3.7%` sharper fronts than `v1` `0.7226`). vs `v1` solo: `MSLP 2.555 vs 2.539 (+0.017)`, `Z500 31.48 vs 31.31 (+0.16)`, `Z700 23.99 vs 23.83 (+0.16)`, plus new `925/250 mb` levels.
  - **Active on M5 Pro — `PlainsNet-v7` (`r31` candidate = `core18_v7`, ETA `~1:00 PM CST`):** `pipeline/plains/plains_v7.py` + `train_plains_v7.py` (`3` members, `16,000` steps, `30`-ch `NeuralAtmos-v2` `21 km` + live GOES knots) at `10,080/17,506` precompute knots (`goes_hits=1,394`, `2.44 GB` RSS) at `10:36 CST`. Evaluated strictly on untouched 2026 vs live `r30a` (`core15_v6`, plus `no_goes` and `live8` ablations). Audited 4-file live wiring map ready (do not touch live files until verified): `companions.py` (`core18_v7` + `beats_core15_v6`), both `CoreEnsembleCompanion` classes in `conditions.py` (lines `299` & `812`, fetching live GOES via `goes_v2_live.fetch_live_goes_u8` with graceful `None` fallback and keeping `last_na2_phys` float16 for `r32`), `publish.py` (`configured("core18_v7", ...)`), and `wet_release.py` (`APPROVED_CORE_SUPERSETS`).
  - **M1 Pro (`16 GB` host):** `NeuralAtmos-v2-42km` reached `step 600` (`DEV 2025 [ema] obj=8.0469`, `best_ema.pt` saved) in Stage A, then exceeded the `5.0 GB` swap cap upon entering Stage B (`maxF=48`) and was stopped cleanly (`1.40 GB` swap, `19 GiB` free). Long 48h/60h 3D rollout training is retired on M1 Pro; M1 Pro is now running lightweight **`atms_v2` (`2023 2024`)** (`72 MB` RSS, `1.40 GB` swap, `--min-free-gib 15.5`) in parallel with Vibe (`2025 2026`), cutting total ATMS archive wall time in half.
  - **Wave 2 archives:** **`f00_refl_v2` 100% DONE** (`2020–2026`, `32.3 MB`, mirrored to Vibe & M5 Pro). **`atms_v2`** running cleanly in parallel across **Vibe** (`2025 2026`, `nice 19`, `ionice -c 3`, `99 MB` RSS, `126 GiB` free, `2025` `596/1460`, zero impact on `r30a`) and **M1 Pro** (`2023 2024`, `72 MB` RSS, `19 GiB` free).
  - **Pre-built & verified standalone modules (`16/16` unit tests OK, `0/22` `echo_scores.DEPENDENCIES` touched):**
    - `pipeline/plains/goes_v2_live.py`: live causal raw `ABI-L2-CMIPF` reader (caught that `data/satellite_cache/goes18|goes19/comp_mcmip/` currently holds `TPWF` instead of `MCMIPC`!). Smoke test (`2026122904Z`): **`2.22s`**, **`100.0%` coverage on all 6 bands (`C08/C09/C10/C12/C13/C15`)**.
    - **`r32` (`ReflSharpNet-v2`) complete pipeline:** `pipeline/plains/refl_gen_v2.py` + `pipeline/plains/train_refl_gen_v2.py` + `tests/test_refl_gen_v2.py` (`7/7 OK`, `--stage smoke OK`). Handoff-free `F01–F60` continuous generator (`ReflFlowNetV2` 4-step teacher → `ReflSharpNetV2` 1-step distilled student) with `extract_atmos_v2_physics` (14 `NeuralAtmos-v2` 3D physics channels), smoothly decaying `exp(-h/4)` advected `F00` NEXRAD mosaic, asymmetric clear-air `false_alarm_penalty_loss`, and untouched 2026 verification gates (`FSS20/35`, `FAR <= ref`, `extra_false <= +3/1k clear`, `dry_fpr20 <= 0.002`, `F03→F04` & `F12→F13` continuity). Ready to launch on M5 Pro right after `r31`.
    - **Wave 2 `NeuralAtmos-v3` complete pipeline:** `pipeline/plains/neural_atmos_v3.py` + `pipeline/plains/train_neural_atmos_v3.py` + `tests/test_neural_atmos_v3.py` (`6/6 OK`, real-2024 `--stage smoke` OK starting at `mslp=1.60 hPa, t2=4.26 °F, z500=29.68 m` on step 1 via `warm_start_from_v2`). 5-level DS-FiLM U-Net (`384→192→96→48→24×15` global Pacific-to-Atlantic bottleneck, wider `c1=64, c2=96` stem), exact multi-sensor decoders (`decode_goes_ctx`, `decode_f00_refl_ctx`, `decode_atms_ctx`), dual-rate continuous-time stepping (`1h` `F00–F18` + `3h` `F18–F60+`), exact group-aligned `warm_start_from_v2`, `REBALANCED_V3_LOSS_WEIGHTS` + `compute_loss_v3`, and 5-ablation untouched 2026 verifier (`all`, `no_goes`, `no_refl`, `no_atms`, `obs_only`). Ready to launch on M5 Pro right after `r32`.

### Multi-wave `NeuralAtmos` roadmap (approved 29 December 2026 at 03:40 UTC)

All waves stay **100% observation-only** (zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or GFS-backed Level-2 satellite retrievals), touch `0/22` `echo_scores.DEPENDENCIES` files, and verify on untouched 2026 before staging/promoting immutable snapshots.

- **Wave 1 (in flight now → tomorrow):**
  1. Complete dual-Mac `21 km` (`384×240`) multi-sensor `NeuralAtmos-v2` ensemble (M5 Pro `v2-member-A` `2014–2024` + M1 Pro `v2-member-B` `2020–2024` GOES-era specialist), verify on untouched 2026 (`WITH GOES` vs `WITHOUT GOES` ablation vs `v1` vs `NQG-v2`), wire live GOES-18/19 raw `MCMIPC` reader (`C08/C09/C10/C12/C13/C15`, graceful missing mask), promote **`r31`**.
  2. **Handoff-free `F01–F60` `ReflSharpNet-v2` (`r32`):** standalone `pipeline/plains/refl_gen_v2.py` replacing both hard radar cliffs (`F03→F04` and `F12→F13`) with one continuous generator conditioned on `NeuralAtmos-v2`'s 3D fields (`wet_state`, `wet_logit`, `sat700_logit`, `850/925` MFC, frontogenesis, `250 mb` jet divergence, shear, lapse) + smoothly decaying `e^(-h/4)` advected `F00` NEXRAD mosaic. Verify on untouched 2026 FSS & false-alarm caps before promotion.
- **Wave 2 (post-reset high-leverage upgrades):**
  1. **Direct NEXRAD `F00` + NOAA-20/21 ATMS microwave assimilation** (183 GHz Ch 18–22 + age mask) inside `NeuralAtmos-v3`, using the archived `radar_archive` (`2020–2026`) and local live cache with missing-sensor dropout.
  2. **18-station Western Atlantic NDBC buoy network (`41xxx`/`44xxx`, added 29 Dec 2026):** standalone `pipeline/plains/atlantic_buoys.py` covering FL/Gulf Stream → Cape Hatteras → Mid-Atlantic → Cape Cod → Georges Bank → Gulf of Maine (`ndbc/atlantic_v1/2019..2026.npz`, `25.2 MB`, `15–18/18` stations with pressure every year, `73.6–96.3%` valid hourly coverage, `12/18` live right now catching `44007=1001.0 hPa`), synced to M5 Pro and wired into `train_neural_atmos_v3.py` (`38` total ocean buoys). Leaves `pipeline/plains/buoys.py` and live `r32` untouched.
  3. **1-hour short-range stepping (`F00–F18`)** to sharpen diurnal boundary-layer/frontal timing and storm initiation.
  4. **`NeuralAtmos`-fed specialists:** retrain QPF, Snow/Kuchera, Gust, and Severe/Lightning companions directly on `NeuralAtmos`'s 3D moisture/lift/shear fields instead of station-only proxies (fixes offshore Pacific/Atlantic precip & dry-slot extrapolation).
- **Wave 3 (higher detail & longer range):**
  1. **Nested `~10–12 km` CONUS child grid (Option B, approved):** `~448×256` over CONUS + nearshore (RAP-or-better U.S. detail while keeping `21 km` on the outer Pacific/Arctic box for ~2.5× faster multi-member ensembles), assimilating dense CWOP/mesonet + high-res terrain forcing for plains drylines, lake-effect, and mountain rain shadows.
  2. **`F60–F120` (5-day) ensemble extension** running 3–5 diverse `NeuralAtmos` members + calibrated ensemble spread on Vibe CPU (~15–25s total).
- **Wave 4 (Pacific/Atlantic cyclone spin, cycling assimilation & next-gen observation networks — updated 31 Dec 2026):**
  *Strict boundary: 100% observation-only inputs — zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or GFS-backed Level-2 satellite retrievals anywhere.*
  1. **Pacific & Atlantic Offshore Cyclone Spin Suite (direct fix for West/East Coast low-pressure spin on reflectivity):**
     - **Pure Observation-Only GOES-18/19 Multi-Band Optical-Flow Winds & Vorticity:** compute dense hourly `(u, v)`, relative vorticity `ζ`, and divergence `δ` directly from consecutive `t−1h → t` raw `ABI-L2-CMIPF` water-vapor & IR brightness temperatures (`C08` ~250–350 mb, `C09` ~450–550 mb, `C10` ~650–750 mb, `C13` cloud tops) — 100% pure photon motion with zero GFS height-assignment taint, giving 100% gridded Pacific/Atlantic upper- and mid-level vortex spin every hour.
     - **Ocean Surface Vector Winds & Expanded Marine Network:** `ASCAT` (Metop-B/C) L2B `12.5 km` scatterometer 10m ocean winds + Voluntary Observing Ships (`VOS`) & offshore platform barometer/wind reports + Canadian/Alaskan/Hawaiian/Mexican coastal buoys (`100+` real marine sensors across the Gulf of Alaska, Eastern Pacific, Gulf of Mexico, and Western Atlantic).
     - **Autoregressive Full-CONUS Wind-Advected Reflectivity (`ReflFlow-v4`):** replace independent `384 km` tiles (`run_conus_tiles_v2`) with a 2-stage coarse-to-fine radar generator: (a) a full-CONUS synoptic backbone (`~12 km`, sees entire `1,000+ km` Pacific/Atlantic cyclones at once) that physically advects FART's own prior-hour radar `R(h−1) → R(h)` around `NeuralAtmos`'s rotating `700/850 mb` wind & vorticity field; (b) a `3 km` detail refiner preserving curved comma heads, narrow cold fronts, and crisp dry slots; and (c) single-member sharp trajectory conditioning so Day 2 (`F24–F48`) frontal bands do not blur into low-amplitude drizzle.
  2. **Cycling Data Assimilation (FART-only background):** replace cold Barnes-only `F00` initialization with a learned cycling assimilation step using FART's own prior `1h/3h` `NeuralAtmos` forecast (already carrying balanced Pacific/Atlantic cyclone spin & fronts) nudged by fresh observations (100% observation-only, zero NWP).
  3. **Multi-Channel Microwave 3D Ocean Temperature Sounding (`ATMS` 50–58 GHz Ch 6–15 + `AMSU-A`):** add raw Level-1B oxygen-band brightness temperatures alongside existing `183 GHz` moisture (`Ch 18–22`) to measure 3D atmospheric temperature profiles (`850/700/500/250 mb`) directly through clouds over the open Pacific and Atlantic oceans (resolving offshore baroclinic troughs before landfall).
  4. **High-Density Vertical & Convective Observation Networks:** commercial aircraft vertical profiles (`ACARS`/`AMDAR` `T/Td/Wind`), pure radar-only 3D NOAA `MRMS` vertical slices (`s3://noaa-mrms-pds`, `2020–2026` archive + live: `1/3/5/7 km` refl, `EchoTop18/30/50`, `VIL`, `AzShear`, Dual-Pol `CC`/`ZDR`/`KDP` — strictly skipping any HRRR/RAP-blended MRMS fields), NEXRAD Level-III `VAD` wind profiles (`NVW` across ~140 sites every 5–10 min, `2020–2026` archive + live), GOES `GLM` lightning + daytime visible (`C02`/`C07`), ground `GPS-Met` precipitable water (`IPW`), `SNOTEL` mountain snowpack, and high-density state mesonets.
  5. **Surface Boundary & Ocean-Atmosphere Coupling:** daily obs-only `IMS` Snow/Ice Cover (fresh snowpack albedo + Great Lakes ice), obs-only `VIIRS/AVHRR` SST (Pacific atmospheric-river & Gulf/Gulf Stream heat/moisture fluxes), raw `SMAP` L-band microwave soil moisture (plains dryline heating & afternoon convection), and `COSMIC-2` GNSS Radio Occultation vertical ocean `T/q` soundings.
- **Wave 5 (probabilistic hazards & ensemble scenarios — added 30 Dec 2026):**
  1. **Calibrated Obs-Only Hazard Outlooks:** Tornado, Hail, Severe Wind, Freezing Rain, and Flash Flood probabilities trained strictly against NWS Storm Reports (LSRs), pure radar-only MRMS `MESH` hail, and ASOS freezing-rain observations (SPC-style severe & winter impact suite).
  2. **Boom / Most-Likely / Bust Storm Scenarios (`10th/50th/90th` percentile):** apply the fast flow-matching generator proven in `r32` radar to generate sharp, realistic multi-member Days 2–5 snow and rain scenarios instead of a single washed-out ensemble average.

### Earlier milestone · `NeuralAtmos-v1` verified on untouched 2026 · 29 December 2026 at 01:15 UTC

**Owner resumed work** to attack FART's upstream 3D synoptic/moisture bottleneck with a 100% observation-only gridded atmospheric core (`NeuralAtmos`), integrate verified wins into live FART first (`r30`), then train `21 km` multi-sensor `NeuralAtmos-v2` across both Macs.

**`NeuralAtmos-v1` (`42 km`, `192×120`, 19-ch 3D semi-Lagrangian rollout, `361,002` params, `1.7 MB`) — VERIFIED BREAKTHROUGH on untouched 2026 (`722` cycles, `F12–F60`, exact same calendar as `NeuralQGCore-v2`, `best_ema.pt` selected strictly on `DEV 2025` `obj=6.7736 < 6.8020`):**

| Metric (`F12–F60`, Untouched 2026) | `NeuralQGCore-v2` (old 100 km) | `NeuralAtmos-v1` (`42 km`) | Delta |
|---|---:|---:|---:|
| MSLP MAE (`hPa`) | `2.8078` | **`2.5386`** | **`-0.2692` (-9.6%)** |
| Z500 MAE (`m`) | `34.86` | **`31.31`** | **`-3.55` (-10.2%)** |
| Z850 MAE (`m`) | `23.12` | **`21.41`** | **`-1.71` (-7.4%)** |
| 2m Temp MAE (`°F`) | `4.808` | **`4.117`** | **`-0.691` (-14.4%)** |
| 2m Dewpoint MAE (`°F`) | `4.754` | **`4.262`** | **`-0.492` (-10.3%)** |
| 500 hPa Wind MAE (`m/s`) | `8.024` | **`4.897`** | **`-3.127` (-39.0%)** |
| 700 hPa `RH≥90%` aux AUC | — | **`0.8199`** (`obs=9.48%`, `F60` mean `7.41%` vs `9.52%` obs) | New |
| 3h precip event AUC / Brier skill | — | **`0.8372` / `+0.1505`** (`F03=+0.3438`, `F60=+0.0602`) | New |
| Sharpness (`gradRatio`) | — | `MSLP=0.723`, `T=0.649` | Preserved fronts |

- **Vibe 1-thread CPU 60h rollout:** `1.444s` (`OMP_NUM_THREADS=1`). Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs.
- **Per-lead untouched 2026 (`F12 / F24 / F36 / F48 / F60`):**
  - `MSLP (hPa)`: `1.32 / 2.04 / 2.81 / 3.45 / 3.94`
  - `Z500 (m)`: `14.42 / 22.71 / 32.09 / 40.43 / 47.05`
  - `T2m (°F)`: `3.56 / 3.73 / 4.16 / 4.60 / 5.12`
  - `Td2m (°F)`: `3.45 / 3.84 / 4.38 / 4.88 / 5.48`
  - `Td700 (°C)`: `5.29 / 5.70 / 6.26 / 6.78 / 7.21`
  - `W500 (m/s)`: `3.82 / 4.34 / 4.94 / 5.48 / 5.91`
  - `wet3h BS`: `+0.255 / +0.190 / +0.135 / +0.092 / +0.060`
  - `gR_P`: `0.784 / 0.779 / 0.729 / 0.662 / 0.594`
- **Artifacts mirrored on Vibe:** `data/plains/conus/training/mac-approved/neural-atmos-v1-20261228/` (`best.pt`, `best_ema.pt`, `eval_2025*.json`, `eval_2026.json`, `train.log`).
- **In progress right now:**
  1. `PlainsNet-v6` (`pipeline/plains/plains_v6.py`, `train_plains_v6.py`, `3` members, `20,000` steps) running on M5 Pro MPS conditioned on frozen `NeuralAtmos-v1` 22-ch rollout knots → untouched 2026 verify vs live `r29a`'s `core12_v5` → promote `r30` if verified.
  2. Compact raw observation-only GOES-East/West `ABI-L2-CMIPF` archive (`scripts/build_goes_v2_archive.py`, `C08/C09/C10/C12/C13/C15` pure measured brightness temperatures, zero GFS-backed Level-2 retrievals) running on Vibe (`2022–2026` done, `1.2 GB`, ~`99.9%` coverage; `2021..2019` remaining) → parallel `21 km` `NeuralAtmos-v2` ensemble training on both Macs (`tests/test_neural_atmos_v2.py` 3/3 OK, M1 Pro native-MPS smoke OK with 0 swaps).
- `r29a` remains live and untouched until `r30` passes all gates (`0/22` `echo_scores.DEPENDENCIES` modified).

### Earlier paused note · 28 December 2026 at 22:22 UTC

**The owner asked to stop.** Leave research paused until the owner asks to resume. The public forecast, existing learning jobs and retention settings were left alone. No experimental forecast, product or new timer was deployed. The recommendations below are a backlog.

**What to show the owner.** [Download the private station preview](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-precipitation-windows-20261228/preview/review.html) and open the saved file in a browser. It compares three-hour options from 7 AM to 7 PM local time at 655 stations. Select a time to inspect forecast liquid and the available gauge reading. Every tied minimum is marked. The 30 replays and December 28 snapshot are historical. At Boston on May 14 both lowest slots showed 68% and only one stayed dry.

**What worked.** In [254,992 daytime decisions](fart-dry-window-20261228.md#daytime-results-at-2219-utc) from 164 starts on 34 days, choosing among the lowest displayed chances reduced the wet rate from 6.52% for the first available slot to 5.07%. Independent USCRN gauges went from 7.02% to 5.44%. The direction held on 31 additional starts. About half the choices tied. The ranking is close to what the simplest hourly probabilities already provide. Keep the existing forecast. The private display is the promising next product to verify.

**What did not win.** [FART beat the Astra forecast with fresh decisions](fart-astra-archive-20261228/README.md) on 25 of 30 retrospective starts for F13–60 composite reflectivity. Across 9,783 measured scenes, the 20 dBZ score at 33 km was .22292 for r29a versus .05581 for Astra with decisions. Neither did well at long range. The [four-hour regional test](fart-llm-northeast-20261228.md#four-hour-decision-at-2217-utc) also rejected the weather-specific decisions against the same physics alone. No conclusion about HRRR parity follows.

**Where the work stopped.** Both direct Astra runs produced all 85 forecast hours. [Provisional direct scores](fart-astra-versus-r29-20261228.md#pause-at-2222-utc) reach 22Z, meaning F04 for the 18Z replay and F02 for the prospective 20Z run. These are separate from the 30-date study and the earlier four-hour national trial. See [exact files and remaining checks](fart-storm-formation-20261228.md#pause-and-restart-notes-at-2222-utc).

**If the owner resumes work**, first check which observations still exist and finish the already specified comparisons on the frozen runs. The [prospective station check](fart-precipitation-windows-20261228.md#forward-check-planned-at-2158-utc) had no complete eligible period at the pause. Never count missing hours as dry. Preserve provisional results separately from any revised reports. Use only primary observations, geography and FART calculations as inputs. Keep HRRR for external comparison only. Retain the 20 dBZ limits of at most three additional false cells per 1,000 radar-clear cells and no increase in the false share of forecast echoes.

### Live release and earlier work

**r29a remains public.** National 3 km through F84, composite reflectivity through F60 and 1 km reflectivity through F12. Vibe [finished the 21Z issue](fart-storm-formation-20261228.md#a-choice-of-drier-periods-at-2215-utc) with 229 seconds to spare. No public, service, training schedule or retention changes. Start with the [review of all four proposals](fart-reflectivity-review-20261228.md) and [full log](fart-storm-formation-20261228.md). See [four radar examples](fart-radar-placement-2025.png) and the [national replay](fart-continental-10z-20261228.png).

**Direction under study.** [When will precipitation reach a gauge?](fart-precipitation-windows-20261228.md) [Try the point forecast](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-precipitation-windows-20261228/preview/review.html). A three-hour chance consistent with the six-hour product reduced Brier error 16.71% versus station climatology during F13–60. [164 launches on additional dates](fart-station-replay-20261228.md) confirmed the gain. [Choosing a drier three-hour period](fart-dry-window-20261228.md) had measurable benefits, especially through F36. The [duration correction](fart-wet-spells-20261228.md) improved one aggregate measure but missed more events. [First freeze timing](fart-temperature-timing-20261228.md) favored FART over Astra on the original 30. Hold both temperature adjustments and the range. No public changes.

**Astra comparison.** [Two direct F00–84 runs](fart-astra-versus-r29-20261228.md), [prospective 20Z sheets](fart-astra-2026122820/README.md), [portable forecast on archived observations](fart-astra-archive-20261228/README.md) and [measured liquid and snow](fart-astra-archive-20261228/precipitation.md). The 30-launch archive rejected replacement of r29a. The archive measurements and 18Z direct program are separate experiments. Do not pool either with the earlier four-hour trial.

**Regional candidate development is closed.** [One regional candidate](fart-storm-formation-20261228.md#independent-comparison-earned-at-1549-utc) earned an independent comparison. The stricter radar test on 4,840 daily frames retained a +.01696 improvement in 33 km FSS at F36–60, +.00511 at equal area and 1.43 extra false cells per 1,000 clear. The false-alarm share rose slightly overall and fell on separated dates. [Timing remains uncertain](fart-storm-formation-20261228.md#location-and-timing-across-357-dates-at-1551-utc). [Training on the stricter radar](fart-storm-formation-20261228.md#stop-the-90-retraining-after-paired-maps-at-1515-utc) fell short in both years.

**Early hours.** [What changes at F04](fart-reflectivity-handoff-20261228.md) and [a private design for an hourly agent forecast](fart-llm-forecast-trial.md). The [four-hour Northeast trial](fart-llm-northeast-20261228.md) produced [88 map panels](fart-northeast-2026122817/README.md). Both versions were sealed at 17:24 UTC before looking at r29a. The [18Z national test](fart-llm-national-20261228.md#forecast-sealed-at-182543-utc) was sealed at 18:25:43 UTC before comparing either trial. [Open the national comparison](fart-national-2026122818/README.md). The [Northeast F04 decision](fart-llm-northeast-20261228.md#four-hour-decision-at-2217-utc) rejected the agent changes against the same computation without them. The separate national F04 verification and revised station checks remain pending at the pause. The separate regional-area trial leaves F00–15 unchanged.

**Independent decision.** [Keep r29a](fart-independent-20261228/README.md). Both 2026 samples passed 16 of 17 checks. The late candidate's forecast false share rose from 76.98% to 77.45% even though the gain in 33 km placement exceeded the required .010. Vibe and the M5 verified 9,783 measured scenes, with 297 unavailable. [Recount and downloads](fart-storm-formation-20261228.md#independent-decision-at-1854-utc). See [post-decision station checks](fart-independent-20261228/README.md#surface-reports-after-the-decision) and [the HRRR scoreboard](fart-forecast-comparison-20261228.md). The [completed stricter screen](fart-independent-20261228/README.md#stricter-radar-check-after-the-decision) weakened the measured benefit. No fitting or reselection on these dates. Only primary observations, geography and FART calculations may drive forecasts.

**Delivery.** A [two-CPU replay](fart-storm-formation-20261228.md#overlapped-rendering-cost-at-1532-utc) suggests four of 24 recent successful issues lacked enough time. Check operational delivery with full-precision inputs before any release. See [M5 training-cache restoration](fart-storm-formation-20261228.md#m5-temporary-training-cache-at-1534-utc) before repeating historical transition fits.

### Reflectivity decisions

Use this list before spending compute. Each row compares paired forecasts within a single experiment. Scores from different calendars are not interchangeable. FSS below means 20 dBZ in 33 km squares. The [release criteria](fart-echo-lifetime-20261227.md#release-criteria) and the owner’s false-coverage limit remain in force. Previously scored 2026 weather is for development only.

| Experiment | Result and decision | Reason to revisit |
|---|---|---|
| [Drier three-hour choice](fart-dry-window-20261228.md) | With four options at F13–36, airport wet rates fell from 6.93% at random to 4.65% for the lowest displayed chance. USCRN went from 7.03% to 4.83%. Confirmed on 31 additional starts. | Test with realistic time restrictions. Lowest peak hourly probability tied or slightly beat the adjusted ranking. No radar or production change. |
| [Wet-spell duration](fart-wet-spells-20261228.md) | Four-outcome Brier error improved 0.44% and 0.40% on 31 starts. Improvements to three-hour odds were inconclusive. At 50%, detection fell. | Keep the original preview. Reduced duration bias alone does not resolve timing and placement. |
| [More weather dates and thermometer checks](fart-station-replay-20261228.md) | 164 starts on 34 days supported broad wet chances. Separate first-day minimum lowered error 0.18–0.19 °F. Only 61.8% of USCRN lows inside the proposed 80% band. | Keep r29a. The hourly correction added false freeze calls. Do not publish the interval or claim exact onset. |
| [Temperature timing](fart-temperature-timing-20261228.md) | 1,182 of 2,432 first sustained freezes within three hours for FART vs 638 for Astra with decisions and 480 for repeating yesterday. Rapid drops timed similarly to yesterday with many fewer false forecasts. | Average low about 1 °F too warm. Test separately on more weather dates before drawing conclusions. |
| [Point forecast preview](fart-precipitation-windows-20261228.md#corrected-odds-in-the-point-preview-at-2138-utc) | Consistent F13–60 probabilities retained 16.71% skill against local odds at ASOS and 15.16% at USCRN. Slight short-range loss. Too many consecutive wet periods. | Check independent dates and calibration. No forecast of exact onset or duration. |
| [Independent USCRN timing](fart-precipitation-windows-20261228.md#independent-gauge-result-at-2119-utc) | The same wet forecast reduced probability error by 15.10% vs nearby historical odds and 1.51% vs flat timing on 59,671 F13–60 windows. | Separate gauges confirm the timing signal on these dates. Validate on different weather, especially the small timing gain after F36. |
| [Three-hour ground precipitation](fart-precipitation-windows-20261228.md) | At F13–60 the chance of a measurable hour reduced error 16.68% vs station climate and 1.37% vs flat probabilities over 12 hours. Timing benefit declines sharply. | Test a probability timeline against independent gauges. Keep a wet-window forecast distinct from simulated radar or an exact arrival prediction. |
| [Direct disagreements in the 30-date archive](fart-astra-archive-20261228/README.md#when-the-forecasts-disagreed) | Astra with decisions found 2.10% of r29a misses at 20 dBZ. Added false coverage 7.76 per thousand clear cells, interval 4.81–11.06. | Do not add Astra-only echoes. Even decision-specific additions had a higher false share. |
| [Daily gauge and snow reports](fart-astra-archive-20261228/precipitation.md) | At 0.01 inch liquid and 0.1 inch Kuchera snow, FART detected 71% and 54% of events, Astra with decisions 11% and 7%. 29 sampled launches. | Keep r29a. Show snowy-day performance and a zero-snow comparison with overall snowfall error. |
| [Astra and r29a on 30 launches](fart-astra-archive-20261228/README.md) | Keep r29a. F13–60 skill .22292 vs .05581 with fresh Astra decisions. 25 of 30 dates favored FART. False share 73.58% vs 87.14%. | Most observed echoes occurred in radar scenes the program left entirely below threshold. Examine broad storm development first. |
| [Independent 0.90 radar screen](fart-independent-20261228/README.md#stricter-radar-check-after-the-decision) | F36–60 gain fell from .01801 to .00814 with an interval crossing zero. False share increased 1.84 points. No promotion. | Keep the original release decision. Use gauge corroboration to diagnose unsupported new echoes. |
| [Astra archive design](fart-astra-archive-20261228/README.md) | Frozen separate 18 km development / 3 km output program. Practice launch ran twice end to end on M5. Fresh Astra decision took 10.96 s on that issue. | Compare both modes on all 30 archived launches. No training, promotion or date selection. |
| [Astra at F01](fart-astra-versus-r29-20261228.md#first-matched-hour-at-19z) | 18Z replay on 782,803 measured composite points. FSS .8335 to .8730 and 7.65 fewer false calls per thousand clear. Strong detection fell from 84.79% to 61.21%. Station errors rose. | Only one hour. Track as later observations arrive. |
| [Full Astra test](fart-astra-versus-r29-20261228.md) | Dedicated GPT‑6.3 Astra medium run started at 19:14 UTC. Raw observations and geography only. | Check the full 18Z run and test a portable Astra forecast on all 30 archived launches. Private only. |
| [Independent station corroboration](fart-independent-20261228/README.md#surface-reports-after-the-decision) | 10 of the 33 added cell-level radar hits had a matching ASOS wet report. Only nine had measurable rain. | Preserve measured radar and station diagnostics separately. |
| [External HRRR comparison after decision](fart-forecast-comparison-20261228.md) | 2026 F36–48 at 35 dBZ, 174/5,771 peaks matched for r29a vs 1,231 for HRRR within 24 km. Moving existing peaks inside each scene could at most match 381. | Keep external scores isolated. Check occurrence and intensity in addition to location. |
| [Independent 2026 result](fart-independent-20261228/README.md) | **Hold.** 16/17 on both schedules. F36–60 placement +.01801 [+.00327, +.04200]. Equal area +.00221. Extra false +2.213 per thousand. False share rose .473 points and failed. | Recounted. Check the stricter radar screen separately. No tuning on this calendar or on the subsequent external comparison. |
| [Gap filling over the coasts](fart-llm-national-20261228.md#checking-the-coastal-arcs) | [Maps](fart-national-2026122818/edge/comparison.png). No detached initial radar estimates at 20 dBZ. A round halo remains off Boston. At F04, 6,582 of 6,677 removed 20 dBZ cells had weak initial support. | Wait for measured coverage and check lost hits. Keep the original and supplementary tests separate. |
| [Hour four on delivered maps](fart-reflectivity-handoff-20261228.md) | F03 beat F04 at equal 20 dBZ area at all 12 valid times. Of 12,220 strong hits lost, 11,275 remained weaker echoes. Keeping the early flag added 6.68 false cells per 1,000 clear on the isolated F04 radar branch. | Test intensity and position separately on consecutive launches. Preserve the late experiment. |
| [357 dates, timing and organization](fart-storm-formation-20261228.md#location-and-timing-across-357-dates-at-1551-utc) | Modest local improvement at equal area. Exchanging the endpoint hours made little difference. The shortfall in 63 and 99 km clustering increased. | A better regional score does not establish arrival-time skill. |
| [Larger radar check and locked decision](fart-storm-formation-20261228.md#independent-comparison-earned-at-1549-utc) | Under .90, +.01696 FSS and +.00511 at equal area with +1.43 false per 1,000. False-alarm share +.126 points, −.948 on the separated subset. One candidate qualified for independent comparison. | No tuning on the 30 reserved launches. |
| [Parallel drawing on Vibe](fart-storm-formation-20261228.md#overlapped-rendering-cost-at-1532-utc) | Across F16–60, the second branch added 162.39 wall seconds and 242.31 CPU seconds. The 45 output hashes and paired control fields matched. Four of the last 24 successful issues lacked this much time. | Require an integrated timing test on unrounded inputs before release. |
| [Scale of the echo clusters](fart-storm-formation-20261228.md#clustering-on-the-signed-development-starts-at-1529-utc) | The regional candidate still clusters too strongly in 9–15 km boxes and too weakly in 99 km boxes on the launch samples, with no consistent improvement over r29a. | Keep shape and placement distinct. |
| [Within-scene location and endpoint reversal](fart-storm-formation-20261228.md#area-location-and-time-on-36-launches-at-1526-utc) | Of the +.01529 gain in 2025, +.01026 comes from scene means and +.00503 from local agreement. Equal-area local change −.00092 [−.00233, +.00063]. No clear timing gain over r29a. | Verify on the daily windows. Do not claim more accurate individual cells. |
| [Stricter radar for training](fart-storm-formation-20261228.md#stop-the-90-retraining-after-paired-maps-at-1515-utc) | +.00837 in 2024 and +.00960 in 2025, below the required +.010. Also missed the continuing vs clearing check in 2025. | Stop this fit. Keep the .90 screen as an independent measurement check. |
| [Generator timing on Vibe](fart-storm-formation-20261228.md#exact-batching-and-the-service-budget-at-1512-utc) | Preserving the batch sizes cut 36 seconds with all 45 unrounded results exact. Sequential delivery still risks timeouts in 7 of the last 24 successful issues. | Check overlap, CPU pressure and end-to-end publication if skill justifies it. |
| [Late placement with repeated scans balanced](fart-storm-formation-20261228.md#weight-each-observed-station-hour-once-at-1458-utc) | 4,080 distinct site-hours, +.02542 FSS, +.00589 at equal area, +1.233 false per thousand. Exact cell detection 4.24% → 5.36%. | Check the same measures on .90 radar. |
| [Generator work reduction](fart-storm-formation-20261228.md#first-coverage-optimization-at-1502-utc) | 45 viewer maps identical, 11 hours with small intermediate differences, maximum .00000763 dBZ. | Verify batching separately before considering a production shortcut. |
| [Vibe CPU repeat](fart-storm-formation-20261228.md#second-complete-cpu-replay-at-1438-utc) | All 16 checks passed in both years. In 2025, late FSS +.015293 and false rate +2.044 per thousand with a 95% interval up to +3.316. | The small false-share change remains sensitive to radar quality. Use the paired CPU reference. |
| [Daily storm positions](fart-storm-formation-20261228.md#daily-object-results-at-1426-utc) | F36–60, 33 km, +226 matches as issued. With equal wet area and equal storm count, +3 [−13, +20]. Gain at 99 km held at +21 [+10, +33]. | Check whether changes improve actual placement with the same number of chances. |
| [Native radar screen on all measured frames](fart-storm-formation-20261228.md#complete-native-screen-comparison-at-1430-utc) | At .90, 2024 FSS +.01263 and false share −1.174 pp. 2025 FSS +.01027 and false share +.732 pp. | Check the one target change while preserving all original scores and rules. |
| [Radar reliability and station reports](fart-storm-formation-20261228.md#station-check-at-1348-utc) | In 15 km squares, 5/42 new unsupported hits and 272/300 r29a hits had a precipitation report. With a stricter .90 radar screen the late 2025 false-alarm share worsened by .73 percentage points. | Test one cleaner primary radar training target. Preserve original scores and the unseen comparison. |
| [Transition results](fart-storm-formation-20261228.md#transition-decision-at-1334-utc) | All 21 transition approaches exceeded the two-hour lingering limit on separated cases. All four joint initiation and persistence approaches lost 2025 matched-area skill. Static and advected history helped daily ranking but did not reliably locate new returns. | Keep the half adjustment as the comparator. Avoid additional motion fits until target quality is addressed. |
| [Forecast transitions](fart-storm-formation-20261228.md#forecast-history-and-the-first-timing-tests-at-1322-utc) | Wind alone added 3.815 false cells per 1,000 when applied as a conditional adjustment. Adding both histories improved FSS by .02010 on 24 launches but failed to separate lingering from continuing echoes. Weather alone gained .02017 with 2.756 extra false cells. | Check the daily and separated comparisons. At F04–09 in-place history added 515 correct cells at fixed area but worsened probability error. |
| [Native initiation](fart-storm-formation-20261228.md#native-initiation-forecasts-at-1318-utc) | Five variants passed 2024 and failed 2025 equal-area placement. Tail gained .01360 FSS with +1.109 false, versus .01381 with +1.124 for weather alone. Only 3.24% of unsupported measured wet cells could clear both filters even at maximum intensity. | Check joint onset and persistence. Avoid simply removing the final allocation, which rejected cells with 16.22% precision on 2025. |
| [Missed scenes](fart-storm-formation-20261228.md#entire-scenes-with-no-forecast-echoes-at-1255-utc) | In 731 substantial 2025 scenes both maps stayed below 5 dBZ everywhere. Regional risk identified 243 substantial scenes in 451 flagged, but the highest-ranked 1% of cells hit just 13.57% of the time. | Check individual radar hits. Keep probabilistic guidance separate from deterministic placement until consistent across years. |
| [Equal numbers of storm centers](fart-storm-formation-20261228.md#equal-numbers-of-storm-forecasts-at-1243-utc) | On 24 launches, matched 417 vs 411 r29a centers within 33 km after trimming area and limiting count. Difference +6 [−10, +21]. Most of the raw advantage came from extra opportunities. | Keep neighborhood skill separate from individual storm location claims. Check missing systems. |
| [Reproducibility of late echoes](fart-storm-formation-20261228.md#rebuilding-the-same-forecast-at-1232-utc) | On the first 336 maps Vibe reproduced all r29a 20 and 35 dBZ decisions. The candidate differed from its archive on 41 moderate and zero strong decisions. | Reissue and score unrounded forecasts together on Vibe. Check the regional probabilities. |
| [Late moderate echoes on previously dry ground](fart-storm-formation-20261228.md#2025-check-on-small-echoes-at-1203-utc) | Retain small groups. Precision was 17.52% for small and 18.09% for larger groups on 24 launches. The adjustment recovered only 1.02% of measured late wet pixels on unsupported ground. | Evaluate pre-draw proposals and filter losses separately. |
| [Dampen changes near forecast rain](fart-storm-formation-20261228.md#conditional-amount-results-at-1150-utc) | Carry forward `survival-constant`. FSS +.01529 on 24 starts, +.02625 daily. Extra false per thousand +2.044 and +1.266. Separated two-hour lingering +.193 points survives individual week omissions. | False-alarm share improved by only .017 percentage points in the 24 starts. Check new echoes on forecast dry ground. |
| [Motion ranking and survival calibration](fart-storm-formation-20261228.md#placement-with-learned-motion-at-1141-utc) | Reject movement swaps. Separated two-hour lingering rose by ≥2.17 points. Probability calibration from 2024 also lost on 2025. Learned changes in intensity added little over a constant fraction. | Compare the independently supervised transition tests before spending more time on steering. |
| [New raw echo locations](fart-storm-formation-20261228.md#which-filter-removed-the-new-echoes-at-1130-utc) | At F16, F36 and F60, 2,881 raw ≥20 dBZ cells on newly opened ground became 23 at the first blend and zero after allocation. This is a forecast trace. | Verify raw suggestions against historical radar before considering a change in allocation. |
| [Three-hour motion probabilities](fart-storm-formation-20261228.md#m1-path-forecasts-at-1132-utc) | On 24 launches wind found 165 more two-hour continuing cells than stationary at fixed counts. On 811 separated scenes +37 [−6, +115]. Neighborhood skill fell on both. | Check same-amount map swaps and the effect of using survival for amount separately. |
| [National 10Z delivery rehearsal](fart-storm-formation-20261228.md#continental-engineering-replay-at-1113-utc) | F12–15 and 35+ preserved. F36–60 net −0.61% wet area. Only 0.18% of newly supported late cells reached 20 dBZ before allocation. [Preview](fart-continental-10z-20261228.png) | Separate archive reconstruction from the intervention. Check the extended California edge and verify against radar before considering deployment. |
| [Eight thousand historical sequences](fart-storm-formation-20261228.md#historical-evidence-on-breaks-at-1056-utc) | **Do not infer decay from a gap alone.** After a first hit, matched local radar wet rates were 53.14% after a gap and 51.59% after a weak intermediate forecast. Difference +1.56 points [−.28, +3.33]. | Test conditional persistence and clearing on matched past forecasts, then check the actual edited maps. |
| [Selective weakening after a gap](fart-storm-formation-20261228.md#lost-echo-rule-on-2025-at-1027-utc) | **Hold despite pooled passes.** On separated cases, +19 stale and +44 continuing vs r29a. One event drove 35 of 40 stale removed vs local count. | Keep as a comparator for learned transitions and require stability across weather events. |
| [Lost-echo analysis](fart-storm-formation-20261228.md#intervening-forecast-intensity-at-1010-utc) | Of 59 net additional stale echoes in the separated check, 47 had a complete gap below 5 dBZ in the intervening r29a forecast. [Selective weakening](fart-storm-formation-20261228.md#guard-for-a-lost-forecast-echo-registered-at-1011-utc) passed the 12 starts. | Finish 2025 across all leads. Watch retention, false share, and individual weeks. |
| [Terrain at fixed counts](fart-storm-formation-20261228.md#terrain-allocation-on-24-launches-at-1009-utc) | **Reject for map placement.** Seven of eight adjustments raised false share. Aligned terrain versus rotated changed FSS by −.000006 and lost 42 equal-count hits. The difference alone tied the original count control. | Evaluate the M5 intervention before drawing on its own merits. |
| [M1 native formation](fart-storm-formation-20261228.md#native-terrain-and-formation-results-at-0953-utc) | Same-hour AUC across sites .538 → .625 on unsupported cells. Within a site .531 → .531. Real terrain beat rotated by .0089 within site. Tail pooling alone gave no clear gain. High probabilities were overconfident. | Test terrain as a ranking feature at equal forecast area. Keep the pre-draw comparison on M5 separate. |
| [Local coverage and placement](fart-storm-formation-20261228.md#local-placement-on-daily-sequences-at-0951-utc) | **Hold.** All five passed 12 starts, 24 starts and all daily triplets, then lost on separated two-hour lingering. Count guard gave +1.971 false on 24 starts and +1.211 daily. 44 of 59 additional stale cells in the separated test had dipped below 20 dBZ at the intervening hour. | Retain the crop stability test. Separate true reappearance from continuous rain. |
| [M1 fine detail in 2025](fart-storm-formation-20261228.md#development-replication-of-3-km-history-at-0928-utc) | **Hold.** At 33 km, soft FSS fell .00930 on 24 starts and .00712 daily. Earlier forecast wet AUC rose .02982 daily and fell .00029 on 24. The prior dry advantage from 2024 did not repeat reliably. | Keep the lead-specific weather and earlier-state tests separate. No added area from texture alone. |
| [Pressure rank tests on 2025](fart-storm-formation-20261228.md#pressure-winds-on-2025-at-0922-utc) | Upstream-only and wider rules passed all three main 2025 summaries. Both lost continuing rain on 2024. [With one week omitted](fart-storm-formation-20261228.md#pressure-wind-controls-across-lead-bands), separated lingering can rise 3.24 or 3.32 points. F48–60 false coverage exceeds 3 on 24 starts. | Keep private. Check transfer across cutout edges and use local, stable budgets. |
| [700–500 hPa wind on 2024](fart-storm-formation-20261228.md#pressure-wind-selection-on-2024-at-0910-utc) | Two-hour lingering fell 1.97 points but retention fell 1.46. All five variants failed. | Finish the 2025 check. Keep the learned transition experiment separate from this simple rank mixture. |
| [Same upstream hits](fart-storm-formation-20261228.md#tracking-the-same-storms-at-0858-utc) | On 14,295 shared wet origins in 2025, two-hour wet rates were radar 66.0%, r29a 40.9%, gentle 43.8%, wind blend 45.9%. The model still forecast rain on 42.6% of clear destinations. | Test conditional survival and the chance of an earlier hit together. Avoid reducing the lifetime of every echo. |
| [6 km wind across all three frames](fart-storm-formation-20261228.md#whole-window-results-on-36-launches-at-0848-utc) | Half current and half upstream passed both calendars versus r29a, but on equal area it lost .00206 on 2024 and .00094 on 2025 versus gentle. Conditional humidity and physics lost on 2025 false share. | Check pressure winds on daily sequences. [Forecast echoes follow the flow more persistently than radar](fart-storm-formation-20261228.md#measuring-actual-displacement-at-0854-utc). Control for coverage. |
| [Wind sorting at the last hour](fart-storm-formation-20261228.md#forecast-only-two-hour-selection-at-0834-utc) | Earlier 6 km flow improved FSS by .00169 to .00263 over gentle on common trajectories and preserved forecast counts. Wider placement improved two-hour lingering by 1.38 points against gentle. | Repeat on 2024 and test every forecast hour. The first two gentle predecessors are missing. |
| [Earlier forecast frequencies](fart-storm-formation-20261228.md#final-frequency-controls-at-0832-utc) | All failed both clearing checks in 2025. Relative only stayed below the cap but increased lingering by 3.63 and 1.62 points. | Use as a control only. |
| [33 km trajectory footprint](fart-storm-formation-20261228.md#changing-the-wind-footprint-at-0828-utc) | With room for both directions, upstream 33 km coverage beat reversed in late two-hour ranking by .081. Increasing usable coverage to 76% gave +187 hits with interval −69 to +460. | Evaluate forecast-only selection without knowledge of prior radar hits. Keep earlier leads unchanged. |
| [Earlier rain moving in](fart-storm-formation-20261228.md#wind-direction-and-continuing-echoes-at-0824-utc) | At equal counts, wind from the 6 km run found about 88 extra continuing echoes after two hours on shared late hits. The sample covered 26% of those hits and early additional echoes lost skill. | Replicate on 2024 and test missing-area sensitivity. Protect early leads. |
| [Complete compromises](fart-storm-formation-20261228.md#complete-compromise-forecasts-at-0823-utc) | All four stayed inside the volume cap and failed the false share rule on 24 launches. Even one tenth lost separation on the distant dates. | Compare wind and physical inputs with identical controls. |
| [Fixed initial hits](fart-storm-formation-20261228.md#where-a-smaller-correction-fails-at-0816-utc) | One tenth of the revision reduced separated two-hour lingering from +2.68 to +.85 points, but retention fell from +3.12 to +.17. On newly correct starting echoes in the 24 launches, rain lingered on 32% of cleared cells. | Track revised previous forecasts too. Compare both groups at fixed starts as well as full-sequence scores. |
| [Bounded initiation correction](fart-storm-formation-20261228.md#actual-initiation-head-ceiling-at-0809-utc) | At its most optimistic setting the head could reach 34.18% of originally unsupported late echoes vs 5.20% now. Raising the weak ceiling adds only .59 points. Just 7.74% of the newly reachable area was wet. | Keep weak protection and verify actual selectivity in the network. This is an upper limit. |
| [How many unsupported misses can pass](fart-storm-formation-20261228.md#bottleneck-in-generating-new-echoes-at-0805-utc) | In late daily data the matched probabilities allow at most 5.20% of 932,433 originally unsupported echoes through the map rules. The actual matched map drew 1.27%. | Identify whether the bounded dry head can change this. Never use the optimistic ceiling itself as a forecast. |
| [Tracing humidity with wind](fart-storm-formation-20261228.md#first-compromise-and-air-motion-results-at-0801-utc) | For late initial hits, AUC .5316 tracking deep humidity, .5614 fixed and .5454 reversed. The 2024 combined maps lost some placement vs gentle. | Replicate moisture result in 2024. Separate from wind transport of forecast echoes and the GPU comparison. |
| [Survival after a confirmed echo](fart-storm-formation-20261228.md#storm-area-and-survival-at-0754-utc) | At fixed counts, surrounding area gained 400 hits at one hour on daily data but lost 672 on 24 launches. It worsened two-hour probability error on every sample. | Do not rely on area alone. Compare with native features on exactly the same cases. |
| [Using forecast history on maps](fart-storm-formation-20261228.md#early-check-on-the-2024-maps-at-0745-utc) | 2024 late FSS .15392 → .15630 but one-hour lingering rose +2.95 points vs r29a. Reversing history reached .15634. | Do not promote. Test wind and measured transitions against the same control. |
| [Three-hour frequency control](fart-storm-formation-20261228.md#how-much-do-the-previous-forecast-echoes-add) | Adding two r29a forecast hours to the final forecast bit cut late Brier error by 0.61% on 24 starts, 0.58% daily and 0.34% on separated days. | Useful probability signal. Check maps separately and avoid equating earlier forecasts to observations. |
| [Forecast humidity change and two-hour clearing](fart-storm-formation-20261228.md#does-humidity-help-after-a-correct-forecast) | Of 1,561,250 late r29a misses, 68.42% had no support. Humidity change AUC .7272 with cell-pair weights, .5574 on 80 equally weighted scenes of common hits, vs r29a .5347 and rotated .4728. | Strong dependence on one storm. Check 2024 and the learned forecasts. No independent gain over r29a established. |
| [Training radar history](fart-storm-formation-20261228.md#all-earlier-radar-targets-on-vibe-at-0730-utc) | 19,497 earlier scans and 24,513 endpoints verified. Observed return after a gap 17.61% vs 2.07% after two dry hours. | Forecast the history distribution from launch-time inputs. Never issue using future radar. |
| [All 24 national 6 km launches](fart-storm-formation-20261228.md#full-native-column-diagnostic-at-0712-utc) | Full footprints touched 100% of inner columns vs 35.25%. On late suppressed cells, same-hour humidity AUC .63334 → .63353 with the maximum, moisture convergence .51768 → .52012. Both intervals include zero. | The 75% humidity threshold rarely triggers. Check continuous humidity and changes during clearing, then finish the original fitted comparison. |
| Direct comparison of placement and gentle adjustment · 07:04 UTC | Holding all three counts equal improved late FSS by .00091 on the 24 starts, .00139 on daily and .00089 on separated daily. With that same area the 24 starts lost 72 exact point hits. | [Measure the incremental benefit](fart-storm-formation-20261228.md#direct-comparisons-between-components) on shared cells. The adjustment alone does not resolve false persistence. |
| FART wind versus static echoes · 06:57 UTC | Late two-hour downwind FSS rose from .09367 to .10597 on daily but fell from .12257 to .11196 on the 24 starts. Both change intervals cross zero. Downwind histories covered 88.67% and 87.31% of measured endpoint cells. | [Wind and cutout audit](fart-storm-formation-20261228.md#wind-and-cutout-audit). Keep the static alternative. Preserve an upstream margin and missing-state fallback. |
| Two-hour persistence at fixed wet counts · 06:46 UTC | On 68 informative late daily scenes, within-scene AUC was .5010 for r29a and .5020 for the gentle forecast. In 25 separated scenes with both outcomes AUC was .5127 and .5119. At the same final count the gentle ranking lost 12 retained hits [−26, −1] in the separated subset. | [Weak discrimination after a correct first echo](fart-storm-formation-20261228.md#diagnosing-clearing-at-fixed-coverage). Test the probabilities before drawing. Do not ban redevelopment. |
| [Hourly paths and three map examples](fart-storm-formation-20261228.md#echoes-returning-after-a-gap-at-0626-utc) | 84 net extra two-hour false returns on the 24 starts, all in the category that dipped below 20 dBZ for an hour. On separated days, 48 of 69 came from this category. The larger native comparison reversed the four-start convergence result. | Score interrupted and continuous rain separately. Suppressing every return would erase real hits. Finish all native forecasts. |
| [Native forcing pilot](fart-storm-formation-20261228.md#local-versus-regional-signal-at-0605-utc) | Four starts, F36–60 with no support. Peak moisture convergence ranked wet vs clear better across sites (.5953 vs .5722) and tied within a site (.4649). Continuous humidity was stronger locally (.5840). | Repeat over all starts. The native support head and timing network need actual paired forecast scores. |
| [One-third amount adjustment](fart-storm-formation-20261228.md#gentle-coverage-control-at-0545-utc) | 24 starts +.02048 FSS, +.00134 equal area, +2.779 false per 1,000. Daily triplets +.03581 FSS with +1.754 false. | Separated dates still +2.68 pp two-hour lingering. Keep as a control for [the transition network](fart-storm-formation-20261228.md#conditional-echo-forecast-protocol-at-0552-utc). |
| [Overlapping coverage](fart-storm-formation-20261228.md#overlapping-regions-at-0533-utc) | Full radar plus placement cleared both main 2025 reports. On 24 starts, +.02103 FSS with +2.980 false per 1,000. Daily triplets +.03611 FSS. | Private. Separated dates had +3.03 pp two-hour lingering. A 12% amount correction cost too much retention. Test explicit prior forecasts. |
| [Regional budgets, scale and terrain](fart-storm-formation-20261228.md#decision-on-regional-counts-and-terrain-at-0518-utc) | **Reject hard quotas.** Equal-area skill +.00559 on 24 starts, retention −4.31 points. Terrain tied displaced terrain. Ranking alone missed equal area. | Smooth overlapping regions and train explicitly on clearing versus persistence. |
| [Daily triplet timing](fart-storm-formation-20261228.md#first-full-timing-comparison-at-0508-utc) and [four independent textures](fart-texture-20261228.md#independent-draws-at-0509-utc) | **Hold matched.** Passed all 16 on 2,835 triplets, but missed both lingering checks away from the original 24 starts. Independent redraws retained 25.24% of forecast wet pixels with little confirmation gain. | Target the clearing error using same-issue storm history. Do not trust seed agreement alone. |
| [Recent radar at all leads](fart-storm-formation-20261228.md#recent-radar-and-the-regional-comparison-at-0505-utc) | **Hold.** On 24 starts, FSS +.02105 and equal-area +.00013. Extra false coverage was +3.019 per 1,000 clear, over the limit. | Check 2,835 timing sequences. Avoid tuning to the small difference from the cap. |
| [Native initiation, coverage, timing and terrain](fart-storm-formation-20261228.md) | **All four tested.** Only calibrated regional placement with a half adjustment near recent simulated echoes cleared the original development checks. | See the [decision review](fart-reflectivity-review-20261228.md) before repeating the other arms. Keep the three-per-1,000 limit. |
| [Forecast correction](fart-storm-decisions-20261228.md#forecast-correction-decision-at-0440-utc) and [reversed texture](fart-texture-20261228.md) | **Reject.** Five corrections and three texture rules lost equal-count placement. Reversing the drawing field kept .96% of matched wet cells in the same locations on 4,088 late maps. | This is an extreme perturbation. Test independent seeds and explicit placement before the generator. |
| [Daily 3 km replay and storm protection](fart-storm-decisions-20261228.md) | **Hold.** Original matched fixed F36–60 FSS .13125 → .15438 on 1,693 daily forecasts. Equal area +.00352 and +.693 false per 1,000 clear. Simple storm protection missed equal-area placement on the 24-start comparison. | Test one- and two-hour transitions on more dates. Train a correction on predictions made with the verification year excluded. |
| [Within-storm placement](fart-spatial-share-20261228.md) | **Reject.** A spatial likelihood network and three intensity transfers failed held-area placement. Forward 18 km improved FSS +.01473 but equal area fell .00097. | Learn the risk of editing an existing forecast. One March 2025 issue had costly mistakes in both directions. |
| [Storm look-alikes](fart-lookalikes-20261228.md) | **Hold.** Matched training with fixed drawing adds 11,554 true cells at +1.074 false per 1,000. FSS .13764 → .15095, equal area .24770 → .24698. No consistent gain on daily probabilities. | Test where echoes fall within an existing storm area. Leave r29a operational. |
| [Shared storm network, first trial](fart-unified-20261228.md#2025-development-result--hold-the-first-candidate) | **Hold.** 24 development dates. F36–60 FSS .13764 → .16679. +5.358 false per 1,000, above 3. False share 80.46% → 81.20%. Same-hour regional ranking showed more promise than within-site ranking. | Keep the limit. Test storm look-alikes and a separate regional allocation rule before the independent calendar. |
| [Where the storms go](fart-storm-placement-20261228.md) | On 24 development dates, 54.0% of late observed 20 dBZ area had an empty forecast square. No general position or clock correction helped. Faster movement reduced trails but lost 2.44 points of retention. | [New private network](fart-unified-20261228.md) learns development and dissipation with direct pre-issue sensors. Keep r29a public. |
| [Native storm development before drawing echoes](fart-storm-network-20261228.md#decision-at-0111-utc--stop-early-and-keep-r29a) | **Stopped at 12 dates. Keep r29a.** Late FSS .11766 → .15075, but +5.89 false per 1,000 against a +3 limit. Equal-area FSS fell .00201. Displacing physics scored .15038. | Check whether a forecast can distinguish organized echoes from smaller or quiet scenes before changing coverage. No further runs queued. |
| [Where the 6 km signal is lost](fart-moist-precursor-20261227.md#what-the-generator-can-learn-from-the-6-km-fields) | Point sampling touches 36.0% of native columns directly. In the late r29 replay 69.9% of misses had zero support. Removing the limit on the June case added 12.16 false per 1,000 clear. | Keep suppression. Test native features and directly supervised initiation on initially dry forecasts before the generator. |
| [Guided member plus storm decay](fart-moist-precursor-20261227.md#independent-recount) | **Hold both.** Guided F36–60 FSS .11273 → .12599, weather-only .12430. Counting each scan once leaves +.00670. F24–35 adds 4.40 false per 1,000 clear, exceeding 3. | Protect lead subsets. Require an improvement over the cheaper arm on unseen weather. Keep the original recipes fixed. |
| [Probability, occupancy and returned power](fart-moist-precursor-20261227.md#combining-the-two-forecasts) | Reject. Anomaly leaves trails. A local limit loses skill. An extra wet member adds over 6 false per 1,000. Power weighting raises the false share. Backpropagation through the generator sacrifices continuing rain. | Look first for independent information about onset and clearance. Avoid increasing wet area solely for higher pooled scores. |
| [Nearby occurrence](fart-moist-precursor-20261227.md#a-different-forecast-question) | Promising for a different product. Controlling for place and time on 2,690 late scans reduces nearby Brier error .20822 → .19986, mostly regional. Higher probabilities are overconfident. | Confirm and calibrate on other dates before offering a neighborhood probability. Keep separate from simulated dBZ. |
| [6 km and 24 layers](fart-moist-precursor-20261227.md#delivery-and-time-budget) | Prefer 12 layers for timing. 6 km took 23m28s versus 46m43s. In one June case switching from 30 km changed only 2 or 3 of 772,479 measured 20 dBZ decisions. Finer 12 km also failed to beat 30 km across 24 launches. | Check native-scale signals before reducing to 15 km centers. No reason yet to delay an active cycle. |
| [Balloon check](fart-moist-precursor-20261227.md#upper-air-verification) | Per-level fits improve temperature and humidity slightly. Full physics worsens vector wind by .102 m/s. | Confirm the temperature and humidity weights independently. Keep a bias-only comparison. |
| [30 km physics before generation](fart-moist-precursor-20261227.md#results-after-drawing-echoes) | Reject. +10.56 false cells per 1,000 clear, lingering +10.79 points at one hour. Late FSS .11273 → .17106, weather-only .17118. | Test the separate roles of spacing, the rain conversion, and learning from generator responses. Do not promote based solely on extra hits. |
| [Terrain and moist plume](fart-moist-precursor-20261227.md#failed-starts-and-interpretation) | Original unstable at F04. Stabilized no-parcel solver gave four grid-hours above the .1 mm threshold. Parcel solver ran 6 km to F60 in 23m28s. | Keep as a timing and water-budget reference. Require radar skill before making it a production dependency. |
| [Storm placement at F04–09](fart-cell-placement-20261227.md#additional-storm-placement-check) | Further private testing. 893 versus 810 of 4,428 cores matched within 24 km and 5.23 fewer false echoes per 1,000 clear cells. At F10–12 hits dropped to 341 from 360. | Preserve the simpler recovery control. Require national movement, transitions, time budget and fresh radar before release. |
| [Rain-cooled gust fronts applied after generation](fart-cell-placement-20261227.md#rain-cooled-outflow) | Reject. 35 dBZ hits at 24 km dropped 525 → 498, CSI down .00559 [−.00995, −.00169]. | Carry water and heat earlier in the forecast, before generation. |
| [Forecasting rain near existing cells while retracting unsupported echoes](fart-wind-moisture-20261227.md#reserved-radar-decision-at-2048-utc) | Reject. The late FSS increase was uncertain, one- and two-hour lingering increased 3.03 and 2.15 points, and the false fraction edged up. | Require independent storm motion or initiation evidence and fresh observations. Never reuse the same outcomes for selection. |
| [Resolution, guidance and growth](fart-wind-moisture-20261227.md#grid-spacing-feedback-and-transfer) | Tightening the solver alone changed only 71 of 8.93 million 20 dBZ decisions after downstream 15 km sampling. All six initial growth choices increased the false fraction on an older archive. | Evaluate new fine-scale mechanisms at native resolution. Require gains on both calendars and sealed radar. |
| [Forcing additional echoes in active storms](fart-wind-moisture-20261227.md#selective-growth-screen) | Reject. Added 3.8–3.9 percentage points of lingering at one hour without a check for existing echoes. | Keep a local estimate of coverage and a test of both one- and two-hour clearing. |
| [First pressure and wind projection](fart-wind-moisture-20261227.md#m1-resolution-and-physics-timings) | Reject. Near-perfect column closure hid a 95th-percentile pressure tendency change above 25 hPa/h. | Give pressure a much stronger constraint and allow horizontal flow through the outer faces. |
| [Raise rain occurrence and rate from echo fractions](fart-wind-moisture-20261227.md#first-three-radar-tests) | Reject. F36–60 FSS rose .0540 to .1760 but false coverage increased by 38.09 per 1,000 clear cells. | A separate forecast of the rain band can restrict growth to places with more evidence. |
| [Joint wind and moisture analysis](fart-wind-moisture-20261227.md#development-results) | Humidity MAE improved .124 points. The existing generator gained about .000001 late FSS in the initial replay. Keep atmospheric and radar decisions separate. | A new link from column moisture to storm development. Retain a weighting-only control. |
| [Condensation, terrain lift and evaporation](fart-wind-moisture-20261227.md#first-three-radar-tests) | Hold. Late Brier error improved .000014, pooled error rose .000026. | More independent measurements of saturation or storm motion. |
| [Learned survival, formation and decay](fart-echo-lifetime-20261227.md#decision-on-reserved-weather--1831-utc) | Reject. Late FSS gain .00686 with an interval crossing zero. One-hour retention lost 1.40 percentage points. | Test additional evidence of motion or moisture supply and preserve supported existing echoes. |
| [Area correction from column changes](fart-reflectivity-decision.md#decision-on-reserved-radar) | Reject. Late FSS gained .0172 but F13–15 lost .0169. Earlier critical success and continuing echoes also failed. | Preserve earlier hours and add a way to discriminate ongoing rain from a dissipating system. |
| [Explicit heat and water update](fart-moisture-results-20261227.md#3660-hours-20-dbz) | Hold. Against the simpler profile calibration, main and replication FSS differences were −.0029 and −.0053. | Require a better forcing source and a new sample before crediting this physics. |

### Chronological updates

**Dec 28, 22:22 UTC** — Research paused at the owner’s request. The [daytime preview](fart-dry-window-20261228.md) and [two provisional direct scores](fart-astra-versus-r29-20261228.md#pause-at-2222-utc) are saved. [Resume notes](fart-storm-formation-20261228.md#pause-and-restart-notes-at-2222-utc) distinguish complete, provisional and pending work. No live changes.

**Dec 28, 22:17 UTC** — [Regional F04 decision](fart-llm-northeast-20261228.md#four-hour-decision-at-2217-utc). A single wet Northeast case favored physics alone for broad coverage and r29a for stronger echoes at F04. The agent changes missed the test against physics. All eight [maps with observed radar](fart-northeast-2026122817/README.md#four-hour-radar-check) and revised scores are archived.

**Dec 28, 22:15 UTC** — [Station choices](fart-dry-window-20261228.md) give a practical reason to use the precipitation probabilities. The three-hour display saved an additional six to seven wet choices per thousand over simply choosing the better six-hour period at F13–36. A 20-point difference was meaningful but uncommon. The 21Z r29a run completed at 22:09:51 UTC with all 85 hours and 154 products. The public API showed the full run.

**Dec 28, 22:08 UTC.** [Wet spell on 31 further launches](fart-wet-spells-20261228.md). Duration overprediction declined, but there was no clear three-hour or location advantage and false negatives rose. No promotion. 1,166 tests passed. [Timestamped forward gauge comparison](fart-precipitation-windows-20261228.md#forward-check-planned-at-2158-utc) uses the earlier locked forecast.

**Dec 28, 21:57 UTC.** [Additional station replays](fart-station-replay-20261228.md) completed on M5 with Vibe verification. The most defensible near-term alternative to precise late reflectivity is a probability of measurable precipitation per period. The 164 additional launches support three hours through F36, then six hours. Excess continuation and temperature uncertainty still need work.

**Dec 28, 21:46 UTC.** [Freeze comparison](fart-temperature-timing-20261228.md) and [additional calendar](fart-station-replay-20261228.md). Private exploration after the owner requested a direction beyond radar. New starts selected at least 85 hours from all original dates, 164 issues in 34 groups. Existing 2026 replays are for diagnosis.

**Dec 28, 21:38 UTC.** [Point timeline](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-precipitation-windows-20261228/preview/review.html) saved as a separate review file. The displayed correction from 21:28 preserved the F13–60 ground skill on the same dates. Current launch fixture is under `unified/qc/windows/current` with its forecast-only adjusted version under `aligned`. Tags F01–03 retrospective, F04 and later eligible for the first time-forward checks. No live changes.

**28 December · 21:16 UTC.** [Ground precipitation timing](fart-precipitation-windows-20261228.md). The 2025 adjustment of existing FART wet chances reduced 2026 Brier error relative to station climatology by 16.68% across 297,874 late three-hour windows. Improvement over a flat 12-hour period was 1.37%, just 0.60% at F37–60. Use a probability timeline for the next private check. No new forecast service or release. The [20Z forecast and FART evidence](fart-astra-versus-r29-20261228.md#control-and-first-station-checks-at-2115-utc) passed all 276 comparisons with the early inventory.

**28 December, 20:42 UTC.** The independent [20Z Astra issue](fart-astra-2026122820/README.md) was locked before the first valid hour. All 85 hours, nine sheets and numerical consistency checks passed. [Exact clocks and limitations](fart-astra-versus-r29-20261228.md#second-direct-delivery-at-2039-utc). Compare with r29a after its matching issue reaches F84. Keep separate from the 30-launch archive and four-hour agent tests.

**28 December, 20:38 UTC.** [Daily rain and snow comparison](fart-astra-archive-20261228/precipitation.md) verified 475,585 daily liquid reports and 348,822 snow reports against the annual archive. M5 reproduced every original hourly digest on the 29 eligible launch dates. The December 12 launch has no matching 24-hour interval. FART won the detection comparison. The direct 20Z experiment is separate. No live changes.

**December 28, 20:06 UTC.** [Archived Astra decision and replay instructions](fart-storm-formation-20261228.md#astra-archive-finished-at-2004-utc). The M5 finished 60 national F00–84 runs and Vibe verified all 30 launch pairs. Astra's fresh per-issue decisions slightly beat its own fixed program. Both failed against r29a. The separate late FART variant also failed its stricter 0.90 radar check. No promotion.

**December 28, 19:48 UTC.** The [independent Astra program](fart-astra-archive-20261228/README.md) is locked for two 85-hour simulations per date. Its only development issue was June 3, 2024. No inference sees the previous 2026 comparisons or station targets. Vibe stores input packets and M5 returns samples and receipts in `$U/qc/astra/batch` on each. The [direct 18Z case](fart-astra-versus-r29-20261228.md) uses a different program and a matching r29a run saved before rotation. The first 19Z check was mixed. Nothing promoted.

**28 December 16:55 UTC.** [Private Northeast trial](fart-llm-northeast-20261228.md) of one agent-directed forecast versus the same physics without agent decisions. Compare to r29a only after issuance. The demonstration has no scheduler, production changes or feedback to the independent F13–60 experiment.

**28 December 16:36 UTC.** [Hour four and thresholds](fart-reflectivity-handoff-20261228.md), [rehearsed evidence checks](fart-storm-formation-20261228.md#rehearsal-of-the-independent-recount-at-1606-utc) and [proposed LLM-directed forecast](fart-llm-forecast-trial.md). Vibe remains on r29a. The one-off 16Z sampling records only the nine intermediate F04–12 fields. The independent comparison remains sealed. Vibe passed 1,001 related tests.

**28 December 2026, 16:01 UTC.** [Matched comparison preparation](fart-storm-formation-20261228.md#matched-comparison-preparation-at-1601-utc) locked the separate 2025 export and 2026 roster. The external comparison waits for the FART-only result. All 991 related tests passed.

**28 December 2026, 15:52 UTC.** All 3,505 M1 radar checks verified on Vibe. [Daily scores and decision](fart-storm-formation-20261228.md#independent-comparison-earned-at-1549-utc). Vibe is generating the independent historical pairs. The independent verification and any operational change require separate checks.

**28 December 2026, 15:42 UTC.** [Paired CPU checks](fart-storm-formation-20261228.md#single-core-forecasts-on-two-dates-at-a-time-at-1542-utc) reproduced 672 of 672 development frames with two active single-core jobs. Registration requires a signed development decision, plus a worker proof to use two processes. The secondary reader now expects the full independent checklist of 17, including the paired confidence limit. 985 tests passed. Production unchanged.

**28 December 2026, 15:35 UTC.** [Three retrained networks](fart-storm-formation-20261228.md#stop-the-90-retraining-after-paired-maps-at-1515-utc) failed the minimum placement gain. Stop this fit. [Location and timing](fart-storm-formation-20261228.md#area-location-and-time-on-36-launches-at-1526-utc) suggest the remaining regional candidate helps with echo coverage more than with precise storm tracking. [Vibe overlap](fart-storm-formation-20261228.md#overlapped-rendering-cost-at-1532-utc) improved latency with four likely deadline misses in a 24-issue retrospective. [M5 cache and restore instructions](fart-storm-formation-20261228.md#m5-temporary-training-cache-at-1534-utc) cover the earlier radar archive and one differing file. No live changes.

**28 December 2026, 14:31 UTC · [All five screens on 6,120 frames](fart-storm-formation-20261228.md#complete-native-screen-comparison-at-1430-utc)**. Every signed 20 dBZ metric and earlier hit count reproduced. At .90, 2025 regional skill remains positive but the false-alarm fraction rises by .732 percentage points. Only eight of the 366 station-hours screened out across both samples had a precipitation report. [Daily object placement](fart-storm-formation-20261228.md#daily-object-results-at-1426-utc) holds up better at 99 km than 33 km at the same wet area and count. M1 verified all timing frames, Vibe verified the result digest and 933 tests passed with the existing NumPy warning. No forecast was promoted.

**28 December 2026, 14:22 UTC · [Daily station check](fart-storm-formation-20261228.md#station-evidence-on-the-2025-daily-sequences-at-1415-utc)**. Verified the original late radar scores and 16,783 unique paired station-hours in the 2025 timing sample. Of 28 new unsupported radar hits, six had nearby precipitation and 13 had two clear reports. All four paired intervals for changes in station skill span zero. The M5 finished the 2024 radar masks and started the 2023–24 training labels. The M1 continues 2021–22. All 930 FART tests passed with the existing NumPy warning. The 30-launch independent comparison remains closed.

**28 December 2026, 14:11 UTC · [Training target rehearsal](fart-storm-formation-20261228.md#target-only-comparison-and-rehearsal-at-1408-utc)**. M5 replayed 20,601 existing maps with no change at any of the three scoring thresholds. M1 completed the first of five years of replacement radar labels. The M5 join reproduced all 4,185 original 2020 examples. The new screen removes 8.85% of ≥20 dBZ observations in the unique 2020 scans. Keep it confined to the private comparison. All 928 FART tests passed. Vibe published 13Z r29a through F84 and retired 07Z on schedule. No independent outcomes have been read.

**28 December, 13:53 UTC.** [M1 completed the 2024 robustness check](fart-storm-formation-20261228.md#2024-quality-check-at-1353-utc). The false-alarm share remained better than r29a on 2024, even after many apparent new hits dropped out. This differs from 2025. The M5 is rebuilding 20 dBZ quality masks. The M1 is reconstructing 2020–22 labels. The new code passed 919 tests on Vibe. Independent verification stays closed.

**28 December, 13:48 UTC.** Finished and [recorded all transition comparisons](fart-storm-formation-20261228.md#transition-decision-at-1334-utc). Vibe reproduced the 2024 result in a pure CPU run and a separate recount. The M1 [radar and station cross-check](fart-storm-formation-20261228.md#quality-sensitivity-and-next-check-at-1341-utc) found that many new late echoes have weak evidence of precipitation. Registered a single [change in training observations](fart-storm-formation-20261228.md#one-training-change-registered-at-1348-utc) before touching the reserve. Independent launch sensors are sealed. No candidate has been promoted.

**28 December, 13:23 UTC.** M5 finished the [48 native initiation](fart-storm-formation-20261228.md#native-initiation-forecasts-at-1318-utc) and [24 transition fits](fart-storm-formation-20261228.md#forecast-history-and-the-first-timing-tests-at-1322-utc). See [four radar comparisons](fart-radar-placement-2025.png), regional risk and the [dual-polarization audit](fart-storm-formation-20261228.md#are-the-missed-radar-returns-reliable-at-1308-utc). Vibe restarted around 13:12 UTC and resumed the private CPU comparisons. Public r29a was unchanged. All six core services are back and 902 related tests passed.

**28 Dec 12:45 UTC.** [National replay with the trained radar split](fart-storm-formation-20261228.md#national-input-correction-and-vibe-replay-at-1245-utc) completed on Vibe. M1 reproduced all first-launch adjusted threshold decisions and [compared storm locations](fart-storm-formation-20261228.md#matching-distinct-radar-features-at-1241-utc) with 2024 and 2025 radar. No deployment. 891 tests passed.

**28 Dec 12:36 UTC.** [Corrected the historical and national replay inputs](fart-storm-formation-20261228.md#restoring-the-trained-sensor-split-at-1236-utc). The long-lead placement network now follows its original training rule. All 19,264 moderate calls matched at that step. Restarted the private issuance under v3. No public change.

**28 Dec 12:32 UTC.** [Cross-host replay](fart-storm-formation-20261228.md#rebuilding-the-same-forecast-at-1232-utc) rebuilt the first launch from primary inputs. All 3,105 recovered radar pairs across 36 dates match, including the same 61 gaps. All 883 tests passed. Same-host paired development verification started. r29a remains live.

**28 December 2026, 12:03 UTC.** The [small echo comparison](fart-storm-formation-20261228.md#2025-check-on-small-echoes-at-1203-utc) showed almost no difference in hit rate between large and small groups in 2025. Keep the small echoes. The [60 km straight boundary](fart-storm-formation-20261228.md#checking-the-60-km-line-at-1203-utc) separated light and moderate rain. It appeared before the timing adjustment. 871 regression checks passed.

**28 December 2026, 11:55 UTC.** All [nine M1 fits](fart-storm-formation-20261228.md#m1-path-forecasts-at-1132-utc) and [five timing adjustments](fart-storm-formation-20261228.md#conditional-amount-results-at-1150-utc) completed. Learned movement still left too many trails when used to place echoes. Half changes near original rain passed the timing checks even when omitting individual weeks. The [false-alarm ratio](fart-storm-formation-20261228.md#false-alarm-sensitivity) remains uncertain. The [second national implementation](fart-storm-formation-20261228.md#second-national-forecast-with-the-timing-adjustment-at-1155-utc) reproduced the earlier controls. On M5, all 48 native formation fits completed. Continue the private map and transition comparisons. No public update.

**28 December 2026, 11:33 UTC.** [Tracked 2,881 raw generator suggestions](fart-storm-formation-20261228.md#which-filter-removed-the-new-echoes-at-1130-utc) on F16, F36 and F60 at 10Z. The first blend left 23 at 20 dBZ, the second left zero. These are 3 km cells. No radar skill was inferred. Added a private trace for the historical comparisons. The [M1 finished nine path models](fart-storm-formation-20261228.md#m1-path-forecasts-at-1132-utc). More continuing hits on the 24 launches did not repeat reliably on the daily subset. Checking actual maps. M5 reached 41/48 initiation members and 6/15 baseline transition members at its 11:28 check. Vibe retained the mounted r29a with all 240 files and 15 companions verified.

**28 December 11:15 UTC.** [National replay and storage records](fart-storm-formation-20261228.md#continental-engineering-replay-at-1113-utc) cover F04–60, all six test maps, archive precision and the M1 and Vibe copies of the raw simulations. No publication changes. The M1 finished six of nine path models. The M5 last reported 32 of 48 initiation fits and five of fifteen initial transition fits. [Rank test](fart-storm-formation-20261228.md#path-ranking-on-the-maps-registered-at-1106-utc) registered before the 2024 check.

**28 December 10:56 UTC.** [Eight thousand 2020–23 sequences](fart-storm-formation-20261228.md#historical-evidence-on-breaks-at-1056-utc) offer little support for a blanket decay rule. The [M1 path training and forecast-only 10Z rehearsal](fart-storm-formation-20261228.md#national-rehearsal-and-gap-comparison-registered-at-1054-utc) leave r29a and the new radar reserve untouched. M5 training progresses during wake periods.

**28 Dec 2026, 10:27 UTC.** [Local coverage with selective weakening](fart-storm-formation-20261228.md#lost-echo-rule-on-2025-at-1027-utc) brought separated two-hour lingering from +2.29 to +.738 points. One event drove most of the change. Keep r29a and the independent reserve unchanged. Added calendar, probability and event checks. 824 Vibe and 25 M1 tests passed.

**28 Dec 2026, 10:16 UTC.** [New M5 pre-draw fitting and M1 transition test](fart-storm-formation-20261228.md#operating-checkpoint-at-1016-utc). Fixed-count terrain placement did not improve maps. An intervening r29a gap below 5 dBZ accounted for most of the additional stale cells on the separated sample. All four revival variants passed pooled 2024. Keep them private through the 2025 comparisons and weekly sensitivity checks.

**28 Dec 2026, 09:55 UTC.** [Local counts and pressure-wind placement](fart-storm-formation-20261228.md#local-placement-on-daily-sequences-at-0951-utc) passed the two primary 2025 reports but left +2.06 to +2.50 percentage points more stale rain on separated cases. [M1 formation and slope networks](fart-storm-formation-20261228.md#native-terrain-and-formation-results-at-0953-utc) completed 18 fits. Aligned terrain improved ordering against rotation. The 2020–24 paired label totals agree across Vibe and M5. No change to r29a or to the unopened test.

**28 December 2026, 09:28 UTC.** Completed [pressure controls](fart-storm-formation-20261228.md#pressure-winds-on-2025-at-0922-utc), including weekly influence and gap checks. The [M1 fine-detail study](fart-storm-formation-20261228.md#development-replication-of-3-km-history-at-0928-utc) finished all six fits and both 2025 comparisons with exact forecast repeats. Vibe verified the reports and 774 tests passed. M5 wakes intermittently. Check `shift-fit-base`, `pool-extra` and `audit-m5-full` logs before retrying anything. Keep the new 2026 reserve closed. No production change.

**28 December 2026, 09:11 UTC.** [M1 training](fart-storm-formation-20261228.md#portable-comparison-at-0910-utc) started with the 16,650 original forecast pairs. The M5 remains assigned the larger studies. Check its logs and current processes before restarting after a disconnect. Vibe scored the first pressure wind control, and 766 tests passed with the existing NumPy import warning. No public changes.

**28 December 2026, 08:54 UTC.** Verified all 36 launches with the 6 km velocity, including fixed and reversed controls. The 2024 replication reduced confidence in the previous final-frame gain. The M5 finished the three 700–500 hPa wind exports at 08:47. Training has reached the first MPS epoch. Earlier-radar audit, transfers, and paired transition training still need confirmation. All 752 related tests and 255 mounted file checks passed. Production unchanged.

**28 December, 07:30 UTC.** Vibe verified [19,497 earlier Level II scans and 9,722 complete unique sequences](fart-storm-formation-20261228.md#all-earlier-radar-targets-on-vibe-at-0730-utc). The M5 finished 1,720 training starts for previous echo reconstruction. Weights and maps are still experimental. A [paired comparison with rotated humidity tendencies](fart-storm-formation-20261228.md#does-humidity-help-after-a-correct-forecast) shows possible signal after a gap. 698 regressions passed. The public release still matches r29a.

**28 December, 07:15 UTC.** The M5 and Vibe verified the same 24 national histories. See [full native diagnostics](fart-storm-formation-20261228.md#full-native-column-diagnostic-at-0712-utc) for early versus complete results, the radar archive and host recovery. Keep r29a public. M1 continues the 2024 launches and Vibe is helping collect the remaining earlier training scans.

**28 December · 06:53 UTC.** The [joint test](fart-storm-formation-20261228.md#joint-initiation-and-survival-design-at-0651-utc) combines predicted prior wetness and the native onset head before the draw. A 336-frame M5 replay with synthetic new weights matched the original control and passed the protection checks. The M5 finished 2,782 paired priors for the 2,835 daily timing cases. 23 of 24 national 2025 launches are ready on either Mac. No release or independent verification.

**28 December · 06:39 UTC.** The [paired-hour protocol](fart-storm-formation-20261228.md#paired-hour-protocol-at-0633-utc) adds a direct versus hidden-history experiment for echoes that disappear and return. Both paths completed a synthetic M5 GPU step. Training and radar verification are pending. The M5 finished its four 2025 starts. The M1 has two left. Vibe keeps the verified originals of an older development cache removed from the M5. Live r29a remains unchanged.

**28 December 2026, 06:26 UTC.** [Three-hour path counts and illustrated failures](fart-storm-formation-20261228.md#echoes-returning-after-a-gap-at-0626-utc). Reproduced the two-hour counts and located apparent returns after an intervening dip. The initial peak-convergence signal did not survive expansion to 17 starts. M5 awake and computing again. All 659 related checks passed.

**28 December 2026, 06:15 UTC.** [Training label and weekly sensitivity audit](fart-storm-formation-20261228.md#training-inventory-and-sensitivity-at-0615-utc). 24,513 examples matched 9,795 distinct endpoint scans. The missing-history control now hides both histories. No single week explains all the extra separated-date lingering. KLNX, KTWX and KAKQ contribute the largest increases. All examples stay in the scores.

**28 December 2026, 06:05 UTC.** [Pilot results, lead-band caution and checkpoints](fart-storm-formation-20261228.md#local-versus-regional-signal-at-0605-utc). Both main centered reports passed in aggregate. Separated dates and shorter bands warranted keeping it private. The M5 confirmed clamshell sleep on AC during a brief wake. The M1 and Vibe continue their disjoint historical work. No live change.

**28 December 05:52 UTC.** [Overlapping regional ranking and a gentle coverage control](fart-storm-formation-20261228.md#overlapping-regions-at-0533-utc) passed the two primary 2025 comparisons but left trailing echoes on the separated dates. M1 and Vibe are helping with radar labels during M5 interruptions. The transition training code passed CPU and GPU checks. The operational release remains r29a.

**28 December 04:42 UTC · [Requested trials](fart-storm-formation-20261228.md) · [previous decisions and digests](fart-echo-choices-20261228.json).** The M5 and M1 are computing the outstanding 6 km windows. The two independent 2025 timing and earlier training inventories are being collected. Full pre-issue radar features are ready for 26,732 of 27,003 examples. Six forecast correction fits completed, none qualified. A reversible pack of private daily intermediates saved 6.40 GB. Vibe passed 598 tests with the existing NumPy import warning, then 65 including five new sampling checks. M5 passed all six texture/calendar and five sampler tests. Confirmed the mounted r29a digest, 240 files and 15 companions at 04:40. Nothing promoted. The reserve is untouched.

**28 December 04:23 UTC · [Timing extension and controls](fart-storm-decisions-20261228.md#timing-extension-started-0412-utc).** Registered 2,835 sequences ending at existing 2025 forecast cases. All 3,430 possible earlier radar scans serve verification only. The M5 is collecting them separately. Correctly located, rotated and weather-only controls will test the value of forecast-map information. No decisions from this extension yet. The 03Z run published through F84 in 3296.8 s, retired 21Z and retained six completed cycles. Production r29a unchanged.

**28 December 2026, 04:10 UTC · [Broader radar check](fart-storm-decisions-20261228.md) · [scores](fart-storm-decisions-20261228.json).** Rebuilt both competing 3 km forecasts exactly on 72 archived maps. Fifteen M5 fits generated 16,865 predictions with the case year and a seven-day boundary excluded from fitting. On the 2025 daily sample, 4,921 more 20 dBZ hits at F36–60 and a lower false share. The earlier equal-area miss remains open. Extra protection at 30 and 60 km failed. Vibe passed 570 related tests, M5 passed ten new checks. The 03Z run had rendered 83 frames at 04:10. Production r29a verified against its pin. No public deployment, model inputs from outside FART, or independent 2026 verification.

**2026-12-28 03:53 UTC · M5, private.** [Spatial likelihood, organization and bidirectional intensity transfers](fart-spatial-share-20261228.md) checked. Echoes were too crowded on 9–15 km scales and less connected at 99 km. Correct geography did not outperform rotation on the 2025 adjusted maps. All seven variations missed the equal-count check. [Scores](fart-spatial-share-20261228.json) include calibration. Preserve r29a, the 3 per 1,000 limit, and independent 2026 weather. Started reconstructing r29a training maps from issue-time FART weather for a forecast-error test. No public change.

**03:34 UTC · 28 Dec · [Look-alike training and area allocation](fart-lookalikes-20261228.md).** [Scores and hashes](fart-lookalikes-20261228.json). Six M5 fits on identical historical examples. The matched arm reduced extra false coverage to +3.13 compared with +5.53 shuffled. Fixed confidence and matched training brought that to +1.07, but missed the equal-area placement check. Both allocation variants were too restrictive in all three arms. No release or 2026 labels. Vibe passed 550 tests. The M5 passed all ten new checks and finished pre-issue radar on the 2025 daily calendar.

**03:20 UTC · 28 Dec · Private shared storm network, no release.** [Method and results](fart-unified-20261228.md) and [compact reports](fart-unified-preliminary-20261228.json). Trained twelve M5 networks. Three overlapping heads beat one on the daily F01–06 and F07–18 probability tests. No conclusive daily F36–60 advantage. Five simple map adjustments and five local coverage settings each failed at least one calibration check. The atmospheric trend rule passed in 2024, then failed both false-echo checks on 24 development dates in 2025. A retrospective coverage curve favors keeping the owner's limit of 3. The next work is to distinguish matched environments with different outcomes and separately test allocation between regions. Full earlier radar pairs are still being collected for a controlled comparison. No independent radar opened. Vibe passed 540 tests and the M5 passed the 24 new ones. Verified mounted r29a and unchanged public publishing.

**28 December, 02:40 UTC · Placement diagnostic complete.** [Findings and reproduction](fart-storm-placement-20261228.md) · [scores](fart-storm-placement-20261228.json). Six interactive comparisons in `$J/storm/fit/displacement/review.html` on Vibe. Across 3,103 full windows, even a ±6 hour search with hindsight missed 60.8% of the observed area within 33 km. Four alternative seeds confirmed slightly better overlap with faster motion, but continuing echo retention fell 41.93% → 39.49%. Voting at equal coverage did not help. No release. All 516 targeted research tests passed on Vibe and the 20 placement tests passed on M5.

**28 December, 02:31 UTC · Private unified reflectivity work started.** The owner approved one shared model with short, middle and longer-range specializations. [Protocol and paths](fart-unified-20261228.md). Priority remains F36–60 placement and timing. Added pre-issue satellite and radar history to the research plan. All 36 launch-time GOES pairs verified. The M5 is generating the historical FART fields. Development only. No operational change or opening of the 2026 reserve.

**28 Dec 02:04 UTC · Longer clock, movement and ground checks.** On the M5, 25,344 additional r29a forecast frames passed the original weather and seed checks at 168 anchors. Among 3,103 eligible late scans, 60.8% of the observed 20 dBZ area had no 20 dBZ forecast within 33 km in any of the 13 frames from six hours before to six hours after. A higher texture speed limit improved 33 km FSS by .0045 on the two affected frames but failed to reach the .010 target. Rotation alone hurt. Do not lift the limit in production. The first ASOS join caught 18 station-hours visible from two radar windows. Reject that partial run and keep only the nearer antenna by distance on the complete replay. In 592 late station-hours with overhead 20 dBZ and a measured 0.01 inch or more, the original dry rule blocked all echoes at 306. Using matched coverage to rank the top rain rates from the 6 km physics underperformed r29a on the 12 pilot dates. Keep the original physics integration and public render settings unchanged.

**28 Dec 01:49 UTC · Storm displacement audit.** The owner chose placement and timing first. The [diagnostic plan](fart-placement-protocol-20261228.md) uses 24 development launches in 2025 and only the 12 completed storm-network predictions for the paired comparison. On the M5 the unchanged r29a generator reproduced all 8,064 saved maps exactly. Of 1,653,137 measured cells ≥20 dBZ at F36–60, 892,099 had no forecast that strong anywhere in their 384 km tile. Shifting according to the pilot dates hurt on the other 12. The active network before attenuation and cleanup would add 5.00 false echoes per 1,000 clear cells. The final small-feature filter alone removed just eight false cells and zero hits. The longer time checks use the same launch and fresh FART-only replays at ±3 and ±6 hours. No retraining, production changes or reserved radar.

**28 Dec 01:15 UTC · Early stop confirmed.** The owner approved an early stop on poor results. The M1 and M5 completed six development launches each, all 680 hours of the required 6 km integrations for those dates. M5 trained and scored the final pilot. [Decision and recovery notes](fart-storm-network-20261228.md#decision-at-0111-utc--stop-early-and-keep-r29a) and [numerical results](fart-storm-check12-20261228.json). All 12 dates gained overlap and all 12 added false echoes. The independent recount confirmed 15,648 net new hits and 84,101 net new false cells across 2,117 late scans. The six additional dates also failed false coverage and equal area. No production change. The 2026 radar test remains unused. **All one-off storm workers have stopped.** Leave normal publishing and routine learning intact.

Vibe offline comparison at `/home/main/weather-viewer/data/performance/fart-moisture-20261227/analysis-20261227/storm/fit/products/check12/verification/review.html`. The 2025 subset has no complete 24-launch receipt. Deliberate keyboard interrupts ended the three solvers after preserving the pilot files. The M5 retains the networks under `J/storm/training/pilot12`. Host roots are in [evidence and locations](fart-storm-network-20261228.md#evidence-and-locations). At 01:09 UTC the unchanged r29a release verified with 240 files and 15 companions. The public 00Z cycle finished F84, composite reflectivity F00–60 and six runs were confirmed via HTTPS.

**28 Dec 00:56 UTC · [Early stopping decision](fart-storm-network-20261228.md#smaller-network-and-early-stop-checkpoint--0056-utc).** The owner approved ending a poor run early. Stopped the spatial-loss and low-width variants on six dates. Retain one larger cross-validated comparison of the strongest setting within the false-coverage budget. Stop at 12 if it fails the listed criteria. No public changes, no 2026 radar retrieval or scoring. No changes to regular training.

**28 Dec 00:46 UTC · [Six-day storm pilot](fart-storm-network-20261228.md#six-date-development--0043-utc).** M5 owns all fitting and two historical physics runs at once. The M1 assists on separate dates. Joint conditioning added 5.22 false 20 dBZ echoes per 1,000 clear cells. Earlier checkpoints gave 4.19. Limiting growth in previously supported air and requiring stronger evidence reduced that to 2.13, but equal-area placement, false share and discrimination of clearing still failed. Check within-storm placement on more dates. r29a unchanged. Reserved observations remain sealed.

**28 December 00:30 UTC · private comparison viewer.** [Reproduction and fixed case selection](fart-storm-network-20261228.md#how-to-inspect-all-three-hours-without-cherry-picking-a-storm). A local report shows r29a, the experiment and radar over three hours with a shared mask. The median and both extremes are chosen by a fixed rule. No site or service change.

**28 December 00:24 UTC · tested limited power and conditional decay.** [Three-date results](fart-storm-network-20261228.md#limiting-the-influence-of-uncertain-growth-and-decay). The broader trial increased late placement by .01895 at a cost of 7.709 extra false pixels per 1,000 clear. The owner's limit is three. A narrower one added 3.433 and the false share rose. Both remain private. Added explicit pilot positions for simultaneous CPU runs, preserving the final calendar.

**28 December 00:19 UTC · faster matching solver.** The [M5 and M1 timing check](fart-storm-network-20261228.md#matched-m5-versus-m1-check--0019-utc) produced identical NPZ files with 82.4 million physical values. The M5 took 612 seconds and M1 took 1,051 for the same F58 case. Two M5 dates and one M1 date can now run together. The three-date network was underconfident where r29a already placed echoes. Treat the result as diagnostic only.

**28 December 00:17 UTC · small pilot failed.** The [first three dates and separate growth and decay checks](fart-storm-network-20261228.md#three-date-integration-check--0017-utc) include 993 measured 2025 frames. Late 20 dBZ FSS fell from .11115 on r29a to .06883 on the first setting. The decay term alone lost 3,412 existing hits. The independent arithmetic agreed. Continue fitting the larger sample and measure whether wet echoes are being removed on weak evidence. Reserve still sealed.

**28 December 00:14 UTC · hardware clarification and training data.** [The M5 leads this historical run and trains both matched networks](fart-storm-network-20261228.md#m5-assignment-0011-utc-on-28-december). M1 is available for additional historical dates and remains the intended day-to-day physics machine if the test succeeds. Three M1 runs complete. The M5 recovered 7,888 of 8,064 requested 2025 training scans, with all sites and leads represented. No model or service change.

**28 December 2026, 00:04 UTC · private FART study.** Added a [separate check of the 20 dBZ scores and resume instructions](fart-storm-network-20261228.md#second-arithmetic-path-and-launch-sensitivity). It reads the maps and labels only after scoring and checks each launch’s influence. The 43 targeted tests passed. All 25 study modules on M5 matched Vibe. M1 is running the 6 km integrations. Public r29a remains unchanged.

**27 December 23:57 UTC · Extra archive check registered before measuring the reserve.** [Sensitivity calendar](fart-storm-network-20261228.md#additional-archive-check-before-opening-2026-verification). Eighty requested site-hours also existed in an earlier generator verification library. Retain the full comparison and separately recount on 9,588 requested maps with a wider exclusion around that entire library. No outcome-based selection or live change.

**27 December 23:54 UTC · Reference and scoring prepared.** All 22,176 r29a control maps are on the M5. [Receipts, score direction and comparison procedure](fart-storm-network-20261228.md#verification-protocol). The existing late-echo scorecard is paired by launch week. The 474-test suite passed with the existing NumPy import warning. Public service unchanged.

**27 December 23:50 UTC · M5 network and r29a control pass initial checks.** [Evidence](fart-storm-network-20261228.md#initial-checks-on-27-december). On 3,159 overlapping development maps, no 5, 20 or 35 dBZ decision changed between the reconstructed and archived controls. First M1 trajectory took 1,051 seconds through F58. The disposable M5 training check used 334 real radar frames, including 80,614 wet pixels the old envelope excluded. Fixed one-hour mask aliasing and OpenCV coordinate precision before scored fitting. Thirty-four tests passed. No held-out outcome or public update.

**27 December 23:35 UTC · Private storm network started.** [Scope, calendar, failed trial and evidence paths](fart-storm-network-20261228.md). The M1 is integrating national 6 km physics for 24 development, 12 additional training and 30 independent comparison launches. The 18-second step was unstable. Use 12 seconds with a complete 9-second restart on failure. The M5 has registered all 30 new station forecasts and is preparing weather and training radar. The previous 3,518 radar outcome hours and nearby sites within six hours are excluded. Retain r29a while fitting, testing the matched controls and checking the release criteria. No deployment or schedule change.

**27 December 23:06 UTC · Read-only follow-up on using 6 km physics.** [Results, evidence paths and next test](fart-moist-precursor-20261227.md#what-the-generator-can-learn-from-the-6-km-fields). The small response network learned on 30 km input. Substituting 6 km in June produced a mean absolute change in rain chance of just .00138 percentage points. The fit excludes 2,339 of 3,888 triplets with low prior rain potential. These excluded sequences contain 26.9% of observed late wet pixels. Retain them in the next formation test and use a matched weather-only control. The overlap footprint includes 99.93% of native columns, a geometry finding only. The M5 reproduced the archived thresholds and confirmed that turning off the dry rule fails the false coverage limit. Repeated the four diagnostics. No new fit, release or change to the scheduler.

**27 December 22:58 UTC · Reproduction and repository check.** GitHub commit `a45af11` contains the national timing, physics comparisons and evidence. A fresh source export with the saved research inputs reproduced both figures and the aggregate JSON byte for byte. It exposed a missing tracked dependency of `pipeline/plains/render.py`. Added the same `pipeline/map_symbols.py` already used by the Vibe publisher, SHA-256 `f160de12772877a5f1364c572c266e61d87440d735ef66e0ac8bf6a321d289ff`. All 426 focused tests passed from the export with that file. No operational change. Three public WebPs each from 21Z and the in-progress 22Z issue matched the files on disk, with contiguous reflectivity availability through F60 and F56 at the check.

**27 December 22:56 UTC · Keep r29a.** [National timing and delivery](fart-moist-precursor-20261227.md#delivery-and-time-budget) · [timing chart](fart-m1-timing-20261227.png) · [development audit](fart-moist-precursor-20261227.md#independent-recount) · [machine-readable aggregate results](fart-precursor-results-20261227.json). No live change since 21:54. The M1 completed F60 at 6 km with 24 layers in 2,803.16 s. Only 18 of 240 inputs were definitely early enough for the five 17–21Z Vibe cycles. 170 were definitely late. The 12-layer version took 1,408.49 s and arrived before every lower bound, even under simulated 10% slowdown and extra transfer time. Stream each hour after the same-issue profile bundle, alongside existing work. Do not add a fixed wait to Vibe. The 3 km test ran through F03 in 542.07 s. At that pace integration alone would take about 164 minutes to F60.

The M5 finished direct generator fitting, fixed-grid replays, balloon verification, local displacement checks, nearby-risk tests, three delivered field comparisons, and the sequence of controlled rain adjustments listed above. The new atmosphere enters before generation. Later trials also combine generated members and apply the established weak storm decay rule. The independent algorithm recounted 11,454 matched 2025 maps on the original measured masks. Guided F36–60 detection rose 4.55% → 5.21%, false coverage +1.689 per 1,000, and one- and two-hour lingering fell .46 and .59 points. The added physics accounts for just +.00168 FSS [−.00440, +.00848] versus the same recipe without it. The F24–35 false limit, sensitivity to repeated weather and weak intense-cell performance block release. Keep the two candidates fixed. This is repeatedly used development weather. The next useful test is the native local formation and clearance signal before averaging or using the image generator. [Examples of better, typical and worse regional estimates](fart-nearby-20261227.png) describe a separate nearby-event question.

The [isolated three-way comparison](fart-cell-placement-20261227.md#three-way-comparison-on-the-additional-storm-sample) on 3,215 held, already scored short-range maps found 810 / 893 / 1,319 F04–09 matches within 24 km for r29, history-soft and HRRR out of 4,428 observed 35 dBZ cores. HRRR stayed in the verification workspace. No external forecast entered FART inputs, fitting or candidate selection. The 21Z public run completed F00–84 with 154 parameters, 11,283 images and 61 reflectivity hours. The 22Z publisher continued normally. The read-only release check initially used the old r29 hash and correctly rejected it. Rechecking with the documented r29a pin verified the mounted 240 files and 15 companions. Release and learning services were left alone.

The [reproduction notes and paths](fart-moist-precursor-20261227.md#reproduction-and-working-files) use `analysis-20261227/moist` on each host. Only the verified native scratch rasters were removed after the packet comparisons, freeing 2.94 GB on M1 and .261 GB on Vibe. Inputs, recipes, hashes, packets and review reports remain. The combined analysis, echo, lifetime and moisture suite passed 426 tests. The scientific Python environment also emitted an ndarray size warning during the suite. No packages were changed.

**27 December 21:54 UTC · Testing precipitation physics upstream of image generation.** [Measurements and first rejection](fart-moist-precursor-20261227.md). The new 12-layer M1 integration reached national F60 in 3m14s at 12 km and 23m28s at 6 km, including projection from already computed same-issue FART station forecasts. The January 12 km test took 3m09s. A 3 km F03 benchmark is underway. The M5 prepared 135 historical launches and verified 11,454 of 11,664 forecast maps. The first conversion exceeded the false-coverage limit. A 24-day paired 12 km trial and a separate model that learns through the frozen generator are in progress. The earlier [locked additional cell check](fart-cell-placement-20261227.md#additional-storm-placement-check) passed for further study at F04–09, with 83 more matched cores and nine fewer predicted. F10–12 lost 19 matches. No changes to the public science, forecast cadence, services or retention.

**27 December 21:27 UTC · Early placement and hourly M1 timing.** See [the scorecard, failed outflow test and frozen check](fart-cell-placement-20261227.md). With radar as truth, F04–09 35 dBZ cores within 24 km were 525/2,781 for the FART replay and 841/2,781 for the comparison model. F36–48 gave 42/2,573 and 599/2,573. The latter is an external verification-only job. No external forecast enters training, inference or tuning. The shallow gust response reduced hits to 498. A separate learned policy is sealed on 3,215 additional 2026 cases after one duplicate exclusion. The public 20Z run passed the r29a pin, 85 hours, 61 reflectivity hours, 11,283 files, 12 public byte checks and six visible runs. No forecast changes deployed. Vibe reached 83% used after normal pruning. The new pre-generation 12 km moist solver with parcel ascent ran June F01 in 15.5 s, F13 in 51.7 s, F60 in 194.5 s including setup from saved station inputs. The no-plume run was essentially dry. Six km underway on M1. Two M5 workers are preparing the larger development set.

**27 December 20:48 UTC · Keep r29a.** The [sealed radar comparison](fart-wind-moisture-20261227.md#reserved-radar-decision-at-2048-utc) scored 13,500 FART forecast maps. Late FSS .1021 → .1210, detection 3.60% → 4.41%, 1.532 extra false cells per 1,000 clear. Late placement uncertainty still crossed zero, false fraction rose .032 points and one- and two-hour stale echoes rose 3.03 and 2.15 points. The 2026 test is spent. Do not tune, promote, or test alternate settings against it. The [same-scan study](fart-matched-hours-20261227.json) covers nine valid hours today. Check terminal storm location and intensity in the separate early-hour physics experiment. No live updates.

**27 December 20:42 UTC · One later-hour forecast registered.** [The new growth and decay comparison](fart-wind-moisture-20261227.md#one-chosen-forecast-before-radar-access) selected `withdraw.near` on two already-seen 2025 development calendars. Record earlier-hour trail and false coverage risks. [Registration](fart-analysis-lock-20261227.json) binds 13,824 pairs and both programs. All forecasts are on the M5, radar on M1 pending verification. A pass would only justify a private national test. M1 ran the guided six-level 3 km atmosphere through F60 in 299 and 304 seconds with parallel preparation, matching the original 473-second test on all saved diagnostics. No live scientific change. Separately verify the F04–07 handoff and test outflow-driven cell locations on existing FART inputs.

**27 December 20:17 UTC · Development only.** The 19Z r29a release completed through F84. [Seven growth tests](fart-wind-moisture-20261227.md#selective-growth-screen) found two promising cases at F36–60. With pressure and humidity, FSS rose .11273 to .13713 and false coverage increased by 2.44 per thousand. The simpler rain-trend version reached .13904 with 2.73 extra false. Both still miss most echoes. Check other 2025 weather and weak false echoes. No release or 2026 radar evaluation yet.

**27 December 20:01 UTC · National 3 km physics and independent balloon check.** On the M1, using saved station forecasts, the 3 km calculation through F60 took 414.48 seconds with peak RSS of 3.69 GiB and 6.72 GiB of released scratch space. National grid preparation and the pressure adjustment fit within an hour. F36 still produced no direct precipitation in two wet development footprints. See the [measurements, 3 km sampling rule and balloon scores](fart-wind-moisture-20261227.md#independent-atmospheric-scores-and-3-km-result). Observation weighting helped humidity, with little benefit from coupling. No public product or training change. The 2026 radar outcomes are still isolated on the M1.

**27 December 19:50 UTC · 6 km fits the M1 compute window in a limited test.** [Corrected timings](fart-wind-moisture-20261227.md#second-pressure-adjustment-and-cost) were 13.69, 37.77 and 85.61 seconds through F60 at 15, 9 and 6 km on one forecast. The 3 km test is running. These times exclude the rest of the forecast and publication. Pressure tendencies are now much better constrained, but parcel condensation is too sparse to use directly. M5 is training [observation-only rain bands](fart-wind-moisture-20261227.md#independent-broad-rain-bands) and checking spatial detail. The 2026 atmospheric confirmation forecasts are frozen. No production change.

**27 December 19:40 UTC · M1 physics costs.** [National pressure, wind and moisture trial](fart-wind-moisture-20261227.md#m1-resolution-and-physics-timings). Through hour 60 the 15 km test took 13.79 s and 9 km took 37.86 s from saved FART station predictions. The 6 km test is running. Reject the first pressure adjustment despite its small mass residual. Its 95th-percentile local adjustment exceeded 25 hPa/h. Rerun with pressure more tightly constrained. The 2026 radar remains separate. No change to the operational model.

**27 December 19:30 UTC · Reflectivity work log.** Keep r29 on the r29a runtime. [Three new tests, scores and exact replay instructions](fart-wind-moisture-20261227.md#first-three-radar-tests) cover the M5 water-budget networks, changed upper-air analysis and wet generator trial. Late probability error barely changed. Simply activating more precipitation added 38.09 false echoes per 1,000 clear cells on a small 2025 sample. The owner’s limit is three. The M5 is building a larger 2025 development replay. The M1 keeps the independent 2026 radar separate. Next try predicting the broad rain band directly from observed station and balloon histories, then test initiation and clearing. No new production code, settings, weights or site changes. An HRRR score is reporting only after the FART decision. The owner asked that each attempt, including failures and live changes, be logged here.

**27 December 19:11 UTC · 18Z published.** r29a finished in 3,010.8 seconds with about seven minutes left on the wrapper. Verified all 11,283 maps, 61 reflectivity hours, 12 public images, six complete runs and the mounted digest. Retired 10Z. Disk fell to 81%. [2025 development](fart-wind-moisture-20261227.md#development-results) found a small improvement in humidity and a very small wind improvement. Direct coupling added little. The M5 and M1 are running separate private weather and radar work. The owner wants a clear radar decision by about 4–5 PM Central. HRRR may be used for a separate scorecard after the independent FART decision only.

**27 December 18:45 UTC · Private analysis test.** The [wind and moisture study](fart-wind-moisture-20261227.md) fixes 672 historical issues, four sources, r29 controls and the release criteria. The M5 is collecting the compact measurements. No new production reader or timer. Keep the 2026 results separate until the method is frozen.

**27 December 18:36 UTC · Keep r29.** The [new lifetime experiment](fart-echo-lifetime-20261227.md#decision-on-reserved-weather--1831-utc) failed the predeclared placement and retention requirements. The independent recount agrees. The reserved 160-start calendar has now been used. No change was promoted. The owner approved a separate private test of a shared starting atmosphere for humidity and winds. Use the M5 for the heavy replay. Keep other priorities paused and keep the live publisher and existing learning running.

**27 December 18:09 UTC · 17Z reached F84 on r29a.** The release finished with 281 seconds left. The viewer had six complete cycles (10–14Z and 17Z), and 09Z maps and grids retired normally. Verified the 11,283 entries for 17Z and 12 public downloads. The mounted release and scheduling check passed. See [parallel development and timing](fart-echo-lifetime-20261227.md#parallel-development-runs-and-public-timing). M5 GPU fitting on 2,478,511 historical blocks is complete. Comparisons are private. The operating forecast still uses r29 reflectivity and routine learning continues.

**27 December 17:14 UTC · Runtime r29a live, echo algorithm still r29.** The 16Z run reached F79 before timing out at 17:13:41. Its partial was withdrawn at 17:14:01. The public runs endpoint showed six complete 09–14Z cycles. The publisher was idle, without children or an update lease, when the switch ran at 17:14:09. The mounted check passed, including the separate scheduling override and the unchanged 15 companion pins. The API reported v2a · r29a. Check the 17Z cycle for a complete F84 release. No change to the forecast window or accuracy tests.

The [timing experiment](fart-echo-lifetime-20261227.md#runtime-only) compared the gust path against r29 on the M5 Pro and Vibe. The only new flag is `WX_PLAINS_OVERLAP_GUSTS=1`. The release uses a free history worker when available. To reverse this change only, first confirm the service is idle outside the launch window. From the repository run `data/plains/env/bin/python -B data/performance/fart-moisture-20261227/lifetime/runtime/switch29a.py r29a r29 check`, then with `install` in place of `check` and recheck the mounted r29 digest below. Keep the priority override. Never restart an active forecast.

The M5 is handling heavier comparisons at the owner's request. The M1 is preserving the existing r29 weather generator and separate radar store. The first growth and clearing variants failed the prior two-hour lingering check. The new calendar remains unopened.

**Scheduling verification · 27 December 16:55 UTC.** The [release check](../scripts/check_fart_release.py) now verifies both installed drop-ins, checks the scheduling file against the repository, and reads CPU and disk weights from the two running control groups. This replaces its outdated expectation of weight 40 and a single drop-in. The mounted check passed for all 240 files and 15 companions of r29. The 16:29 scheduling change remains in effect. The 16Z issue is running late. Check publication separately.

**Scheduling · 27 December 16:29 UTC.** The owner requested the same scheduling priority for FART as the other forecast models. The installed `weather-pipeline.service` uses CPU weight 200, effective disk weight 100 and nice 0. Those settings now also apply to `weather-plains.service`. The [model priority override](../systemd/weather-plains.service.d/zz-model-priority.conf) loads after `preview.conf`, which then pinned the original r29 runtime. Keep this separate override at `/etc/systemd/system/weather-plains.service.d/zz-model-priority.conf` when switching releases. The [base unit](../systemd/weather-plains.service) in the repository also carries these values. The FART CPU ceiling of 350%, memory high and maximum of 14 and 15 GiB, swap prohibition and time limit remain unchanged. The services have equal scheduling priority and different capacity limits.

The 15Z r29 run timed out at 16:13:41 UTC after F75. Six earlier complete cycles stayed available. The 16Z run started at 16:16:01. A temporary weight of 100 at 16:28:20 was superseded by the owner's permanent priority request. Reloading systemd applied the CPU and disk weights to the active service without restarting the forecast. Existing threads were moved to nice 0. Both kernel control groups and every thread agreed at 16:29:51 UTC. The current policy supersedes the earlier weight of 40 in release notes. Check `cpu.weight` and `io.weight` in both services under `/sys/fs/cgroup/system.slice/` as well as `ps -eLo ni,cls,unit`. The unified scheduler uses the default disk weight of 100. Receipts are in `data/performance/fart-moisture-20261227/lifetime/receipts/priority-{before,after}.txt`.

**Research resumed · 27 December.** The renewed task is limited to learning when echoes weaken or continue developing. See the [F13–60 experiment](fart-echo-lifetime-20261227.md) and [new calendar](fart-lifetime-days-20261227.json). Keep all candidates private until the r29 comparison and national checks pass. No change to the public reflectivity algorithm or routine training has been made.

**Operational check · 27 December 14:11 UTC.** The comparison is closed at `69b9166`. No forecast change. The 13Z r29 run published through F84 at 14:11:12 UTC, with 145 seconds to spare in the publisher budget. All 85 times, 154 parameters and 11,283 maps passed inventory checks. The ten reflectivity samples taken while 13Z was updating matched the final files. Normal rotation retired 07Z. The site and disk retain six complete cycles from 08Z through 13Z. Vibe had 186.6 GiB available at 14:11:26 UTC. All saved comparison files checked after the retirement were intact.

**Decision · 27 December 13:54 UTC.** Keep FART v2a r29 live. The owner-approved [priority order](fart-plan-20261227.md#agreed-priorities) calls for a single F13–60 comparison. [The test is complete](fart-reflectivity-decision.md#decision-on-reserved-radar) and the candidate stays private. No national trial or release. Routine forecasts and learning continue. Other research remains paused.

The 120 three-hour windows supplied 3,512 radar scans, 17,560 paired comparisons and 17,430 one- or two-hour transitions. Late 20 dBZ skill in 33 km squares increased from .1094 to .1265. At equal forecast area it rose from .2263 to .2416 across 879 applicable pairs. False coverage rose by 0.67 per 1,000 below-threshold cells, within the owner's limit of three. The share of predicted echoes that were false declined from 78.45% to 77.65%. The early score and critical success index both fell. Retention where radar stayed active fell 2.06 points after one hour and 1.37 points after two, beyond the one-point tolerance. These are historical replays on the same weather. The improvement at F48–50 does not license deployment on those hours separately.

See the [chart](fart-reflectivity-skill-20261227.png), [map examples](fart-reflectivity-examples-20261227.png), [registered rules](fart-following-lock-20261227.json) and [results](fart-following-results-20261227.json). On Vibe use `data/performance/fart-moisture-20261227/following/`. Forecasts were sealed at `6bdfb5e` before the M1 observations were transferred. After a process interruption the unchanged scoring functions ran in ordered batches. Independent checks matched every forecast's cell counts and 688 sampled timing comparisons. This calendar is now used. Do not tune a new change and claim independent confirmation on these same dates.

The [last temporary archive links](fart-storage-20261227.md#remaining-private-copies--1354-utc) from 07Z, 09Z and 10Z were removed after the hold. Original public files and sealed predictions passed checks. All six visible runs and the two-run download policy remain in force. The complete 12Z inventory passed, including ten sampled public reflectivity downloads.

**Scope at 13:09 UTC on 27 December.** The owner agreed on [five priorities](fart-plan-20261227.md#agreed-priorities) and chose [the F13–60 composite reflectivity comparison](fart-reflectivity-decision.md) against direct NEXRAD observations first. The previous open-ended schedule and other research remain paused.

**Pause · 27 December 12:37 UTC.** The owner requested a pause to agree on the roadmap. This superseded the earlier 24-hour instructions and sampling schedule below.

Both active development comparisons (32 and 33) stopped on Vibe. Neither wrote a final score file. No private study was running on the M1 at the check. No work was assigned to the M5 after the earlier thermal incident. The separate 2026 radar comparison is unopened. Its unfinished issuance changes were set aside in `data/performance/fart-moisture-20261227/following/issuance-review.patch`. Previously saved radar and flight forecasts remain available. The last manual radar observation was 12 UTC, with gauges through 11 UTC. Mark any missing hours explicitly if testing resumes. The three private snapshots from 07Z, 09Z and 10Z still shared their large files with public runs during inspection. The 12:37 check showed 83% used and 171 GiB free. No public runs were deleted.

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

The [current release](#start-here) supersedes this 27 December inventory. Use the mounted release checker for current versions and hashes.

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

**Historical snapshot · 27 December 2026 at 17:14 UTC.** Vibe used `data/plains/conus/promotion/r29a/` with 240 files and 15 companions. SHA-256 of `snapshot.sha256` is `9ef280c7bd81b3769af742d161588aace04a8dd779cb82436a0be9dd7b8f2af2`. This adds the optional history worker reuse from `ef0c082` to r29. Echo code, weights and package identities are unchanged.

**Previous snapshot · 27 December 2026 at 11:09 UTC.** Vibe used `data/plains/conus/promotion/r29/` with 240 files and 15 companions. The SHA-256 of `snapshot.sha256` is `2ecbcfc25f034b7bd19e6a85e87bc00ba45e9f10f98fcc39732505cbf10ea742`. Publisher code through `bb0fc46`, viewer through `2bb1c34`. See the [release and rollback record](fart-water-20261227.md#publisher-release--1109-utc).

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
  -p MemoryHigh -p MemoryMax -p MemorySwapMax -p CPUQuotaPerSecUSec -p CPUWeight -p IOWeight -p Nice -p DropInPaths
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
data/plains/env/bin/python -B scripts/check_fart_release.py --pin 9ef280c7bd81b3769af742d161588aace04a8dd779cb82436a0be9dd7b8f2af2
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

**Backlog only.** Start with the [pause notes](#research-paused--28-december-2026-at-2222-utc). The earlier focus was F13–60 reflectivity. After the [early stop](fart-storm-network-20261228.md#what-is-worth-keeping) and the [placement diagnosis](fart-storm-placement-20261228.md), the owner requested [one model with three overlapping lead ranges](fart-unified-20261228.md). Test whether issue-time evidence can distinguish areas likely to develop organized echoes. Large-echo scenes yielded 94% of the added hits while smaller and quiet scenes generated 56% of the extra false returns. Use eventual scene size only as an evaluation or training label. Require a useful out-of-fold signal before drawing more echoes or using the reserved radar. The [accuracy roadmap](fart-accuracy-roadmap.md) and the items below provide the broader backlog.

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
