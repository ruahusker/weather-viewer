# FART — Forecasts from Atmospheric Reports and Trends

See the [engineering handoff](FART-HANDOFF.md) for the files on both hosts, pinned deployment, tested operating checks, rollback steps and open research questions.

[National viewer](https://www.vibeprojects.us/wx/?view=models&model=plains&param=temp_2m&fxx=84) · [Source and skill guide](https://www.vibeprojects.us/static/plains.html) · [WX Viewer Monitor](https://www.vibeprojects.us/wx/monitor#plains-status)

The experimental national forecast publishes 85 hourly frames from initialization through hour 84. The viewer labels the newest run **Updating** and makes each finished hour available while the rest of the forecast renders. The last hour varies by product. Composite, base and 1 km reflectivity and echo type use measured radar where available at hour zero and the continental simulation at hours 1–12. The viewer and API keep the identifier `plains`. Only national runs are served. The native grid uses 3,000 m spacing on NAD83 / Conus Albers (EPSG 5070). The map and browser hover rasters use Web Mercator. A 3 km sampling interval does not establish 3 km forecast skill. The ability to resolve weather features depends on the observations, their spacing and the learned forecast.

The expanded footprint follows the viewer's regional HRRR map outline. The forecast continues into southern Canada, northern Mexico, the Great Lakes, the Gulf and adjacent oceans. It uses 1,867,520 active centers in a 1,805 × 1,077 grid. The original 1,541 × 971 grid and its domestic mask remain the basis of historical training, scoring and older runs. Each published run identifies its own grid. Scores for the Lower 48 and DC do not establish accuracy in the additional area, especially over water or far from observing stations.

## Reading the Monitor

The **Main networks** total counts training steps across eight jobs on the Mac. A step updates one network from a batch of historical examples. Steps differ in cost. The percentage beside **Mac training** names the active job. An archive lookup, a training step and an independent verification case each have their own counters. Forecast production continues on Vibe while the Mac trains.

| Monitor row | Training directory | Role |
|---|---|---|
| Upstream | `full` | Learns which distant observations are useful at each lead time. |
| Adaptive | `adv` | Changes the area it draws on with the weather, includes recent changes and local daylight. |
| Evolution | `third` | Advances a learned weather state in 12-hour steps and reads out intervening hours. |
| Historical | `strict18` | Trained on 2014–2018, selected and calibrated in 2019. Replays subsequent weather to build honest forecast errors for training corrections. Excluded from the live ensemble. |
| Air A | `air_a` | Forecasts upper-air profiles using the last three eligible balloon launches and surface reports. |
| Air B | `air_b` | Places additional weight on moisture, wind speed and vertical wind shear. |
| Air C | `air_c` | Adds spatial contrasts between nearby surface reports. |
| Air D | `air_d` | Includes wind steering at several levels and extra training targets for lapse rate, layer thickness and lower-level moisture. |

**GPU** means the network is training on the Apple GPU using PyTorch Metal (MPS). **Queued** retains prior progress. **Done** means that run reached its planned step count. The lowest validation loss determines which snapshot is retained as `best.pt`. The newest state can score worse. Neither a completed job nor an improving training loss authorizes publication. The upper-air blend contributes to profiles and upper-air products. It is evaluated separately from surface corrections.

**Extra sites** counts the Mac's attempts to retrieve historical radar scans for training. **Test sites** counts the lookups for separate radar checks in 2026. A missing or stale scan counts as an attempt and cannot supply a training target. **Growth 3** tracks two further sets of 9,000 optimization steps on the Mac. The three 84-hour networks have their own total of 37,500 steps. The observation checks report whether a candidate passed or was held back.

The radar link opens the newest published hour 1 of a 12-hour reflectivity run. Its label identifies the forecast cycle and whether that run used storm tracking. The link waits for the public hour list, the reflectivity entry and its image. During that wait it keeps pointing to the preceding completed run. **First radar detail trial** and **Storm tracks** are separate experiments. Passing verification alone does not change a published map.

## National training and verification

Use `scripts/train_conus.sh` from an isolated environment on the Mac. It sets `WX_PLAINS_DOMAIN=conus` and uses `data/plains/conus`. Each stage runs once. Use a fresh `PLAINS_PREFIX` for a new campaign. The default prefix is `rebuild_`. The original national campaign used an empty prefix. Stage names and job directory names differ for Air A–D.

- Apple silicon defaults to `WX_PLAINS_TRAIN_DEVICE=mps` with unsupported-operation fallback disabled. Use one main neural job at a time. Thermal backoff slows work at elevated pressure and waits at serious or critical pressure. Archive preparation, map calculations, numerical regression and checks also use the CPU. Neither a language model nor a Mac connection is necessary for the core hourly forecast.
- For a new national fit, the four original observation-only regional snapshots initialize matching model parameters. The historical network requires an equally old source. Keep year boundaries intact. Resume the exact recipe with `bash scripts/train_conus.sh third --continue-run` and the original prefix. Keep the latest weights, saved optimizer and best weights together.
- Freeze station order, geography, permitted reports and input timing before fitting. Use 2020–2024 replays from the historical network for auxiliary training. The 2025 selection year can be used for calibration and comparing candidates. Freeze each candidate before evaluating its 2026 outcomes. Keep a fresh period for subsequent changes. Outcome labels come from measurements. Other models, reanalyses, forecast-derived fields and forecast-based QC are excluded.
- `test-live` scores the fixed initial national core in `data/plains/conus/training/launch1`. Override `PLAINS_REFERENCE_DIR` for a different frozen reference with the same filenames. `test-core` scores the new core and `test-joint` measures the specified combined surface corrections. Run `compare` after these three stages. It rejects mismatched dates, leads, stations, observations, metrics or verified samples. Positive error reduction favors the candidate. Intervals use 1,200 paired resamples of weeks, retaining all stations from each forecast together. Use separate checks for sensors, ongoing feedback, independent reference sites and balloons.
- The app displays release-specific evidence. Selection scores are development evidence. They cannot establish performance on independent weather. A model generation can improve at one lead and regress at another. Every published bundle has its own manifest with training periods and file digests.

### Comparing generations

For upper-air results, run `test-live-columns`, `test-columns` and `compare-columns` with a common observation archive and execution environment. The reference directory needs its original surface models, terrain and calibration plus `air.pt`, `layers.npz` and `vertical.npz`. The comparison requires identical issue times, balloon sites, launch times, measurements and previous flights. It retains only measurements scored by both forecasts. It records how many additional measurements each version could score, since a pressure level may fall below the ground. The vector wind error includes both speed and direction. The report in `column_comparison.json` assesses the full upper-air forecast, including the change in surface inputs. It cannot separate the contribution of one Air network from another.

The original national surface core used Upstream at step 7,200, Adaptive at 3,600 and Evolution at 3,000. The two previews and the first verified core share those files and calibration. The archived reference under `launch1` is independent of the live symlink. Its 288 forecasts cover all 60 leads at 1,080 station cells. Compare releases on identical available observations for each measure. The separate USCRN comparison uses stations excluded from both the input network and training.

The `compare` stage produces `core_comparison.json` and `joint_comparison.json` in the campaign's blend directory. The first isolates changes in the three networks and their calibration. The second includes the combined surface adjustments. Both precede the image and live corrections. The packaging step checks the latter comparison against the issue dates and the exact candidate files in `joint.json`. The guide uses the selected lead, showing current error minus earlier error. The JSON field `error_reduction` has the opposite sign. The weekly interval estimates uncertainty in the average difference across these cases. It says little about the error of any single weather event.

The daily neural correction in `verify_online` is an experiment. It compares the current rolling correction with a second fit on previously verified FART errors. The training sample ends before the four-day check. Inputs include the errors of earlier issues valid at initialization. Missing runs and reports supply no error signal. The 2022–24 experiments support testing temperature, dew point and sea-level pressure through hour three. A fit must improve absolute error by more than 0.5% across at least 10,000 pairs and improve at least 60% of verified hours. The optional connection stays off by default. The hourly publisher can continue with the local learner if the Mac is offline.

### Forecast hours 61–84

The `fart-long-84-v1` extension uses three networks trained on the Mac GPU. Each sees the same observation history as the first 60 hours. A separate 84-hour model produces forecasts on its own time axis. It overlaps the original forecast at hour 60. A bounded adjustment to continuous fields fades during hours 61–65, leaving the original hours 0–60 unchanged. Each product has its own end time. In particular, the simulated radar stops well before the temperature forecast.

The 2025 development sample determined the calibration and how to join the forecasts. The checksums of all three networks, geography, calibration and join settings were fixed before testing. The independent test used 225 forecast starts spaced 37 hours apart, covering January 3 through December 17, 2026. It compared the new day with repeating FART's hours 37–60 at the same clock hours a day later. Both predictions were checked against the same observations at up to 1,080 stations and 71 balloon sites.

| Quantity for hours 61–84 | Matched pairs | New forecast | Repeat prior day |
|---|---:|---:|---:|
| Temperature, mean absolute error | 5,561,264 | 5.38 °F | 5.87 °F |
| Dew point, mean absolute error | 5,551,050 | 5.82 °F | 6.34 °F |
| Wind speed, mean absolute error | 5,531,380 | 3.64 mph | 3.80 mph |
| Sea-level pressure, mean absolute error | 3,770,802 | 4.31 hPa | 4.73 hPa |
| Probability of at least 0.01 inch in one hour, Brier score | 3,397,283 | 0.0422 | 0.0446 |
| 24-hour precipitation, mean absolute error | 132,728 | 0.121 in | 0.125 in |

Lower values are better. The mean temperature gain was 0.49 °F with a 95% interval of 0.32–0.69 °F from resampling weeks of forecast starts together. At hour 84 alone the error was 5.78 °F versus 6.06 °F. At 500 mb the height error was 52.25 m versus 52.91 m, with an interval for the gain spanning zero. The counts include correlated measurements. These results describe this station sample and this particular reference.

For a fresh fit in an isolated training tree, run `scripts/train_84.sh` once per member (`full`, `adv`, `third`), then `scripts/validate_84.sh calibrate`. Freeze the bundle and `join.json` before `scripts/validate_84.sh verify`. Package the approved result using `pipeline.plains.companions long`. Pin both `WX_PLAINS_LONG_VERSION` and the manifest digest `WX_PLAINS_LONG_SHA256`. The publisher keeps the core's native 60-hour configuration. Only the isolated extension process uses `WX_PLAINS_CORE_HOURS=84`.

### Continental reflectivity, December 25

See the [release and independent verification](fart-continental-reflectivity.md) and [side-by-side replay](https://www.vibeprojects.us/wx/static/fart-radar/continental.html). The continental networks forecast F01–12 on the full active grid. Radar tracking influences the result where observations support it. Beyond radar range, confidence in individual storms is low. F00 retains the original measurements and gaps. The following paragraphs record the earlier releases and the components still used for tracking and incomplete fields.

### Echo formation and decay

The first issue using `fart-echo-12-v1` starts with measured radar at F00. When both recent radar mosaics and multi-elevation volumes have enough coverage, it produces composite, base and 1 km reflectivity plus echo type through F12. The shorter motion forecast remains available when the growth inputs are insufficient. Each run advertises its actual capabilities. Echo tops, radar hail estimates, integrated liquid and infrared imagery still have shorter windows. A blank area outside usable coverage conveys no information about whether it is raining.

Two neural networks on the Mac learned from radar history at a location and upstream, together with FART's own surface and upper-air forecasts. Each estimates the distribution of future echo strength, including clear air. A new return can appear where both the initial scan and the motion forecast are clear. The viewer counts a new cell when both are below 5 dBZ and the forecast reaches 20 dBZ. It counts a fading cell when both reach 20 dBZ and the forecast drops below it. These are grid cells, not individual storms. Only a later radar observation can confirm the forecast.

The first archive contained 1,639 training dates through 2024, 340 development dates in 2025 and 339 test dates in 2026. The forecast lead and launch hour varied by date, independent of the observed intensity. On the test dates the pooled 20 dBZ composite critical success index increased from 0.172 for motion alone to 0.226. At hours 7–12 it fell from 0.065 to 0.042. This is an important limitation for anyone trying to locate specific storms. The public guide reads the run's archived `growth.json` and reports the lead groups separately.

For a fresh research run, use the isolated national training tree on the Mac. The earlier radar tiles, surface archive, historical replays and balloon networks must be available. The `storm_dates` calendar is shared by `storm_archive` for raw volumes and `storm_atmosphere` for issue-time FART forecasts. Assemble `storm_cases` only after those inputs are ready. Train with `pipeline.plains.train_storm_growth`, run `pipeline.plains.storm_scores select` on development data, preserve the selected hashes, then run `pipeline.plains.storm_scores test` on an untouched period. Package the eligible companion with `pipeline.plains.companions`. Pin the companion version and digest alongside the exact base release in the publisher. The offline [HRRR comparison](fart-hrrr-verification-20261223.md) is separate from these steps.

### Earlier treatment at radar coverage limits

The [coverage examples](fart-radar-detail/README.md#radar-coverage-at-the-map-edge) show the 17Z issue before and after the display change. At F00, every measured return at or above the viewer's 5 dBZ threshold is still visible. At F01–12 the renderer fades echoes where a scan ends, including some spurious bands following the edge of the base sweep. Blank areas can mean a low return or unavailable coverage. The numeric field, point values, training inputs and verification scores retain the original estimates.

`pipeline/plains/render.py` computes opacity on the original grid before projecting colors to Web Mercator. `echo_opacity` measures how much of the 25 × 25 cell radar history window has samples, counting clear air. It treats overlapping sites as one mosaic. On future base sweeps with a composite field, it uses cells with a sampled column or at least 99% coverage in the local window to estimate support. This keeps a thin band of high estimates at the ends of incomplete sweeps from outlining the sites. A nearby 35 dBZ core extending into better coverage protects strong returns. A forecast of at least 45 dBZ retains at least 10% opacity, subject to 8-bit rounding. Fully covered interiors keep their palette and detail. No echo is drawn outside the field.

These three maps omit the previous coverage hatching. The other short-range radar products retain it. Desktop, phone and the live comparison use the same image revision for the three layers. If revising the appearance of existing images, update the cache tag in `web/static/js/viewer-ui.js` and the affected script URLs in the HTML. Test with `tests.test_plains_display` and `node tests/frontend.test.cjs`. Use the stored numerical grids for any independent evaluation of false edge forecasts.

### Radar structure and additional training sites

The original hour 1 loss of detail was present in the 3 km grid. A neural estimate of intensity at a point can look smooth when a narrow storm band could arrive in several nearby cells. [The 02Z replay and measurements](fart-radar-detail/README.md) illustrate both the effect and the limitations of sharpening.

The first reconstruction separated each observed echo from its local mean, tracked the source cell once, and faded its influence when the neural estimate disagreed. On 662 additional site and date combinations from 345 dates, its 1–3 hour composite mean absolute error fell from 3.39 to 2.97 dBZ. Two neighborhood scores remained below the motion benchmark across the full 12 hours. At 20 dBZ the 1 km layer scored 0.304 versus 0.312. At 35 dBZ composite reflectivity scored 0.208 versus 0.262. That version was held back.

The second method tracks the larger band and smaller features separately. A trajectory returns to the measured source scan once per lead. A clear inflow allows a new predicted echo, and the output cannot exceed both the tracked source and the neural forecast. Missing measurements stay missing. The [independent check](fart-radar-detail/README.md#independent-test-of-storm-tracking) covered 1,004 additional cases. In the first three hours the average error fell from 3.56 to 3.07 dBZ. The 35 dBZ neighborhood score improved from 0.634 to 0.730, while exact grid CSI declined from 0.300 to 0.283. The release is `fart-echo-12-track-v1`.

The [Growth 3 comparison](fart-radar-detail/README.md#growth-3-with-additional-training-radars) added training observations from two distant sites per date when available. The 328-case test found lower skill in hours 7–12 and less early contrast. The Monitor labels this trial **Additional radars** and **Held back**. Storm tracking remains active.

The primary input archives remain on the Mac. The following stages describe how to reproduce these experiments within the national training tree, with the issue-time atmosphere archive and base networks already available.

1. Use `pipeline.plains.storm_spatial SPLIT RANK` in the radar reader environment with the continental geometry. Convert the resulting source scans with `pipeline.plains.storm_cases --spatial SPLIT --rank RANK` in the national training environment. Each extra site lies at least 480 km from the others in the selection catalog for that date. The archive retains source keys, acquisition times and hashes. Missing cases keep their position in the calendar.
2. For the tracking experiment, run `pipeline.plains.track_scores` with `original`, `spatial` and `additional` on the 2025 development calendar. Run `freeze` before `check`. The latter uses only ranks 3–5 of the 2026 check calendar. Ranks 0–1 were used by the earlier experiment. Treat multiple radars on a single date as related. The uncertainty calculation resamples entire weeks.
3. The wider fit uses `train` ranks 0–1 plus the original 2020–24 observations. Run `pipeline.plains.train_storm_growth --expanded` on Metal and `pipeline.plains.expanded_scores` with `explore`, `freeze` and `check` in order. The final comparison uses the reserved rank 2 and the same radar pixels for the reference and the candidate. A candidate must improve 7–12 hour performance and retain short-range detail to be eligible.
4. Package only a verified candidate with the exact parent manifest, runtime and check results. The service pins the package by SHA-256. A running cycle continues with the runtime it started with.

## National operations

The Monitor can return run progress while it refreshes storage totals in the background. The first request after web startup may have an empty category breakdown. The filesystem gauge is independent. The storage scan counts hard-linked maps only once within the forecast tree. The web workers have 1.5 GiB of best-effort memory protection during heavy rendering. Vibe keeps its service limits of 4 GiB high and 5 GiB maximum.

Vibe's `weather-plains.service` first tries at 16 minutes past the UTC hour, with later recovery opportunities. Its runtime is pinned independently from the training checkout. The model button begins showing **Updating** when the publisher starts. Once F00 is ready, select the newest run in the viewer or use **View through F00** in the Monitor. Desktop and phone refresh the list every 15 seconds while the viewer is open. The map keeps the selected location, zoom, product and time. Point forecasts refresh every 30 seconds during publication. The last complete run stays selectable throughout.

With `WX_PLAINS_STREAM=1`, the workers can finish in any order. The publisher checks the map files, wind and contour overlays, numeric rows and profile anchors before releasing a consecutive sequence starting at F00. It links finished files without copying the images and atomically replaces the public run record last. Read `completed_fxx` for published hours, `forecast_hours` for the intended length, and `/api/available/plains/{run_id}` for each product's hours. The final hour appears with the whole-run checks. An interrupted release is withdrawn using its private `updating.json` record while holding the publication lock. A completed run survives interruption during cleanup.

After a restart, the supervisor checks for an interrupted release at each idle heartbeat (20 seconds). If another writer still holds the lock, the supervisor leaves its files in place and retries without using up a launch opportunity. If the selected run disappears, both viewers fall back to an available run, keeping the map area and the requested valid time when that time is available. A replacement run can therefore show a different forecast hour for the same weather time.

Vibe uses two render workers through F60. Once every worker carrying the early forecast history has finished, up to three workers can render F61–F84. The publisher waits for a slot before allocating another national set of fields. The service has a 350% CPU quota, 14 GiB memory high threshold, 15 GiB hard limit and no swap.

During the first two public storm tracking runs on December 24, sampled anonymous and shared memory peaked at 14,369 MiB for 05Z and 12,110 MiB for 06Z. The second run used the new allocation order. Samples were taken about every three seconds and exclude ordinary file cache, which also counts toward the service limits. The 05Z run needed a temporary increase in the high threshold to 14.5 GiB. The 06Z run completed in about 44 minutes under the regular limits. Both runs shared Vibe with other weather jobs, so the timing is an operational observation.

Use `WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1 data/plains/env/bin/python -m pipeline.plains.audit YYYYMMDDHH --full` for an additional check of the finished numerical grids, public rasters and map footprint. The per-location API reads only the compressed frames, pressure anchors and phase values for that location. It can read the same cell during the final repack.

The active symlink is `data/plains/active`. A national preview must match `data/plains/conus/public-preview.sha256` exactly. Never point the service at an in-progress training directory. Keep the previous validated bundle and matching runtime for rollback. FART retains six complete rendered cycles with the corresponding numerical point and profile data. The run menu shows six choices including a growing forecast. During the update the oldest complete pair stays on disk as a fallback. The two-run GRIB cache applies to the other models. FART reads no forecast GRIBs.

The publisher retires old maps and grids after the new run passes checks. It requires six complete pairs, including the new run, before deleting anything. A failed cycle therefore leaves the last six runs available. Older grids whose maps were cleaned separately are also reclaimed. An interrupted directory removal remains hidden under the ordinary staging tree for the next cycle to clean up. `data/plains/retention.json` records the last pass. The [Monitor](https://www.vibeprojects.us/wx/monitor) counts actual pairs and reports unpaired data or a failed removal. Its storage section separates forecasts from training data and work files.

The December 24 03Z 84-hour run used 7.7 GiB for maps and 12.0 GiB for grids. Six similar runs take about 118 GiB. Allow additional space for the current build, temporary files, retained observations and the other models. The publisher checks for at least 32 GiB free before starting. Size varies with the fields and weather. The archive of historical GOES training volumes belongs on the Mac under `~/plains-ai/data/plains/conus/cloud_motion`. Current satellite frames, feedback, and the pinned inference release remain on Vibe.

The live learner compares unadjusted forecasts with later reports from the same version. It considers 28 days of recent data and reserves a later four-day check. Temperature, dew point, wind speed, peak wind and pressure shifts are eligible separately by lead band. Without sufficient evidence, the corresponding correction remains zero. Replacing the forecast version starts a new history. Archive preparation and this rolling check are separate from the eight bars in the Monitor.

### Preparing the wider national map

Prepare the original domestic geometry first. Download the [NOAA ETOPO 2022 surface grid, 60 arc seconds](https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/60s_surface_elev_gtif/ETOPO_2022_v1_60s_N90W180_surface.tif) into `data/plains/conus/extended/` using its original filename. The following commands check the original file and build a separate, versioned set of geography files in a staging checkout.

```bash
echo '9d27d4b8ea8e76977e2988bca667d7c8fa68b927355feffcddd6b4875a7fd08e  data/plains/conus/extended/ETOPO_2022_v1_60s_N90W180_surface.tif' | sha256sum -c -
WX_PLAINS_DOMAIN=conus data/plains/env/bin/python -m pipeline.plains.extended_grid
sha256sum data/plains/conus/extended/geometry.json
```

Set `WX_PLAINS_EXTENDED=1` and pin `WX_PLAINS_GEOMETRY_SHA256` to the reviewed manifest digest in the national publisher's service override. Keep the historical trainer on the original grid. Preflight the new release against the staged geography before switching the idle publisher. To roll back, restore the previous service override and runtime. The API selects point and profile geometry from each run's own metadata.

The wider publisher keeps satellite and radar snapshots separate from the original cache. Radar readiness requires at least 70% coverage over the original domestic area. The short-range overlays still mask individual cells with missing observations. Exposing a larger area does not create new radar coverage. The live wide renderer checks a sample of one in every 100 lossless WebP encodes by decoding it. Use `WX_WEBP_VERIFY_ALL=1` for exhaustive encode checks or the independent full audit after publication.

## Input contract

Training, verification and inference use the same rule. Weather values must come from measured reports or from computations on the allowed observations and this system's own predictions. There are no external forecast or analysis grids, model soundings, reanalyses, teacher models, external climatologies or pretrained weights. Even the time-of-year baseline is fitted to the station history on the training side of each split. No chat model makes weather predictions.

The national station order is in `pipeline/plains/conus-sites.json`. A local `data/plains/conus/sites.json` takes precedence and must match the training and release signatures. At launch the catalog held 1,205 surface locations and 88 balloon sites. The surface comparison uses 1,080 station cells inside the footprint. Coverage varies by hour.

- Surface observations include ASOS and METAR reports from the IEM archive and Aviation Weather Center. Public CWOP reports come from the APRSWXNET observations in NOAA MADIS mesonet files. Use only measured quantities and metadata. Exclude MADIS quality decisions, model-filled values and externally reduced pressure fields. Check community observations against airports and independent neighbors. The initial national CWOP adjustment affects hour zero only. Its pressure field shows the preceding three-hour change.
- Use measured radiosonde profiles with the launch delay, single-site NEXRAD base observations, and measured GOES channels. The guide for each run distinguishes the available measurements from the products actually using them.
- Live lightning uses 30 consecutive GLM packets covering ten minutes through the hour. Some 2020–21 GOES-16 files overlap and the last packet extends past the hour. For those archived cases only, use 31 fully elapsed packets to cover a ten-minute interval ending 30 seconds earlier. Check the time of each flash against that interval. Store the offset and source keys and reject incomplete windows.
- Additional tests cover raw marine observations, cooperative reports, one-minute winds, lightning and folded radar velocities. Reserve USCRN sites for independent checks. Do not treat an archived feed or an experimental fit as a deployed correction.
- Static geography includes state boundaries, terrain, time zones and the native map cell index. The operational service has no need to read the other models' forecast files. Shared rendering code draws the same line labels and wind symbols from each model's own fields.

## Archived regional workflow

The notes below record the former four-state release for reproducibility. Its production settings and activation instructions are obsolete. Use the national workflow above for the live site.

### Regional input sources

| Input | Role and restrictions |
|---|---|
| [Iowa Environmental Mesonet surface archive](https://mesonet.agron.iastate.edu/request/download.phtml) and [NOAA Aviation Weather Center METAR](https://aviationweather.gov/data/api/) | 663 catalog sites across the US, Canada and Mexico. Mask missing variables. Only trust precipitation at designated measuring sites. The real-time supplement fills missing values from actual reports. |
| [NOAA NDBC standard meteorological observations](https://www.ndbc.noaa.gov/faq/measdes.shtml) and [data guide](https://www.ndbc.noaa.gov/docs/ndbc_web_data_guide.pdf) | Twenty moored buoys in the Pacific and Gulf. Use pressure, air temperature, dew point, wind direction and wind speed only. Compute wind components and changes locally. Withhold at least one hour. Use annual station files, monthly observations and the recent station file for the unfinished year. Live cycles read the same fields from five-day station files. |
| [NOAA one-minute ASOS winds](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ncdc%3AC00386/html) via the [IEM observation archive](https://mesonet.agron.iastate.edu/cgi-bin/request/asos1min.py?help=) | Fit and test hourly peak wind distributions only. Count an hour only when all 60 distinct minute values are usable. A gust at the routine observation time is a different quantity. If original NOAA files and mirror reports disagree, omit that hour. |
| [IGRA](https://www.ncei.noaa.gov/products/weather-balloon/integrated-global-radiosonde-archive), [IEM radiosonde archive](https://mesonet.agron.iastate.edu/archive/raob/) and [ECCC BUFR](https://eccc-msc.github.io/open-data/msc-data/bulletins/readme_bulletinsbufr-datamart_en/) | 49 sites. Use individual soundings, including measured significant levels for the vertical network. Reserve two hours after launch. Restrict BUFR to soundings. |
| [NEXRAD](https://registry.opendata.aws/noaa-nexrad/) | Live first sweep from local Level II volumes. Sample archived single-site N0Q and N0B base reflectivity from Unidata for learning and testing. No precipitation estimates, classification, national mosaics or model-based clutter masks. The [IEM composite](https://mesonet.agron.iastate.edu/docs/nexrad_composites/) uses model information and is excluded. |
| [NCEI Level II base data](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC00345) | Use the folded radial velocity moment and scan geometry. Fit our own winds to complete volumes from 14 local sites. Neither operational wind profiles nor external wind estimates enter the fit. |
| [GOES East ABI](https://registry.opendata.aws/noaa-goes/) | GOES-16 and GOES-19 measured channel brightness temperatures. Read bands 13 and 9 plus navigation, timestamps and quality information. No temperature profiles, atmospheric retrievals or stability products. Use completed scans only. |
| [GOES GLM](https://www.ncei.noaa.gov/metadata/geoportal/rest/metadata/item/gov.noaa.ncdc%3AC01527/html) | Individual sensor detections from 20-second LCFA files. Count flash centers with quality flags in a ten-minute period ending at the cutoff. Skip incomplete windows. |
| [IEM RWIS](https://mesonet.agron.iastate.edu/request/rwis/fe.phtml) | Roadside air temperature and dew point taken 4 to 30 minutes before the hour. Estimate instrument biases on earlier months. Withhold entire airport histories for the forecast eligibility check. Apply only the supported variables and leads where current readings are available. |
| [IEM DCP/HADS](https://mesonet.agron.iastate.edu/request/dcp/fe.phtml) and [NWS SHEF codes](https://www.weather.gov/media/mdl/SHEF_CodeManual_5July2012.pdf) | Rural thermometers and hygrometers. Only instantaneous GOES-transmitted readings (TAIRG and XRIRG) 15 to 75 minutes before the hour. Estimate dew point from reported humidity. Compare with the same air mass at approximately the observation time. Exclude the independent USCRN sites. Check the benefit at withheld airport locations with the roadside adjustments already applied. |
| [Raw cooperative reports](https://mesonet.agron.iastate.edu/request/coop/obs-fe.phtml) and [GHCN Daily source flags](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt) | Direct daily reports with matched observing times. CoCoRaHS source N contributes liquid totals. Cooperative reports supply snowfall. Exclude interpolated climatology and unreported snow. |
| [Raw six-hour SHEF reports](https://mesonet.agron.iastate.edu/request/dcp/fe.phtml) | Read only SFQRZZ or SFQRZZZ, new snowfall measured over six hours. Require at least 90% of four reports per day over a station month. Match the end time within ten minutes, reject conflicting amounts and leave missing reports out. Score on-the-hour observations separately as a sensitivity check. |
| [US Climate Reference Network](https://www.ncei.noaa.gov/access/crn/products.html) | Independent off-airport thermometer checks only. These stations are never training or forecast inputs. |
| [Census state boundaries](https://www2.census.gov/geo/tiger/GENZ2024/shp/), [USGS 3DEP](https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer) and [NOAA ETOPO](https://www.ncei.noaa.gov/products/etopo-global-relief-model) | Static geography. The wider map retains all domestic cell centers and their 3DEP elevations. Added cells use ETOPO surface elevation, with ocean depths set to sea level. |

Keep the packaged station order in `pipeline/plains/sites.json`. The signature includes station coordinates and flags. A local copy at `data/plains/sites.json` takes precedence and must match. New station orders require a fresh training run and cache. Every release checks its inventory, geography and component digests. Training caches, feedback, point arrays and weights stay out of the web root. Each public run includes provenance, selected station positions, maps and the numerical verification report in addition to the concise scorecard.

### Forecast and verification

1. Collect surface values for 0, 1, 3, 6, 12, 24 and 48 hours before initialization and three eligible balloon cycles. Missingness is an input. Current temperature and dew point coverage must reach 62% overall, 70% in the four states and 50% in each state. A run also needs historical coverage, 15 current 500 hPa balloon temperatures and 5 of the closest 12. On failure, retry or retain the previous completed forecast.
2. Encode each site's history and spatial gradients. Regional attention transfers information across the network. Local heads use the forecast time and location. Surface and upper-air outputs share an encoder. Upper-air loss uses launches at their actual observation times. The eight forecast levels span 925 to 200 hPa. A separate network trained on individual balloon profiles fills intermediate levels. Moisture, wind and temperature profiles drive the parcel and column diagnostics. CAPE and precipitable water stop at 200 hPa.
3. Interpolate onto the final pixel grid with an elevation response estimated from training observations. Weight the nearest reports more closely in well-observed locations. Broaden the weights across gaps. Fit bounded local residual corrections to a separate year of station matches, accounting for season, valid hour and forecast weather. Cross-validation omits the evaluation weeks and purges adjacent times. Verification samples the displayed grid at station pixels. This includes interpolation error. A forecast for a point can differ from the closest station. Local relief and narrow fronts are particularly sensitive to spacing.
4. Learn a second, bounded correction to the surface forecasts from the regional wind, moisture and pressure gradients and predicted balloon profiles. Estimate it on the older network's out-of-period replay. Use development data to cut back or withhold adjustments when reductions in absolute error do not repeat, add bias or increase the root mean square error. Core fields used by precipitation, snow, radar and satellite specialists remain fixed. The combined hourly verification includes this correction and reports the difference separately.
5. Move measured reflectivity and IR imagery with optical flow through hour 3. Where eligible, refine IR with a network trained on earlier pairs of satellite images. Estimate the probability of echoes and lightning separately from the image forecast. A future radar threshold event is a neighborhood measurement. It provides no exact storm track. Missing imagery disables affected products or corrections. Never fill missing imagery from another model.
6. As each METAR arrives, compare it with this release’s own earlier predictions at the same station pixel. Use the fixed, calibrated core before any sensor or online corrections. Retain errors from observations aged 0, 1, 3, 6, 12 and 24 hours, paired with forecasts made 1, 3, 6, 12 and 24 hours before each observation. This uses 48 hours of history. Keep a local and a neighboring signal, with missing pairs neutral. No measurements after initialization enter the update.
7. Combine a regularized regression for each variable with a small neural network trained jointly on the errors in temperature, dew point, wind speed, report-time peak and pressure. Drop entire past runs during training to simulate outages and startup. Choose weights on a later year at the map pixels using absolute and root mean square errors plus repeated wins in 28-day blocks. Cap the changes at 2.5°F, 2.5°F, 2 mph, 2 mph and 1.5 hPa respectively. Use the selected gain through hour 24, taper to zero by hour 27 and make no change at initialization. The historical comparison includes earlier issues from the same test period with a cold start at the beginning.
8. Save station forecasts before and after the longer-term adjustment at 12 lead times. Each hour fit local, time-of-day-dependent residuals from up to 28 days of earlier forecasts and their observations. Reserve the most recent four days for evaluating them against the unadjusted forecasts. The learner starts neutral. It requires at least 48 earlier issues, 24 distinct checking hours, 12 checking issues and 1,000 pairs per adjustment. Accept only improvements above 0.5% per variable and lead band. Bound changes, recheck every run and fall back to neutral if evidence disappears. This adjustment can change temperature, dew point, sustained wind, report-time peak wind and pressure. The system also scores binary events. Short-term changes to their regional frequency failed to generalize in development, so those probabilities retain their offline calibration. Changing the release version starts a separate history.

The day-two temperature adjustment uses offshore air and pressure changes. Compare three-hour means with their values 6, 12 and 24 hours earlier using a seasonal cycle fitted to training reports. Ridge regression estimates the regional response at hours 30, 36, 42 and 48. Interpolate from zero at hour 24 and limit the response to 1.25°F. The gain requires improvements in mean absolute and root mean square errors on the development year, with lower absolute error in at least 60% of the four-week blocks. At least nine buoys must report pressure, including two in the Gulf and five in the Pacific. Apply this change before live learning. The verification table compares matched forecasts with and without this adjustment.

The long training period is 2005–2024. The separate earlier network uses 2005–2018 and 2019 calibration, generating forecasts over 2020–2024 for fitting sensor and daily response models without seeing future labels. Model choice, calibration and optional component eligibility use 2025. The final test uses later starts in 2026. Historical data can include late reports that were unavailable at issue time. Always distinguish the historical grid check, component-specific checks and actual live scores. The live scores compare each issue to later reports without counting replayed cases.

Some early gauge histories mainly retained precipitation on wet days. For network targets and seasonal reference rates, `routine-95-monthly-v1` requires at least 336 routine temperature reports in a training month and gauge coverage of at least 95% relative to that count. The six-hour training label also requires complete hourly gauge data. No future coverage statistic can determine whether a report is used to start a forecast. The live release checks the training rule in each contributing checkpoint.

### Reading the products

* Bounds for temperature, dew point and sustained wind are estimates of the 10th and 90th percentiles, starting at hour 1. The goal is 80% coverage. One small network estimates six asymmetric distances on the errors of earlier forecasts. It sees the issue-time fields, location, time and our forecast at the selected hour. The final bounds follow the corrected center. Wind speed has a floor of zero and dew point is capped at the corresponding temperature percentile. A development check requires gains in at least two thirds of months and coverage within 3.5 percentage points of the goal. Keep the original temperature range or omit the other ranges if their checks fail. The interval score is width plus ten times the distance outside either bound, so wider intervals have a cost. Lower scores are better. The point chart and CSV use the same grids as the maps.
* The apparent temperature uses [NWS wind chill](https://www.weather.gov/safety/cold-wind-chill-chart) and the [WPC heat index](https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml) where applicable. The [wet-bulb calculation](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.wet_bulb_temperature.html) follows a parcel to saturation and back down to station pressure.
* Dedicated graph networks propagate balloon observations in 12-hour steps. They also see earlier station summaries at two distances. Development blocks determine how much to blend into the pressure fields. Maps, soundings and diagnostics use the same blended anchors. The daily and precipitation specialists retain their original inputs. Temperature and humidity maps include height contours. Below-ground pressure levels are masked. Storm-relative helicity uses the [Bunkers right-moving storm estimate](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.bunkers_storm_motion.html). Deep inversions, storm motion, peak helicity and shallow freezing layers are sensitive to vertical resolution.
* The surface and upper networks can disagree about the lower atmosphere. At each balloon site, compare the forecast 925 mb height with the height inferred from the forecast surface pressure and the mean virtual temperature of the shallow layer. The pressure calibration learns from that mismatch and from temperature, moisture and wind contrasts. It uses only pressure-level and time predictors above 700 mb. Each level and variable group needs lower mean absolute and root mean square errors in development, with gains across multiple time blocks. Split by verifying launch so every prediction of the same balloon stays together. Temperature and wind changes taper at the intermediate hours and over high terrain. Reconstruct these changes first in point profiles, then apply any Doppler shift. The independent pressure and profile scores include this calibration.
* For local winds, fit a sinusoid to Doppler velocities in narrow height bands. Reject poor angular coverage, low coherence and large radial errors. Compute the wind departure at the radar, limit its magnitude to 16 kt, and attenuate it with distance, observation quality and lead time. The maximum gain is 70%, with no influence beyond 120 km or six hours. Retain only leads and heights with repeatable reductions in vector error during development. Radar scatterers can include birds. Verify at six balloon sites, four within 2 km and two about 53 and 92 km from the radar. The 00 and 12 UTC times are nominal and launches can be earlier. The separate pressure-level and column tables show the forecast before this adjustment.
* [Mixed-layer CAPE](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.mixed_layer_cape_cin.html) uses a pressure-weighted mean of potential temperature and mixing ratio over the lowest 100 mb. [Most-unstable CAPE](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.most_unstable_parcel.html) uses the highest equivalent potential temperature at or within 300 mb of the surface. Integrate virtual-temperature buoyancy in log pressure between the first free convection and highest equilibrium levels. If still buoyant at 200 mb, retain energy through that ceiling. The 0–3 km field ends at the first three kilometers above terrain and can omit intervening negative buoyancy higher up. Report zero inhibition when the available energy is zero. [Downdraft CAPE](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.downdraft_cape.html) follows the saturated descent of the lowest equivalent potential temperature parcel between 700 and 500 mb. Clip negative energy to zero. [Saturation vapor pressure](https://unidata.github.io/MetPy/latest/api/generated/metpy.calc.saturation_vapor_pressure.html) uses the variable latent heat formulation over water.
* Rain amounts are expectations, including the probability of a dry hour. Accumulations require the full window. Reported snow, freezing precipitation, daily snowfall and snow on the ground have separate targets. The freezing precipitation event includes freezing rain, freezing drizzle and sleet. It has no ice-thickness interpretation.
* Precipitation type uses [METAR present weather](https://aviationweather.gov/help/data/) and the [NWS weather code guide](https://www.weather.gov/media/mhx/TAF_Card.pdf#page=2). Keep the latest routine report with valid visibility at designated ASOS sites. Rain includes drizzle, snow includes snow grains, and ice/mix includes freezing rain or drizzle, ice pellets, and mixed liquid and snow. Vicinity, drifting or blowing groups alone give no evidence of falling precipitation. Skip unknown precipitation and hail-only reports. Treat a report with no precipitation code as dry. This is an observation-time label and can disagree with the gauge accumulation or the separate snow-report probability.
* The model predicts the chance of a report, the mixed share if wet, and the snow share of the remainder. Fit logistic terms and small residual networks to earlier out-of-sample predictions. Select neural weights separately using blocked development losses. Round cumulative probabilities to tenths of a percent before evaluating and mapping. At hours 1–48 show the majority type when the total reaches 10%, or “Unclear” if no type has a majority. Total probability controls opacity. The point chart and CSV keep the three individual probabilities below the display threshold too. Score all paired reports, including blank cells, against monthly station frequencies learned on the training years. Count multiple forecasts of the same event as pairs and resample by whole verifying week.
* At hours 1–3 compare two passes through a network trained on paired inputs. One has measured radar features from the forecast start. The second uses neutral values for those features. Their difference in log odds, bounded to ±4, can change the total probability while preserving the proportions by type. Set a separate gain at each lead using reductions in Brier and log losses during development. Missing radar leaves the original estimates intact. The overall type table includes this change on matched scans. The additional radar table compares the exact same observations with and without the adjustment.
* Six-hour snow probabilities start at hour 6. Two linked logistic regressions use all six hours of our own weather forecasts to estimate the probability of at least 0.1 inch of new snowfall and the conditional chance of reaching 0.5 inch. This keeps the larger threshold less likely. The map covers a moving window ending at the selected hour. Test skill uses historical station frequencies by month and time of day with sparse bins pulled toward regional frequencies. Only a few sites routinely report all six-hour windows, including dry weather. Treat these estimates as regional guidance.
* Neural networks trained on pairs of earlier scans can refine IR and radar motion estimates at hours 1–3. The 48-hour products instead estimate the chance of a measured radar return and its high-end intensity. A neighborhood uses the third highest 3 km base reflectivity sample within 20 km. P90 is a high quantile, so most observed values should fall below it. GLM probabilities refer to flashes within 40 km during a ten-minute window.
* Six-hour radar maps estimate the chance of reaching 35 or 45 dBZ in any of six hourly scans ending at the displayed hour. They use the same 20 km neighborhood definition. All six measurements must come from one radar. A missing scan disqualifies every window containing it. Five more hourly scans after midnight UTC allow a window to cross the date boundary. The six-hour chance must be at least as high as any constituent hourly chance. The 45 dBZ event is contained in the 35 dBZ event. A scan between hourly samples can miss the target entirely.
* Each optional product has a development check. The inventory on a given run is authoritative. A missing frame or a masked cell must never be decoded as zero. The data page separates the sample size and error measures for each source and shows where individual adjustments are active.

### Point forecasts and scores

Open [the point forecast](https://www.vibeprojects.us/static/plains-point.html) from the viewer for a specific position. It includes a time–height section, local times and a CSV download. The time zone comes from the selected cell. For direct queries, substitute a completed ten-digit UTC run for `RUN`.

```text
GET /api/runs?model=plains
GET /api/available/plains/RUN
GET /api/value/plains/RUN/24/temp_2m?lat=41.26&lon=-95.94
GET /api/plains/RUN/point?lat=41.26&lon=-95.94
GET /rendered/plains/RUN/observations.json
GET /rendered/plains/RUN/verification.json
```

The historical surface grid scores include the ground, precipitation and recent error components at station cells, plus any selected offshore response. They precede image, roadside, rural and rolling adjustments. Test those components on their own paired cases. For probability forecasts, positive Brier skill means lower average squared error than the named reference. When a weekly resampling interval includes zero, the sample may not establish an improvement. The independent USCRN check includes locations outside the training network.

### Training on the Mac and publishing on Vibe

The Mac is the training and historical verification host. Vibe collects observations and publishes a complete forecast each hour without a connection to the Mac or a language model. The online residual updates run there too. A training interruption leaves the deployed bundle and hourly service intact.

On the Mac use a private checkout with matching `pipeline/plains`, `pipeline/__init__.py`, `scripts/train_plains.sh` and static geography. The current training root is `~/plains-ai`. Run from there in Bash. Set up the isolated environment once on a new Apple silicon trainer.

```bash
mkdir -p data/plains
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.12.1 opencv-python-headless==5.1.0.95 tzfpy==2.2.0 \
    shapely pyshp pandas netCDF4 pyproj requests numpy scipy pillow psutil zstandard
ln -s ../../.venv data/plains/env
export VECLIB_MAXIMUM_THREADS=1
bash scripts/train_plains.sh help
```

Use the identical station order and observation files on both hosts. Verify SHA-256 sums of the packed surface years and balloon arrays after copying them. The static files in `data/plains` are `sites.json`, `footprint.wkb`, `topography.tif` and `mountain.npy`. Keep evaluation observations separate until the selection stages are frozen. When working from the original archives, collect each feed once on Vibe. Transfer the completed observations to the trainer and skip the corresponding download commands there. Each host needs its own Python environment.

For a transfer during training, stop the original process at a completed validation checkpoint and copy the entire member directory. Use the exact original arguments to `python -m pipeline.plains.training` with `--continue-run`. The loader verifies the training recipe and reproduces the stored validation loss before resuming. New checkpoints include the optimizer and random states. An older checkpoint without that state starts from its saved weights with a short learning rate warmup. The publication bundle uses the best validation weights and excludes the optimizer.

The monitor reads local copies of the three progress logs and score files in `data/plains/training/mac`. Preserve their trainer-relative paths. Copy the small holdout and test JSON summaries, calibration file and final report under the same tree as each stage finishes. No web request contacts the trainer.

On Vibe run in the repository as the service user. Keep the existing viewer environment. The extra CPU wheel, coordinate time-zone library and OpenCV live in a separate environment. Setup checks an active release without modifying it.

```bash
scripts/setup_plains.sh
scripts/train_plains.sh help
```

The one-time archive and replay are large. Use a low scheduling priority, cap the training CPUs and memory, keep only one downloader per public feed and leave spare RAM and disk for operational processing. A rebuild uses private directories under `data/plains/training/rebuild_*`. Set a fresh `PLAINS_PREFIX` to keep another experiment. These are separate, explicit stages. Wait for each prerequisite to succeed, check coverage logs and preserve the same archives and training prefix throughout.

```bash
(
    set -e
    export PLAINS_PREFIX=rebuild_
    for stage in history radar abi flashes clouds roads rural gust-history doppler-history buoy-history \
        anchor replay conditions daily-history interval-history range-history full adv third calibrate auxiliary tracking air \
        select-air select-doppler selection select-ocean select-immediate distribution sensors select-window select-ranges select-roads select-rural select-precip \
        select-gusts select-phase select-residual select-ground select-snow select-interval
    do
        nice -n 18 bash scripts/train_plains.sh "$stage"
    done
)
```

Inspect the development scores before freezing the candidate. The following stages use the held-out period. Do not repeatedly tune against those scores. A subsequent generation needs a new independent period. Use a unique version name for each bundle.

```bash
(
    set -e
    export PLAINS_PREFIX=rebuild_
    for stage in evaluation test-core test-columns test-doppler test-distribution test-interval test-motion \
        test-sensors test-window test-roads test-rural test-precip test-gusts test-phase test-ground test-snow
    do
        nice -n 18 bash scripts/train_plains.sh "$stage"
    done
    bash scripts/train_plains.sh package candidate-v1
)
```

The script never activates a candidate. Archived files are cached. If changing the observation contract, pack a new archive in a clean checkout. An updated upstream file may change historical reports. Preserve the original cache together with the release when identical samples matter. Back up `data/plains/releases`, `sites.json` if present, `footprint.wkb`, `topography.tif`, `mountain.npy`, `feedback` and the active symlink. The release manifest lists component digests and training periods. An unpinned preview bundle is rejected by the live publisher.

### Operating the hourly publisher

Install the checked bundle in `data/plains/releases`. The service reads `data/plains/active` once per new cycle. Validate a candidate in its own process before replacing that symlink atomically. Keep the previous target for rollback. The processing host needs current local Level II and GOES East caches. The existing WX web workers use only the viewer environment and read the numerical grids directly. They do not load PyTorch.

```bash
version=candidate-v1
data/plains/env/bin/python - "$version" <<'PY'
import os
import sys
from pathlib import Path
from pipeline.plains.release import Release

root = Path("data/plains")
path = root / "releases" / sys.argv[1]
bundle = Release.load(path)
if bundle.manifest["preview"] or bundle.manifest["version"] != path.name:
    raise SystemExit("Invalid live release")
tmp = root / f".candidate-{os.getpid()}"
tmp.symlink_to(path.relative_to(root))
tmp.replace(root / "active")
PY
sudo install -m 0644 systemd/weather-plains.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now weather-plains.service
```

The unit hides the site's data tree and explicitly mounts the Plains paths and the two raw observation cache paths. It does not run the unified GRIB scheduler. Its one-CPU quota, low priority and 3 GiB memory cap keep the workload bounded. Each cycle runs in a new process. Attempts start around minute 16 and retry around minutes 29 and 43 UTC. A successful cycle blocks further attempts for that hour. The service will skip a missed cycle. It checks time again before promotion. Numerical grids are renamed first and the completed map directory last. A run appears in the viewer only after all images are valid. Check the run’s `observations.json` when a short-range product is absent.

```bash
systemctl status weather-plains.service
journalctl -u weather-plains.service -n 60 --no-pager
readlink data/plains/active
cat data/plains/status.json
curl --fail 'http://127.0.0.1/api/runs?model=plains'
```

Map and numerical grid retention follow the viewer’s six visible runs. The separate two-run GRIB cache belongs to other models. Plains AI never reads it. Point feedback and cached station/balloon records have a separate 31-day retention, and local sensor snapshots have an eight-day retention. Bulk training archives and packaged versions are separate. To roll back, repeat the validation and symlink step with the prior version. Already published runs retain their original model version. To pause this model only, stop `weather-plains.service`. Its web routes and existing maps remain available.

### Regression checks

```bash
.venv/bin/python -m unittest tests.test_performance tests.test_regressions tests.test_plains -q
data/plains/env/bin/python -m unittest tests.test_plains -q
node tests/frontend.test.cjs
```

Independently decode a completed run after publication. This checks every map against the numerical inventory, domain and timestamps. It also checks missing values, physical relationships and accumulation windows.

```bash
run=$(find data/rendered/plains -mindepth 1 -maxdepth 1 -type d -name '??????????' -printf '%f\n' | sort | tail -n 1)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 18 data/plains/env/bin/python -m pipeline.plains.audit "$run" --full
```

Check the actual viewer on desktop and phone. Exercise model selection, the run picker, short and long forecast loops, cross-state point values, a location outside the footprint, a wind overlay, a profile and the forecast time series. Check the data page against the manifest for the selected run. The data page should remain useful before enough observations have arrived for live verification.
