# FART radar detail at hour 1

The [continental update](../fart-continental-reflectivity.md) extends the simulation beyond radar coverage. [Compare the old and new forecasts](https://www.vibeprojects.us/wx/static/fart-radar/continental.html) at hours 1–12. The earlier tracking and display experiments below explain how the radar component evolved.

[Drag the divider across the same storm near Augusta](compare.html) to compare the two forecasts, the starting scan and the later radar. The figures alongside each map use all common domestic grid cells.

**The storm tracking update passed its independent test.** In hours 1–3 the average error fell about 14% for composite reflectivity. The new forecast retained more of the local changes in strength that distinguish individual storm cores from broad uniform patches. Some stronger echoes were missed at individual grid cells. See the [independent results](#independent-test-of-storm-tracking) and [hour 1 maps](#tracking-individual-storm-bands).

## Radar coverage at the map edge

The pictures below compare two renderings of **one forecast**. The data are from the 17Z launch on December 24, 2026, valid at 18Z. The earlier 05Z storm-tracking figures and their archived receipts preserve the maps as issued. The later change to opacity leaves the numerical scores in this report unchanged.

![Base reflectivity at F01 with bright radar outlines on the left and cleaned coverage edges on the right](coverage-17z-base_echo.png)

[Composite comparison](coverage-17z-reflectivity.png) · [1 km comparison](coverage-17z-refl_1km.png) · [Renderer details](../plains.md#reflectivity-at-radar-coverage-limits)

Two effects made individual radar footprints visible. The renderer drew hatch marks over missing columns. The forecast itself could also produce a narrow echo band where too little of the surrounding radar history was available. That second effect was most pronounced on the base sweep beyond the multi-elevation mosaic. The new display removes the hatching from all three reflectivity maps and fades returns in areas with incomplete coverage. An intense echo extending into well-sampled cells keeps its color. The map makes no estimate beyond the radar field, so a widespread system can still end along a curved coverage limit.

**Display check.** We re-rendered 273 maps from the seven available issues at 10Z, 11Z and 13Z–17Z. For F01 of the base sweep, we counted web pixels with less than 99% coverage in a 25 × 25 native-cell window, no composite column and no launch echo of at least 5 dBZ in a 15 × 15 window. Of 773,430 such pixels, 631,005 were colored before the change and 1,073 retained any opacity afterward. Across all 12 forecast hours and all three layers, the 111,520,920 pixels with a full 51 × 51 native-cell window kept their original appearance. The 21 compressed numerical fields had identical hashes before and after. Every displayed F00 return stayed visible.

These counts measure a display change. Some edge forecasts can be real weather. New rain can form in initially clear air, and the values shown at a point can exceed the shading near the limit of a scan. Evaluate future changes to the forecast itself against independently measured radar, using the stored fields and coverage masks.

## First public run with storm tracking

The change went live with the December 24, 2026 05Z run. The [Monitor](https://www.vibeprojects.us/wx/monitor#plains-status) links to the newest available hour 1. The [regular FART viewer](https://www.vibeprojects.us/wx/?view=models&model=plains&param=reflectivity&fxx=1) prefers the most recent complete run. Choose the run marked **Updating** to watch it build. Desktop and phone both loaded hour 1 as it arrived and kept the map at the selected zoom. Base, 1 km and composite reflectivity used 3,328 × 1,976 images for both hours.

The comparison uses the same [initial scan](05z-launch.png), weather inputs, viewer, colors and zoom for both forecasts. The launch screenshots were identical. The public forecast reached hour 12 at 05:28:42 UTC. The previous version finished privately at 05:30:55 UTC. We saved both sets of maps before 06Z, the first time being predicted.

| Previous version, private forecast | Storm tracking, public forecast |
|---|---|
| ![05Z hour 1 with the earlier method](05z-hour-1-original.png) | ![05Z hour 1 with tracked echoes](05z-hour-1-tracked.png) |

In this launch, average contrast between neighboring composite radar cells near echoes was 3.83 dBZ. At hour 1 the previous version had 0.91 dBZ of contrast and the public version had 3.12 dBZ. That works out to 24% and 82% of the launch value, respectively. These [whole-map measurements](05z-contrast.csv) describe the amount of detail. The radar observations at the forecast time are needed to check where and when the echoes occurred.

### Verification at 06Z

![The 05Z hour 1 forecast with tracking, previous version, NEXRAD and HRRR over the Southeast](../fart-verification-20261223/first-05z.png)

The observed 06Z composite was available over 667,381 matching U.S. cells. Tracking reduced mean absolute error from 3.08 to 2.42 dBZ on these cells. At 35 dBZ it cut the number of false alarms by 8,676 but missed an additional 3,504 cells. Neighborhood agreement improved at all three thresholds. The largest gain came at 45 dBZ, where precise placement was still difficult. Four out of five forecasts at that strength were false alarms at the exact cell.

| Composite reflectivity | Previous version | Tracking | HRRR |
|---|---:|---:|---:|
| 20 dBZ exact CSI | 0.614 | 0.626 | 0.500 |
| 35 dBZ exact CSI | 0.360 | 0.350 | 0.194 |
| 45 dBZ exact CSI | 0.022 | 0.098 | 0.064 |
| 20 dBZ neighborhood score | 0.855 | 0.909 | 0.834 |
| 35 dBZ neighborhood score | 0.686 | 0.780 | 0.615 |
| 45 dBZ neighborhood score | 0.079 | 0.679 | 0.528 |

All forecasts started at 05Z. The first hour gave FART a recent radar observation to track. These scores describe one hour and one weather pattern.

### The first three hours

[Compare the first three forecast hours across the Southeast](../fart-verification-20261223/early-05z.png). The two versions of FART used the same observations. Each row shows the same valid time and common coverage across all four maps.

Across 1,990,220 matching U.S. grid locations and times, the mean absolute error fell 14%, from 3.29 to 2.82 dBZ. At 35 dBZ the tracking version made 7,285 fewer false alarms and missed 2,227 more cells. Its exact grid score changed very little. The area covered by storms within 33 km squares agreed better with radar.

At 45 dBZ, storm tracking detected 540 of the 6,807 observed cells, up from 285. By hour 3 it caught only 29 of 2,180 such cells and forecast another 423 in the wrong places. The sharper image gives a better impression of the rain bands than of the exact location and strength of individual storm cores.

### Across all 12 hours of the 05Z run

[Compare hours 1, 3, 6, 9 and 12 on the same map](../fart-verification-20261223/series-05z.png) or [explore all hourly scores online](https://www.vibeprojects.us/wx/static/fart-radar/hours.html). The two FART forecasts were complete through hour 12 before the 06Z observations. The maps label the previous method as a private forecast.

Errors below are composite mean absolute errors in dBZ, with negative values clipped to zero. Lower is better. CSI measures exact-cell overlap at 35 dBZ. The fractions skill score (FSS) compares coverage in 33 km squares at the same threshold. Higher is better for both. The totals combine the underlying counts and areas across all matched hours.

| Hours | Previous error | Tracking error | Previous CSI | Tracking CSI | Previous FSS | Tracking FSS |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3.08 | 2.42 | 0.360 | 0.350 | 0.686 | 0.780 |
| 1–3 | 3.29 | 2.82 | 0.290 | 0.289 | 0.634 | 0.707 |
| 4–6 | 3.87 | 3.78 | 0.079 | 0.091 | 0.261 | 0.316 |
| 7–12 | 4.59 | 4.53 | 0.047 | 0.045 | 0.141 | 0.139 |
| 1–12 | 4.08 | 3.91 | 0.144 | 0.142 | 0.398 | 0.419 |

[Hourly scores](05z-radar.csv) · [Totals by period](05z-summary.csv) · [Comparison times and grid hashes](05z-evidence.csv)

Across 7,903,226 paired composite cells and times, tracking reduced the mean absolute error by about 4%. Most of the improvement was in the first three hours. Neighborhood agreement improved through hour 6. The two methods both had poor placement at hours 7–12.

### The 02Z, 03Z and 04Z launches

These [earlier maps](../fart-verification-20261223/series-02z.png) reverse the roles. The original method was public. We reconstructed the tracking forecast separately using observations available to each launch. The replays for 02Z hours 1 and 2 and for 03Z hour 1 finished after their valid time. The remaining 33 replay hours finished ahead of their valid time. The 36 pairs sample 14 overlapping times, so they do not represent 36 independent weather events.

| Hours | Previous error | Tracking error | Previous CSI | Tracking CSI | Previous FSS | Tracking FSS |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3.42 | 2.69 | 0.411 | 0.387 | 0.750 | 0.817 |
| 1–3 | 3.56 | 3.05 | 0.343 | 0.314 | 0.703 | 0.739 |
| 4–6 | 3.45 | 3.39 | 0.066 | 0.104 | 0.208 | 0.345 |
| 7–12 | 4.35 | 4.31 | 0.085 | 0.089 | 0.243 | 0.256 |
| 1–12 | 3.93 | 3.76 | 0.169 | 0.167 | 0.451 | 0.474 |

[Hourly scores](02z-04z-radar.csv) · [Totals by period](02z-04z-summary.csv) · [Comparison times and grid hashes](02z-04z-evidence.csv)

The earlier launches also showed smaller errors and better neighborhood coverage with tracking. Exact placement at 35 dBZ fell over the first three hours and then improved slightly. These repeated comparisons share storms, verification times and observation sites.

## How much detail survived the first hour?

We saved the initial and hour-one radar grids from 12 consecutive launches on December 24, from 05Z through 16Z. Contrast is the mean absolute difference between horizontally or vertically adjacent cells when at least one reaches 10 dBZ. Negative values count as zero. The percentages divide each hour-one contrast by that launch’s starting contrast. They measure texture, not forecast accuracy.

| Radar field | Lowest | Median | Highest |
|---|---:|---:|---:|
| Composite | 80.5% | 82.8% | 84.7% |
| Base | 69.3% | 74.9% | 76.4% |
| 1 km | 73.6% | 74.9% | 76.2% |

[Contrast and grid hashes](contrasts.csv) cover the wider map. The recorded image times are file modification times. The 12Z run was interrupted after hour 49 and withdrawn. Its two early frames were preserved. For 16Z we also [retrieved all six images from the public site](16z-public-check.csv) at 16:31 UTC, before verification, and matched the hashes again after that forecast finished.

### Is the forecast better than leaving radar still?

We compared each public hour-one field with repeating its initial scan unchanged. Both were checked against the same later NEXRAD observations at domestic grid cells. [First-hour errors and event counts](first-hours.csv) include composite and 1 km radar. The base layer has a texture check only in this sample.

| Radar field | Method | Cell and hour pairs | Mean absolute error | CSI at 35 dBZ | FSS at 35 dBZ |
|---|---|---:|---:|---:|---:|
| Composite | Repeat F00 | 7,914,230 | 3.26 dBZ | 0.233 | 0.617 |
| Composite | FART at F01 | 7,914,230 | 2.72 dBZ | 0.334 | 0.770 |
| 1 km | Repeat F00 | 5,399,305 | 2.98 dBZ | 0.150 | 0.553 |
| 1 km | FART at F01 | 5,399,305 | 2.87 dBZ | 0.219 | 0.676 |

The composite forecast beat a stationary scan on all three measures in each of the 12 starts. At 1 km, the forecast improved average error in 10 of 12 starts and improved both event scores in all 12.

### Is the forecast better than moving existing echoes?

The motion reference moves the launch scan using the motion estimated from the previous 20 minutes. We compare only cells with a usable motion estimate, initial observation, forecast and later observation. That restriction changes the sample from the table above. The first row pools the hour-one forecasts from the 12 consecutive runs. The other rows follow the single 05Z forecast.

| Sample | Motion CSI at 20 dBZ | FART CSI at 20 dBZ | Motion CSI at 35 dBZ | FART CSI at 35 dBZ |
|---|---:|---:|---:|---:|
| 12 starts, hour 1 | 0.550 | 0.585 | 0.298 | 0.335 |
| 05Z, hours 1–3 | 0.546 | 0.589 | 0.272 | 0.290 |
| 05Z, hours 4–6 | 0.421 | 0.388 | 0.154 | 0.101 |
| 05Z, hours 7–12 | 0.363 | 0.270 | 0.117 | 0.067 |

Across the 12 first hours, FART beat moving the scan alone at both thresholds. In the single 05Z run, the motion reference led from hour 4 onward. The model’s estimates of new and fading echoes still need work beyond the early forecasts.

### Did the forecast anticipate new or fading echoes?

An appearance requires both the initial and moved scans below 5 dBZ, then at least 20 dBZ in the forecast or observation. A disappearance requires both starting estimates at or above 20 dBZ, then a value below 20 dBZ. A hit means the forecast and observation agree on that change at the same cell. Each count describes cells and forecast hours. A misplaced band can produce many apparent changes without a storm forming or dissipating.

| Sample | Change | Observed cells | Predicted cells | Correct cells | Observed changes caught | Predictions correct |
|---|---|---:|---:|---:|---:|---:|
| 12 starts, hour 1 | Appearance | 32,402 | 15,209 | 6,064 | 18.7% | 39.9% |
| 12 starts, hour 1 | Disappearance | 114,808 | 7,081 | 4,612 | 4.0% | 65.1% |
| 05Z, hours 1–3 | Appearance | 11,033 | 3,783 | 1,549 | 14.0% | 40.9% |
| 05Z, hours 1–3 | Disappearance | 24,542 | 1,810 | 1,088 | 4.4% | 60.1% |
| 05Z, hours 4–6 | Appearance | 27,154 | 1,423 | 555 | 2.0% | 39.0% |
| 05Z, hours 4–6 | Disappearance | 28,542 | 27,967 | 9,789 | 34.3% | 35.0% |
| 05Z, hours 7–12 | Appearance | 51,446 | 2,735 | 1,660 | 3.2% | 60.7% |
| 05Z, hours 7–12 | Disappearance | 37,816 | 87,858 | 33,316 | 88.1% | 37.9% |

The first-hour forecasts caught fewer than one in five appearances and one in twenty disappearances. By hours 7–12 of the 05Z forecast, they predicted more than twice as many disappearances as occurred. This is one reason the eastern rain band faded too quickly in that run.

[Motion, appearance and disappearance counts](echo-changes.csv) include both radar heights and the 20 and 35 dBZ tests. All comparisons here were diagnostic. The production networks and settings stayed fixed during verification.

## First experiment

**The first reconstruction was held back.** Its sharper appearance and lower average error did not carry over to all the required neighborhood tests. The [662 paired radar cases](anomalies-check.csv) cover 345 dates at 106 sites. At 35 dBZ, moving the initial composite echoes without changing their strength scored 0.262 for neighborhood agreement. The replay scored 0.208.

These WX Viewer screenshots show the Georgia and South Carolina border on December 24, 2026 UTC. They use the same center, zoom, composite reflectivity scale and city readouts. The replay uses the same 02Z launch data as the original forecast. The readouts come from each map’s own grid.

| 02Z forecast valid at 03Z | |
|---|---|
| Published hour 1 | Sharper replay of hour 1 |
| ![Published F01 centered near Augusta](02z-hour-1-original.png) | ![Replay F01 centered near Augusta](02z-hour-1-replay.png) |
| Initial scan at 02Z | Next run’s initial scan at 03Z |
| ![Observed at launch](02z-launch.png) | ![Observed an hour later](03z-observations.png) |

The replay retains breaks in the echo field and more of the intense band southwest of Augusta. Both forecasts keep too much echo around Atlanta. This was a **retrospective replay**. Only the original hour 1 map was publicly available before 03Z.

## Scoring against radar

The table covers 667,084 domestic 3 km cells with both forecasts and a usable observation. It uses full NEXRAD volumes centered within seven minutes of 03Z. The viewer’s 03Z launch image above uses observations received by the forecast cutoff, so its samples can differ slightly from the verification scans. Values below zero count as zero for the absolute error and contrast calculations. Contrast is the mean absolute difference between horizontally or vertically adjacent valid cells where at least one is at or above 10 dBZ.

| Measure | Published | Replay |
|---|---:|---:|
| Mean absolute error, dBZ | 3.57 | 2.92 |
| Contrast, dBZ, observed 3.99 | 0.90 | 2.97 |
| 20 dBZ critical success index | 0.553 | 0.582 |
| 35 dBZ critical success index | 0.425 | 0.416 |
| 45 dBZ critical success index | 0.020 | 0.097 |
| 20 dBZ fractions skill score, 33 km | 0.811 | 0.867 |
| 35 dBZ fractions skill score, 33 km | 0.776 | 0.826 |
| 45 dBZ fractions skill score, 33 km | 0.093 | 0.600 |

Critical success index measures exact grid matches and penalizes misses and false alarms. Fractions skill score compares the fraction of each neighborhood above the threshold. Higher values are better for both. The replay improved neighborhood agreement at all three thresholds here. It lost some exact matches at 35 dBZ. At 45 dBZ it detected 15% of observed cells, and 79% of the cells forecast above that threshold were false alarms. Small features remain particularly uncertain.

This is one example from one night. It is separate from the geographic validation used to decide whether the radar change can be released. The numerical comparison comes from the [paired grid statistics](02z-hour-1.csv).

## Tracking individual storm bands

The second method samples each projected trajectory from the launch observations once. It preserves more of the differences between neighboring cells within a band. The neural forecast still controls intensity changes, including the appearance of echoes in initially clear areas. The weight given to the initial radar declines with time. Only the predicted reflectivity changes. The viewer uses the same 3 km grid and colors.

| Published F01 | Second replay of F01 | Observations at 03Z |
|---|---|---|
| ![Original forecast near Augusta](02z-hour-1-original.png) | ![Tracked storm bands in the second replay](02z-hour-1-tracked.png) | ![Next launch radar near Augusta](03z-observations.png) |

For the [same 667,084 composite radar pairs](02z-hour-1-tracked.csv), mean absolute error fell from 3.57 to 2.80 dBZ. Mean absolute differences between adjacent cells near echoes increased from 0.90 to 3.29 dBZ. The observations measured 3.99 dBZ. The 33 km neighborhood scores improved at all three thresholds. Exact placement at 35 dBZ suffered, with the critical success index dropping from 0.425 to 0.394. At 45 dBZ the hit rate rose from 3.7% to 17.3%, still missing most of those intense returns.

The settings were selected on 1,034 radar cases from 2025 and frozen on December 24, 2026 at 04:00 UTC. The forecast over Augusta above is a retrospective example and had no role in choosing the settings.

## Independent test of storm tracking

We chose three additional radar sites for each test date before looking at the observed storms. The selection kept radar sites at least 480 km apart on each date and excluded the original test site's nearby dates. Of 1,041 scheduled cases, 1,004 had the required scans. They cover 347 dates in 2026 and 106 radars. Cases on the same date may share a weather system. We resampled entire weeks to estimate uncertainty. Every hour from 1 to 12 had at least 78 cases.

| Composite reflectivity in hours 1–3 | Previous version | Storm tracking | Motion only |
|---|---:|---:|---:|
| Mean absolute error, dBZ | 3.56 | 3.07 | — |
| Contrast, dBZ | 0.81 | 3.48 | — |
| 20 dBZ, exact grid CSI | 0.315 | 0.330 | 0.331 |
| 35 dBZ, exact grid CSI | 0.300 | 0.283 | 0.238 |
| 20 dBZ, 33 km neighborhood score | 0.605 | 0.701 | 0.764 |
| 35 dBZ, 33 km neighborhood score | 0.634 | 0.730 | 0.732 |

Observed contrast was 5.32 dBZ in these cases. Motion alone was competitive early. It scored higher on both early neighborhood measures. Across all 12 hours, tracking beat motion alone on composite CSI at 20 dBZ (0.210 versus 0.154) and at 35 dBZ (0.162 versus 0.111). The paired 95% interval for the improvement at 20 dBZ was +0.020 to +0.104. In hours 7–12, the 20 dBZ CSI was only 0.087. The exact placement of individual late storms remains unreliable.

The test also measured new echoes and dissipation. When both the starting radar and simple motion forecast were below 5 dBZ, the new forecast found 14,596 of 106,865 observed 20 dBZ returns, or 13.7%. Only 39.2% of those forecasts for new echoes verified at the exact time and cell. It correctly identified 49.5% of cells where echoes faded below 20 dBZ despite both the initial and moving echoes exceeding that threshold. Counts refer to grid cells, not individual storms.

The [full matched scores](track-check.csv) include composite, 1 km and base reflectivity. The [four-panel comparison](../fart-verification-20261223/dec24-first-hour.png) puts the replay alongside the issued map, observations and HRRR. The comparison is separate from the test that selected the release. All fitting and selection used observations and FART's own forecasts.

### Can we improve exact placement of stronger echoes?

We tested 100 combinations of early intensity and detail settings on 257 development cases from 2025. The aim was to improve the 35 dBZ CSI by at least 0.010 while preserving local contrast, mean error and neighborhood agreement. Of the 32 settings that preserved the other scores within the specified limits, the best improved CSI by 0.0076. The storm tracking settings stayed unchanged. This experiment used no additional 2026 test cases.

## Growth 3 with additional training radars

**Growth 3 was held back.** The Mac trained two networks for 9,000 steps each, using 7,547,837 samples from 4,914 radar cases. Of 3,460 additional locations and times, 3,275 had the required scans. These add weather from farther away on the same 2020–2024 dates. The best checkpoints were at step 1,500 of each network. Three groups of 2025 cases determined the tracking settings. We froze those settings and weights at 05:50:17 UTC on December 24.

The [paired test](expanded-check.csv) used 328 reserved cases at 97 radars. Both models were scored on the same cells. The new test sites differ from the sites in the 1,004-case test, so comparisons should use the two columns below.

| Composite reflectivity | Public storm tracking | Growth 3 |
|---|---:|---:|
| Hours 1–3 mean error, dBZ | 3.28 | 3.39 |
| Hours 1–3 contrast, observed 4.74 dBZ | 3.27 | 2.95 |
| Hours 1–3, 35 dBZ neighborhood score | 0.691 | 0.707 |
| Hours 7–12, 20 dBZ exact CSI | 0.131 | 0.032 |
| Hours 7–12, 20 dBZ neighborhood score | 0.370 | 0.094 |

The small gain in early 35 dBZ neighborhood agreement came with more smoothing and a large loss of skill later. At hours 7–12 the public forecast found 7,324 of 51,425 cells reaching 20 dBZ. Growth 3 found 1,855. Both were particularly weak on strong echoes that far out. Of 5,749 cells reaching 35 dBZ, storm tracking hit one, and Growth 3 missed all of them. Exact matches require the right time and 3 km cell. These results do not support using the late radar maps to locate individual storm cores.

## Later storm intensity

**The public settings stayed in place.** A separate test kept the approved storm tracking weights and the first three forecast hours fixed. It examined how much evidence the networks should require to forecast moderate and strong echoes later in a run. The test used only 2025 radar cases. It did not use operational model comparisons.

Three of 30 settings met the initial criteria on 1,034 development cases. We chose one and locked it at 05:57:51 UTC before gathering the next two sets of observations. The candidate gradually reduced probability thresholds after hour 3, reaching a 20% reduction near 20 dBZ and a 15% reduction near 35 dBZ by hour 8. Each model used the same observation footprint.

The [additional 686 cases](late-screen.csv) cover 357 dates. The radar locations are separate from those in the initial development sample for those dates. The 347 cases at hours 7–12 gave the following results. The intervals resample whole weeks of launch dates 3,000 times and describe the change from the public version.

| Hours 7–12 | Public | Candidate | 95% interval for change |
|---|---:|---:|---:|
| 20 dBZ CSI | 0.0912 | 0.1193 | +0.0095 to +0.0525 |
| 20 dBZ neighborhood score | 0.2651 | 0.3224 | +0.0130 to +0.1246 |
| 35 dBZ CSI | 0.0128 | 0.0124 | −0.0032 to +0.0001 |
| 35 dBZ neighborhood score | 0.0597 | 0.0588 | −0.0222 to +0.0008 |

The candidate improved the 20 dBZ scores. There was no convincing improvement for stronger echoes. Mean absolute error rose from 3.12 to 3.26 dBZ at these leads. The full 12-hour neighborhood score at 35 dBZ fell from 0.252 to 0.245, beyond the allowed loss of 0.005. The trial stopped at this step. No settings were adjusted after the check and no further 2026 test cases were consumed.
