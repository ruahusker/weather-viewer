# FART and HRRR against observed weather

**FART’s short-range advantage at airports did not carry over to the independent climate stations.** Its 24-hour precipitation errors at airports were close to HRRR’s on average. It forecast light precipitation over too much area and reached the one-inch threshold too infrequently. The radar comparison uses separate observations of echoes aloft.

The historical tests describe the national FART core in service on December 23, 2026 (`fart-conus-core-1`). The sections on published forecasts identify the separate launches and radar methods. A change in weights, sensors or local corrections can change the results. This is an offline comparison. HRRR data and scores are kept outside the FART publisher, feedback store and Mac training workflow. Only measurements and FART’s own prior predictions were used for learning.

## Temperature

Each number is the average absolute error in °F. Lower is better. At each lead the two forecasts have the same issue time, verification time and station. Missing reports are excluded from both.

| Lead | ASOS pairs | FART | HRRR | Independent pairs | FART | HRRR |
|---|---:|---:|---:|---:|---:|---:|
| 1 h | 31,315 | 1.13 | 1.70 | 6,270 | 2.44 | 2.19 |
| 6 h | 31,334 | 2.12 | 2.30 | 6,271 | 2.88 | 2.61 |
| 12 h | 31,308 | 2.59 | 2.58 | 6,268 | 3.32 | 2.90 |
| 24 h | 31,323 | 2.98 | 2.79 | 6,268 | 3.58 | 3.12 |
| 48 h | 31,340 | 4.03 | 3.35 | 6,262 | 4.58 | 3.54 |

The airport comparison includes 655 ASOS stations. FART can use their earlier reports at initialization. The independent check includes 130 [NOAA U.S. Climate Reference Network sites](https://www.ncei.noaa.gov/products/land-based-station/us-climate-reference-network). Their observations were excluded from FART inputs and fitting. This independence applies to FART. No assumption about HRRR’s assimilation of individual instruments is required.

The median distance from a reference station to a cataloged FART surface input was 30.8 km. At 28 reference stations at least 50 km away, the 48-hour errors were 5.44°F for FART and 3.70°F for HRRR. This smaller group also differs in geography and terrain. Distance alone cannot explain the gap.

**Nebraska, Iowa, Kansas and Missouri** contributed 72 airport sites and 10 independent sites. At airports, 24-hour errors were 2.97°F and 2.76°F respectively. The 48-hour errors were 4.70°F and 3.27°F. At independent sites in these states the errors were 3.24°F and 3.11°F at 24 hours, then 4.99°F and 3.43°F at 48 hours. At both networks the 24-hour regional differences were within sampling uncertainty.

### Dew point and sustained wind at airports

| Lead | Dew point FART °F | HRRR °F | Wind FART mph | HRRR mph |
|---|---:|---:|---:|---:|
| 1 h | 1.09 | 1.87 | 2.13 | 2.71 |
| 6 h | 2.19 | 2.58 | 2.69 | 2.90 |
| 12 h | 2.69 | 2.94 | 2.84 | 2.97 |
| 24 h | 3.15 | 3.29 | 3.07 | 3.12 |
| 48 h | 4.31 | 4.02 | 3.41 | 3.37 |

FART had smaller average dew point and wind speed errors through 12 hours. The 24-hour differences and the 48-hour wind difference were within sampling uncertainty. [Full paired errors, bias, sample sizes and intervals](fart-verification-20261223/surface-errors.csv) include the four states separately.

## Precipitation

### How much fell over the entire period?

The table shows mean absolute error in inches of liquid precipitation since the start of the forecast. A station needs a measured amount in every hour of the accumulation window. This keeps a missed report from turning into a dry hour.

| Period | ASOS pairs | FART | HRRR | Independent pairs | FART | HRRR |
|---|---:|---:|---:|---:|---:|---:|
| 6 h | 30,472 | 0.023 | 0.024 | 6,026 | 0.026 | 0.025 |
| 12 h | 30,044 | 0.048 | 0.048 | 6,003 | 0.055 | 0.051 |
| 24 h | 28,888 | 0.088 | 0.088 | 5,962 | 0.102 | 0.093 |
| 48 h | 27,874 | 0.164 | 0.160 | 5,847 | 0.181 | 0.167 |

The differences at airports were within sampling uncertainty at all four periods. At independent sites the average advantage for HRRR was 0.008 inch over 24 hours and 0.014 inch over 48 hours. FART’s smoother field had a lower root-mean-square error in this sample. Smoothing can reduce the penalty for a misplaced storm while obscuring intense local rain.

### Did it put precipitation in the right place at the right hour?

Here the event is **at least 0.01 inch during the final hour only**. Detection is the fraction of measured events forecast. The false alarm ratio is the fraction of forecast events that failed to occur. The critical success index (CSI) divides hits by hits plus misses plus false alarms. It ignores correct dry forecasts and ranges from 0 to 1. Higher CSI is better.

| Lead | Observed wet hours | FART detection | HRRR detection | FART false alarms | HRRR false alarms | FART CSI | HRRR CSI |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 h | 1,654 | 75% | 61% | 43% | 25% | 0.480 | 0.509 |
| 6 h | 1,565 | 66% | 51% | 68% | 45% | 0.277 | 0.360 |
| 12 h | 1,654 | 64% | 50% | 72% | 48% | 0.244 | 0.341 |
| 24 h | 1,521 | 61% | 49% | 76% | 54% | 0.211 | 0.315 |
| 48 h | 1,421 | 43% | 43% | 83% | 61% | 0.137 | 0.257 |

### Heavy precipitation

Among **730** complete 24-hour airport cases with at least one inch, FART’s expected amount reached one inch in **100** cases. HRRR reached it in **337**. FART also made 79 false alarms at that threshold and HRRR made 495. The resulting CSI was 0.124 and 0.275 respectively. At independent stations, 37 of 208 such events were detected by FART and 85 by HRRR.

FART’s expected amount multiplies the chance of a wet hour by the estimated amount conditional on a wet hour. This can put small amounts over a large region even if most locations stay dry. For example, at forecast hour 24 the predicted average probability of a wet hour at airports was 5.01% and the measured frequency was 4.92%. An average probability close to the observed frequency still allows large placement errors.

[Amount errors and intervals](fart-verification-20261223/rain-amounts.csv) cover hourly and accumulated amounts. [Event counts at several thresholds](fart-verification-20261223/rain-thresholds.csv) use the same amount thresholds on both forecasts. [Probability results](fart-verification-20261223/rain-probability.csv) use a separate 50% decision rule on FART’s probability field. The Brier score is the mean squared error of a probability against a zero or one observation. Its reference here is the event rate on the same sample. AUC measures how often a wet case ranks above a dry case, giving half credit for ties. HRRR is ranked by its amount alone.

## Simulated reflectivity and actual radar echoes

**At one hour, FART was better at locating existing echoes in this replay. The result weakened by hours two and three.** The FART version in this replay moved observed echoes according to their recent motion. Its composite shows the strongest return overhead. A separate map samples 1 km above ground. HRRR predicts reflectivity from its simulated atmosphere. Both are scored against later measurements, never against each other as truth. An echo aloft is different from water collected in a gauge.

### First historical sample

These are 3 km grid-cell critical success indices. Higher is better. The interval describes the paired difference in composite CSI, with positive numbers favoring FART. Cells with missing observations or either forecast missing were omitted from both scores.

| Lead | Threshold | Composite FART | Composite HRRR | 95% interval for difference | 1 km FART | 1 km HRRR |
|---|---:|---:|---:|---:|---:|---:|
| 1 h | 20 dBZ | 0.420 | 0.265 | +0.074 to +0.237 | 0.341 | 0.192 |
| 2 h | 20 dBZ | 0.292 | 0.233 | −0.026 to +0.126 | 0.212 | 0.149 |
| 3 h | 20 dBZ | 0.192 | 0.225 | −0.109 to +0.038 | 0.120 | 0.127 |
| 1 h | 35 dBZ | 0.150 | 0.084 | +0.026 to +0.106 | 0.092 | 0.050 |
| 2 h | 35 dBZ | 0.083 | 0.100 | −0.074 to +0.023 | 0.051 | 0.109 |
| 3 h | 35 dBZ | 0.058 | 0.073 | −0.042 to about 0 | 0.010 | 0.015 |

At one hour we could compare 575,549 composite grid cells on 49 dates. Of 6,178 cells at or above 35 dBZ, FART identified 22% and HRRR identified 12%. Of their predicted 35 dBZ cells, 68% and 76% respectively were false alarms. Small or displaced storms are hard to match exactly. Allowing credit for the right fraction of a 33 km square above 35 dBZ, FART scored 0.581 and HRRR 0.397 at one hour. Those scores changed to 0.357 and 0.433 at two hours.

The separate **central Plains** sample around 12 radars gave FART and HRRR 35 dBZ composite CSI values of 0.177 and 0.066 at one hour, 0.117 and 0.045 at two hours, then 0.089 and 0.035 at three hours. The three-hour difference was within sampling uncertainty. The radar circles can extend outside Nebraska, Iowa, Kansas and Missouri.

[Scores and counts for both heights, both samples and all three thresholds](fart-verification-20261223/historical-radar.csv) include 45 dBZ. Both forecasts missed most of those small, strong echoes. The number of independent storms is much smaller than the count of grid cells.

### Wider radar sample

We repeated the motion replay at eight preselected radars per date, keeping radar centers at least 290 km apart within a date. The 392 scheduled site and date pairs covered 106 radars on the **same 49 dates**. Nine lacked a usable launch scan and one lacked targets. Each lead has its own matched sample. We kept these results separate from the first sample because the dates overlap.

All three forecasts must cover the same measured cell. The stationary forecast leaves the initial radar scan unchanged. The last column is the 95% interval for FART minus HRRR, resampling the 49 issue dates 5,000 times and keeping all sites for each date together.

| Lead | Threshold | Site and date pairs | FART CSI | HRRR CSI | Stationary CSI | Difference interval |
|---|---:|---:|---:|---:|---:|---:|
| 1 h | 20 dBZ | 380 | 0.433 | 0.307 | 0.341 | +0.106 to +0.146 |
| 2 h | 20 dBZ | 378 | 0.308 | 0.251 | 0.253 | +0.029 to +0.085 |
| 3 h | 20 dBZ | 379 | 0.225 | 0.254 | 0.188 | −0.066 to +0.009 |
| 1 h | 35 dBZ | 380 | 0.262 | 0.159 | 0.170 | +0.046 to +0.164 |
| 2 h | 35 dBZ | 378 | 0.169 | 0.168 | 0.115 | −0.052 to +0.047 |
| 3 h | 35 dBZ | 379 | 0.107 | 0.167 | 0.077 | −0.118 to −0.016 |
| 1 h | 45 dBZ | 380 | 0.062 | 0.045 | 0.033 | −0.003 to +0.033 |
| 2 h | 45 dBZ | 378 | 0.024 | 0.046 | 0.033 | −0.053 to +0.005 |
| 3 h | 45 dBZ | 379 | 0.009 | 0.047 | 0.021 | −0.067 to −0.012 |

At 35 dBZ, FART detected 39% of the observed cells in hour one and 16% in hour three. The share of its forecast cells that were false alarms rose from 56% to 76%. HRRR detected 21% and 23%, with false alarm ratios of 61% and 63%. In 33 km neighborhoods, FART and HRRR scored 0.710 and 0.529 at one hour, then 0.375 and 0.547 at three hours. The later losses are especially pronounced for strong returns. This comparison measures the original motion forecasts. The new echo evolution model needs separate verification against subsequent scans.

The [wider radar scores](fart-verification-20261223/supplement-radar.csv) include the 1 km layer, event counts, false alarms, and paired intervals against both comparison forecasts. The [sampling calendar](fart-verification-20261223/supplement-schedule.csv) marks usable site and lead combinations with 1 and unavailable ones with 0.

### What the replay measures

- Before retrieval, we assigned two randomly ordered radars nationwide and a separate central Plains radar to each of 49 dates. All 49 regional cases and 95 of 98 national cases yielded matched composite samples. Three national cases lacked a complete starting or verifying scan. No replacement dates were chosen.
- Each replay applies the FART motion calculation to a single radar. It starts from the latest eligible complete multi-elevation scan and two low-level sweeps about 20 minutes apart, all finished by issue time. No future scans enter the projection. We used [NOAA NEXRAD Level II measurements](https://registry.opendata.aws/noaa-nexrad/) within 15–141 km of each radar. The middle of each verifying volume falls within seven minutes of the valid hour. Coverage at 1 km differs from the composite because the beam rises with distance.
- The two [HRRR GRIB fields](https://www.nco.ncep.noaa.gov/pmb/docs/grib2/grib2_doc/grib2_table4-2-0-16.shtml) are REFC for the full column and REFD at 1,000 m above ground. We checked the field, level, units and time before sampling the nearest native grid point. Each forecast and target shares the same location and valid hour.
- The fractions skill score (FSS) ranges from 0 to 1 and rewards a close match in nearby echo coverage. For each 11 × 11 square with at least 90% common coverage, we calculated forecast and observed fractions. We divided twice the sum of their products by the sum of both squared fractions. We grouped all locations from a date together in 5,000 paired resamples. An interval requires at least ten dates containing events and 4,750 usable resamples.
- A single radar can miss incoming storms at its edges. Conversely, FART and the verifying scan share the same instrument and signal processing, so persistent ground returns or radar artifacts can inflate apparent skill. This sample measures short-range motion over observed areas. It provides no basis for inferring deterministic reflectivity skill beyond hour 3, or for treating echo probabilities as simulated dBZ.

## December 23 as published

The December 23 23Z FART maps were captured from the website's numerical grids before their verifying times. They used the original three-hour motion forecast. The first-hour forecast located more of the 35 dBZ echoes than HRRR did. By the third hour FART had too many false alarms and missed more of the observed cells. Both scores below increase with skill. The scores cover all comparable domestic grid cells, while the figure zooms in on the Southeast.

| Valid time on December 24 | Common cells | Observed ≥35 dBZ | FART CSI | HRRR CSI | FART 33 km FSS | HRRR 33 km FSS |
|---|---:|---:|---:|---:|---:|---:|
| 00Z (+1 h) | 646,363 | 22,824 | 0.328 | 0.193 | 0.764 | 0.583 |
| 01Z (+2 h) | 637,198 | 21,602 | 0.209 | 0.194 | 0.553 | 0.562 |
| 02Z (+3 h) | 629,518 | 21,559 | 0.167 | 0.233 | 0.463 | 0.634 |

At the lower 20 dBZ threshold, FART's CSI was 0.581, 0.486 and 0.423. HRRR scored 0.420, 0.422 and 0.489. These hours follow the same weather system. They give one example of forecast behavior, with too little independent evidence to establish an overall winner.

![December 23 23Z published FART, observed NEXRAD and HRRR composite reflectivity at leads one to three hours](fart-verification-20261223/dec23-published.png)

The [earlier 21Z reconstruction](fart-verification-20261223/dec23-replay.png) and the 22Z reconstruction reuse the issue-time observations. The [detailed radar scores](fart-verification-20261223/december-radar.csv) distinguish both replays from the archived 23Z forecast. All comparisons use the same threshold, valid time and coverage for the two forecasts. The coverage mask excludes cells missing any of the three fields. Times refer to the forecast cycle, so they do not account for differences in delivery time.

### Surface forecasts from 18Z through 23Z

Six consecutive published FART runs had lower average errors than HRRR for temperature, dew point and wind speed over the first six hours. The two models scored almost identically on measurable precipitation. FART caught more of the wet reports and raised more false alarms.

All 36 combinations of forecast cycle and lead time were checked. The sample covers 11 overlapping hours from December 23 at 19Z through December 24 at 05Z. The same station observation can score more than one forecast. Each FART grid had been published before the valid hour. We retrieved the first five runs from the site archive around 23:15 UTC and the last one around 23:45. We used 655 possible ASOS sites across the Lower 48, including 645 with eligible gauges. Neither forecast gets credit for a report missing from the other model’s sample. This one night cannot establish a general advantage.

| Matched ASOS reports | Pairs | FART mean absolute error | HRRR mean absolute error |
|---|---:|---:|---:|
| Temperature | 22,746 | 1.62°F | 1.88°F |
| Dew point | 22,744 | 1.72°F | 2.15°F |
| Wind speed | 22,613 | 2.90 mph | 3.44 mph |
| One hour of precipitation | 21,812 | 0.0144 in | 0.0148 in |

The gauges recorded at least 0.01 inch in 3,607 matched reports. FART detected 89.5% of these events and HRRR detected 67.2%. Of forecasts reaching that threshold, 43.6% were false alarms for FART and 29.1% for HRRR. The critical success index was 0.529 for FART and 0.527 for HRRR.

[Matched surface scores](fart-verification-20261223/published-surface.csv) · [Surface totals by lead](fart-verification-20261223/live-surface-scores.csv) · [Issue times](fart-verification-20261223/live-receipts.csv) · [File hashes and archived references](fart-verification-20261223/live-evidence.csv)

## December 24 before storm tracking

The 02Z, 03Z and 04Z launches used `fart-conus-v2a` and the original `fart-echo-12-v1` growth forecast. The 02Z forecast ran to hour 60 and the others ran to hour 84. We saved their first 12 forecast hours before the first verification time of each run. The 36 forecast hours cover just 14 different times from 03Z through 16Z. A station or storm at one time can contribute to all three runs.

We compared the published forecasts with the corresponding HRRR cycle. The starting list had 655 ASOS stations, including 645 eligible gauges. Each score uses only observations available to both forecasts. For radar, we matched NEXRAD volumes with scan midpoints within seven minutes of the hour on common 3 km cells in the Lower 48. A 33 km square had to have at least 90% common coverage to count toward FSS. The exact-cell score (CSI) measures overlap. FSS measures how closely the forecasts match local coverage. Higher is better for both.

| Matched ASOS reports | Pairs | FART mean absolute error | HRRR mean absolute error |
|---|---:|---:|---:|
| Temperature | 22,716 | 2.17°F | 2.39°F |
| Dew point | 22,716 | 2.16°F | 2.43°F |
| Wind speed | 22,540 | 3.03 mph | 3.53 mph |
| One hour of precipitation | 21,842 | 0.0141 in | 0.0128 in |

The gauges recorded at least 0.01 inch in 3,381 matched reports. FART detected 91.0% of these events and HRRR detected 63.0%. Of forecasts reaching that threshold, 41.7% were false alarms for FART and 28.3% for HRRR. The critical success index was 0.551 for FART and 0.504 for HRRR.

| Composite reflectivity | Threshold | FART CSI | HRRR CSI | FART 33 km FSS | HRRR 33 km FSS |
|---|---:|---:|---:|---:|---:|
| Hour 1 | 20 dBZ | 0.572 | 0.462 | 0.827 | 0.812 |
| Hour 1 | 35 dBZ | 0.411 | 0.190 | 0.750 | 0.573 |
| Hour 1 | 45 dBZ | 0.030 | 0.055 | 0.141 | 0.421 |
| Hours 2–3 | 20 dBZ | 0.546 | 0.437 | 0.814 | 0.757 |
| Hours 2–3 | 35 dBZ | 0.297 | 0.201 | 0.663 | 0.582 |
| Hours 2–3 | 45 dBZ | 0.029 | 0.047 | 0.175 | 0.406 |
| Hours 4–6 | 20 dBZ | 0.392 | 0.436 | 0.677 | 0.757 |
| Hours 4–6 | 35 dBZ | 0.066 | 0.168 | 0.208 | 0.504 |
| Hours 4–6 | 45 dBZ | 0.002 | 0.043 | 0.013 | 0.358 |
| Hours 7–12 | 20 dBZ | 0.212 | 0.368 | 0.423 | 0.681 |
| Hours 7–12 | 35 dBZ | 0.085 | 0.139 | 0.243 | 0.419 |
| Hours 7–12 | 45 dBZ | 0.000 | 0.026 | 0.000 | 0.149 |
| Hours 1–12 | 20 dBZ | 0.363 | 0.404 | 0.635 | 0.725 |
| Hours 1–12 | 35 dBZ | 0.169 | 0.162 | 0.451 | 0.489 |
| Hours 1–12 | 45 dBZ | 0.012 | 0.039 | 0.082 | 0.328 |

[Matched surface scores](fart-verification-20261223/dec24-surface.csv) · [Surface totals by lead](fart-verification-20261223/dec24-surface-scores.csv) · [Issue times](fart-verification-20261223/dec24-receipts.csv) · [File hashes and archived references](fart-verification-20261223/dec24-evidence.csv) · [Radar counts](fart-verification-20261223/dec24-echo.csv) · [Radar totals by lead](fart-verification-20261223/dec24-echo-scores.csv)

[View the 02Z maps for hours 1, 3, 6, 9 and 12](fart-verification-20261223/series-02z.png). The columns show the issued FART forecast, a separate replay with tracking, measured radar and HRRR. Only the issued forecast enters the FART scores above.

FART had lower errors for air temperature, dew point and wind at the matched airports. It detected more wet hours and produced more false alarms. HRRR had the lower precipitation amount error. For 35 dBZ echoes the advantage changed with lead time. FART located more of the early band correctly, and HRRR had better placement and coverage scores from hour 4 onward. Both forecasts struggled to locate the strongest echoes. These runs sampled the same weather system.

## December 24 with storm tracking

The first public run of `fart-echo-12-track-v1` started at 05Z with the same national core and 84-hour extension. The first 12 hours were published by 05:28:42 UTC. We archived the fields at 05:28:49 UTC, before the 06Z through 17Z observations. This block uses the same paired station, radar and coverage rules as the earlier launches. The measurements below describe one forecast and overlap the earlier runs. Use the [paired radar experiment](fart-radar-detail/README.md) to isolate the tracking change using identical starting conditions.

| Matched ASOS reports | Pairs | FART mean absolute error | HRRR mean absolute error |
|---|---:|---:|---:|
| Temperature | 7,578 | 2.07°F | 2.26°F |
| Dew point | 7,578 | 2.09°F | 2.46°F |
| Wind speed | 7,526 | 3.03 mph | 3.46 mph |
| One hour of precipitation | 7,286 | 0.0140 in | 0.0140 in |

The gauges recorded at least 0.01 inch in 1,127 matched reports. FART detected 89.0% of these events and HRRR detected 65.0%. Of forecasts reaching that threshold, 41.2% were false alarms for FART and 29.7% for HRRR. The critical success index was 0.548 for FART and 0.510 for HRRR.

| Composite reflectivity | Threshold | FART CSI | HRRR CSI | FART 33 km FSS | HRRR 33 km FSS |
|---|---:|---:|---:|---:|---:|
| Hour 1 | 20 dBZ | 0.626 | 0.500 | 0.909 | 0.834 |
| Hour 1 | 35 dBZ | 0.350 | 0.194 | 0.780 | 0.615 |
| Hour 1 | 45 dBZ | 0.098 | 0.064 | 0.679 | 0.528 |
| Hours 2–3 | 20 dBZ | 0.550 | 0.403 | 0.851 | 0.727 |
| Hours 2–3 | 35 dBZ | 0.257 | 0.169 | 0.662 | 0.515 |
| Hours 2–3 | 45 dBZ | 0.030 | 0.049 | 0.249 | 0.398 |
| Hours 4–6 | 20 dBZ | 0.356 | 0.411 | 0.642 | 0.731 |
| Hours 4–6 | 35 dBZ | 0.091 | 0.153 | 0.316 | 0.458 |
| Hours 4–6 | 45 dBZ | 0.000 | 0.039 | 0.016 | 0.299 |
| Hours 7–12 | 20 dBZ | 0.197 | 0.384 | 0.406 | 0.703 |
| Hours 7–12 | 35 dBZ | 0.045 | 0.128 | 0.139 | 0.405 |
| Hours 7–12 | 45 dBZ | 0.000 | 0.015 | 0.000 | 0.115 |
| Hours 1–12 | 20 dBZ | 0.346 | 0.403 | 0.630 | 0.726 |
| Hours 1–12 | 35 dBZ | 0.142 | 0.147 | 0.419 | 0.456 |
| Hours 1–12 | 45 dBZ | 0.020 | 0.034 | 0.183 | 0.304 |

[Matched surface scores](fart-verification-20261223/rollout-surface.csv) · [Surface totals by lead](fart-verification-20261223/rollout-surface-scores.csv) · [Issue times](fart-verification-20261223/rollout-receipts.csv) · [File hashes and archived references](fart-verification-20261223/rollout-evidence.csv) · [Radar counts](fart-verification-20261223/rollout-echo.csv) · [Radar totals by lead](fart-verification-20261223/rollout-echo-scores.csv)

[Explore all 48 forecast hours](https://www.vibeprojects.us/wx/static/fart-radar/hours.html) · [See the 05Z map sequence](fart-verification-20261223/series-05z.png). The columns show the public FART run, the private forecast with its previous method, radar observations and HRRR.

At 35 dBZ, FART scored 0.289 for exact placement over the first three hours versus 0.177 for HRRR. For hours 7–12 those scores were 0.045 and 0.128. FART forecast too little of the later storm band. The precipitation amount errors at airports rounded to the same value across all 12 hours, even though FART both found more wet hours and predicted more that stayed dry. No HRRR fields entered the forecast or its training.

## How the sample was built

- The fixed [calendar and radar assignments](fart-verification-20261223/sample-calendar.csv) contain 49 starts from January 10 to December 11, 2026. A seeded sample picked one date in each successive seven-day block from January 5. There are 13 starts at 00 UTC and 12 each at 06, 12 and 18 UTC. Verification ends by December 13. The calendar was frozen before retrieving the historical forecast fields.
- The FART surface replay uses three frozen networks, terrain adjustment, station-cell interpolation and calibrated output. Historical measurements precede each issue cutoff. We verified the weights and calibration by file hash. Independent computation on Vibe reproduced the Mac station temperature archive within 0.001°F in mean absolute difference. These hindcasts omit the live sensor and recent-error corrections. Retrospective reports can include corrections or arrivals that were unavailable in real time.
- The comparison uses [NOAA’s archived operational HRRR surface forecasts](https://registry.opendata.aws/noaa-hrrr-pds/). Each GRIB field was checked for issue and valid times, levels, units and precipitation period. HRRR 2 m temperature and dew point were converted to °F. Wind speed uses the magnitude of the 10 m components in mph. Each station uses its FART display cell and the nearest HRRR cell, at most 2.06 km from the station. An exact elevation match is not guaranteed. The shared range stops at 48 hours. No 60-hour HRRR values were estimated.
- Airport observations come from the [Iowa Environmental Mesonet ASOS archive](https://mesonet.agron.iastate.edu/request/download.phtml). The last routine report in the hour ending at the verification time was used. A trace counts as less than 0.01 inch. Missing data stay missing. There were 645 ASOS sites and 127 independent sites with eligible hourly precipitation. The independent thermometers and gauges use the [NOAA USCRN hourly format](https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02/README.txt) and the hour-ending observations. Credit goes to the USCRN program and Diamond et al. (2013).
- Scores weight every matched station report equally. This gives denser regions more weight. Approximate 95% uncertainty intervals resample the 49 starts 5,000 times with all stations in each start kept together. The error difference is FART minus HRRR. Negative differences favor FART. These intervals describe the sample, with no adjustment for testing many fields or for year-to-year changes.

## Separate historical analog check

An independent benchmark used 345 daily 22 UTC starts from January 6 to December 16. At each station it selected ten comparable dates within 30 calendar days of that season in 2014–2025. Matching used temperature, dew point, wind components, altimeter, cloud amount, and six-hour temperature and altimeter trends. All analog outcomes preceded 2026. At least eight valid outcomes were required. The shifted version applies the historical temperature or dew point change to the current starting value.

On 194,188 matched 24-hour temperature reports, FART averaged 3.19°F error, the simple analog mean 5.42°F and the shifted analog 5.38°F. These start times and samples differ from the HRRR comparison. [Analog results by lead and state](fart-verification-20261223/analog-errors.csv) give relative error reductions and the fraction of cases in which FART was closer. The pooled intervals use 2,500 resamples by week.
