# FART through hour 84

The first complete national 84-hour forecast, [December 24 at 03Z](https://www.vibeprojects.us/wx/?view=models&model=plains&run=2026122403&param=temp_2m&fxx=84), finished at 04:04 UTC. Forecasts rotate out of the [viewer](https://www.vibeprojects.us/wx/?view=models&model=plains) as new ones finish. The public archive keeps six runs. The model remains experimental.

## How much does the extra day help?

Across 225 historical launches, the average temperature error for hours 61–84 was **5.38°F**. Repeating FART’s previous day at the same clock hours produced 5.87°F of error. That difference is about half a degree. At hour 84 alone the average error was 5.78°F, compared with 6.06°F for the repeat.

The three networks trained to forecast 84 hours ahead use the same observation window as the 60-hour networks. To measure the value of predicting the extra day, each forecast for hours 61–84 was paired with the same launch’s hours 37–60. Each pair was checked against the same observation. This comparison uses FART alone.

| Measure | Matched reports | Hours 61–84 | Same clock a day earlier |
|---|---:|---:|---:|
| Temperature, °F | 5,561,264 | 5.38 | 5.87 |
| Dew point, °F | 5,551,050 | 5.82 | 6.34 |
| Sustained wind, mph | 5,531,380 | 3.64 | 3.80 |
| Gust, mph | 5,531,387 | 5.04 | 5.28 |
| Sea-level pressure, hPa | 3,770,802 | 4.31 | 4.73 |
| Hourly precipitation probability, Brier score | 3,397,283 | 0.04224 | 0.04458 |
| 24-hour precipitation, inches | 132,728 | 0.1207 | 0.1248 |

All rows use mean absolute error except precipitation probability. The Brier score averages squared probability errors for at least 0.01 inch in one hour. Lower is better throughout. The 24-hour total includes only the extra day and requires all 24 gauge readings. These scores include dry weather. An average rainfall error does not measure whether thunderstorms were placed correctly.

The test covers January 3 through December 17, 2026, with up to 1,080 surface stations and 71 balloon sites. Nearby observations are correlated. Resampling whole weeks of launches 1,200 times gave a 95% interval of 0.32°F to 0.69°F for the temperature improvement. The interval for the reduction in 24-hour precipitation error was only 0.00004 to 0.00813 inch. A small change in the sample could erase that gain.

The [hourly scores](surface.csv), [combined scores](combined.csv) and [pressure-level scores](aloft.csv) include the matched counts and uncertainty intervals. The underlying [rollout](../../pipeline/plains/verify_long_range.py) and [scoring](../../pipeline/plains/long_scores.py) use the independent test dates after calibration. The forecast release is `fart-long-84-v1`.

## What happens at hour 61?

Continuous surface fields use a bounded correction that fades out by hour 66. Hourly precipitation and running snow totals keep their original sequence. Public maps, the point forecast, soundings and CSV downloads gain each completed hour while the run is updating.

Upper-air measurements are much sparser. At the two balloon launch times in the extra day, forecast 850 hPa temperature error averaged 3.07°C, compared with 3.27°C for the earlier day. Conditions at 200 hPa were much harder to distinguish for dew point. Both errors rounded to 4.91°C. These comparisons measure the predicted launch profiles. They cannot establish hourly skill between launches.

The first 03Z run switched between two independently interpolated sets of profiles at hour 61. Starting with 04Z, the maps and soundings interpolate to the next 00 or 12 UTC forecast profile from the last corrected profile at or before hour 60. If the next launch falls less than six hours after hour 60, the transition starts up to five hours earlier. All predicted launch values stay unchanged. The original issued maps stay intact.

We checked the [published grids from hours 56 through 65](join.csv) at 925, 850, 700, 500, 300 and 200 hPa. The numbers below are average absolute changes in temperature over one hour. Each pair of adjacent hours uses the cells available at both times. The surrounding hours combine the other eight transitions. The two runs have different launch times and weather. These measurements check continuity, without establishing forecast accuracy.

| December 24 start | From 60 to 61 | Surrounding hours | Cell and level pairs at 61 |
|---|---:|---:|---:|
| 03Z | 1.25°F | 0.12°F | 10,567,490 |
| 04Z | 0.16°F | 0.14°F | 10,569,035 |

Accumulated precipitation, 10-to-1 snow and Kuchera snow never decreased across these hours at any of the 1,867,520 grid cells in either run.
