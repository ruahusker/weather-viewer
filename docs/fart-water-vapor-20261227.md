# What does GOES water vapor add to FART?

Question and protocol recorded 27 December 2026, before fitting these models. This is a study of the information in satellite measurements. A second comparison against FART at full map resolution is necessary before publishing a change.

## What is already running

The viewer’s `wv` layer uses ABI Band 9 (6.9 µm). The FART short-range system already reads observations from this channel and the Band 13 infrared window (10.3 µm). Its cloud features include temperatures, differences, motion and cooling. The open-domain flow combines 70% IR and 30% water vapor motion. Clouds are sampled locally and upstream. The 02 UTC December 27 release reported radar and full-disk satellite input for simulated reflectivity through F12.

NOAA describes the [upper](https://www.star.nesdis.noaa.gov/GOES/documents/ABIQuickGuide_Band08.pdf), [middle](https://goes.noaa.gov/documents/ABIQuickGuide_Band09.pdf) and [lower](https://www.star.nesdis.noaa.gov/GOES/documents/ABIQuickGuide_Band10.pdf) water vapor channels. They measure infrared radiation. Moisture, temperature, cloud and viewing angle affect the brightness temperature and which layer contributes most. A color in this image does not directly give a rainfall amount, humidity at a particular pressure or the dew point at the surface.

## Matched experiment

1. Reuse the weather-independent GOES-East and NEXRAD sample calendar from `storm_dates.py`. Split by years with 2020–24 for fitting, 2025 for development and 2026 for the final check. A case is a launch, a lead from 1 to 12 hours and a site. Select up to 512 grid points per site by hash before opening the radar target. The original study reserved 14 coastal sites for the final year. Keep those sites as a separate reporting group.
2. Read two scans about 20 minutes apart, both before launch. Validate satellite, channel, scan end, creation time, units, geography and hashes. Additional Bands 8 and 10 must share the exact Band 9 scan start. Use only NOAA calibrated ABI Cloud and Moisture Imagery brightness temperatures, quality and geometry. Store the additional channels at ~6 km for research and keep the 3 km sampling of channels 9 and 13. Retain S3 object times on new files and check the timely subset separately. Retrospective weather inputs do not have complete operational receipt logs.
3. Compare the same small neural network trained with the same locations and training budget using four sources in turn. Begin with FART's own station and upper-air forecasts and local radar histories. Add Band 13 alone, then Bands 13 and 9 together with their normal motion, then the two additional water vapor channels. Recompute the full cloud motion with **only infrared** for the IR control, since simply hiding the water vapor temperatures would leak part of their signal through the flow. Repeat the comparison with all radar inputs hidden as a proxy for uncovered areas. This test cannot establish offshore accuracy directly.
4. Primary measure is paired Brier score for measured composite reflectivity at or above 20 dBZ, all eligible hours, with radar available. Compare adding Band 9 to IR and adding Bands 8 and 10 to both existing channels. Lower is better. Use blocks of seven consecutive calendar days to resample paired errors, retaining all points and locations together. Report 97.5% intervals for the two primary comparisons. Also inspect 35 dBZ, hours 1–3, 4–6 and 7–12, previously quiet areas and active echoes. A signal at F01–12 alone cannot justify projecting a satellite snapshot to F60.
5. These dates have been examined by earlier WX Viewer projects. Freeze architecture and weights before assessing the 2026 labels in this experiment. Check the existing model against a candidate on new data before any public change. No alternative weather model or forecast-derived analysis enters the data, controls or evaluation.

Code in [water_channels.py](../scripts/fart_moisture/water_channels.py) collects the additional observations. [water_matrix.py](../scripts/fart_moisture/water_matrix.py) checks the observation and weather archives and constructs matched inputs. No observations are added to the hourly job by these scripts.

NOAA’s [GOES-R data guide](https://www.goes-r.gov/downloads/resources/documents/Beginners_Guide_to_GOES-R_Series_Data.pdf) explains how calibrated thermal measurements become brightness temperatures. The experiment reads only the corresponding thermal bands, with no retrieved atmospheric profiles from satellite products.

## Development check and selection

At 04:20 UTC the M5 completed the 2025 comparison. These 753,690 sampled locations on 357 dates cover 92 sites, 52 weekly groups and 31,231 events at 20 dBZ. Scores below are mean squared probability errors at 20 dBZ. A smaller value is better.

| Radar inputs | Base | Add infrared | Infrared with Band 9 | All four channels |
| --- | ---: | ---: | ---: | ---: |
| Available | 0.032418 | 0.031951 | 0.032240 | 0.032592 |
| Hidden | 0.033917 | 0.033443 | 0.033456 | 0.033490 |

The middle channel increased mean error by 0.90% when radar was present. The change was +0.000289 with a paired interval of −0.000049 to +0.000659. Adding the upper and lower channels increased it by another 1.09%, with a difference of +0.000352 and interval of −0.000145 to +0.000928. Both intervals include zero. The change with hidden radar was very small. Keep every prespecified comparison for 2026. See the [locked weights, code and development record](fart-water-vapor-lock-20261227.json). This test alone does not establish whether removing a channel from the operational system would help.
