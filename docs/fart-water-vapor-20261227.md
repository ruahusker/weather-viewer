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

## Independent 2026 check

**Keep the current inputs.** With infrared already present, the evidence does not support increasing the role of water vapor in the short-range echo forecast. It also does not justify removing the existing water vapor input. A separate test of live FART with retrained production components would be needed to settle the latter question.

The M1 assembled 2,421 dates. The M5 fitted 24 networks on the same 4,255,121 training locations from 2020–24. The 2026 check covered 346 dates, 50 weekly groups, 106 sites and 1,190,813 weather and radar matches. Of these matches, 56,208 had echoes at or above 20 dBZ and 10,975 at or above 35 dBZ. Here the base includes FART's weather forecasts. The two modes differ in whether the model also receives its original radar information. All models are scored against observed radar.

| Threshold | Radar inputs | Base | Add infrared | Infrared with Band 9 | All four channels |
| --- | --- | ---: | ---: | ---: | ---: |
| 20 dBZ | Available | 0.037566 | **0.036822** | 0.036946 | 0.036902 |
| 20 dBZ | Hidden | 0.039939 | **0.038311** | 0.038499 | 0.038538 |
| 35 dBZ | Available | 0.008432 | 0.008393 | **0.008375** | 0.008448 |
| 35 dBZ | Hidden | 0.008718 | **0.008535** | 0.008581 | 0.008583 |

- At 20 dBZ with radar available, adding Band 9 increased error by 0.34%, a change of +0.000124 with a 97.5% paired interval of −0.000181 to +0.000418. The model improved in 20 of 50 weekly groups. Adding Bands 8 and 10 to Bands 9 and 13 reduced error by 0.12%, a change of −0.000044 with interval −0.000541 to +0.000468. It improved in 25 of 50 groups. Neither contrast resolved a clear benefit. On 341 dates when the two extra channels also passed the delivery-time check, the relative changes were +0.32% and −0.13%.
- In a secondary comparison, adding infrared to the base reduced 20 dBZ error by 1.98% with radar present and by 4.07% with radar hidden. The latter rose to 8.19% on the 14 reserved coastal sites. The hidden-radar case has the same land or coastal radar targets as the radar case. It cannot demonstrate accuracy at sea.
- At 35 dBZ with radar available, Band 9 helped slightly. Its paired difference of −0.000019 had an interval of −0.000077 to +0.000031. It also helped slightly at F04–06 on the 20 dBZ task. These are exploratory comparisons. No endpoint selection or public change based on them.
- The model with Band 9 sees the motion estimate computed from both channels. Its difference from the infrared model includes that change in motion. Try extracting layer-specific moisture tendencies or using independent channels to check motion quality before further expansion. The ATMS comparison with balloons is a separate question.

### Receipt

Vibe verified eight weight files, all four code hashes and independently recomputed all 16 pooled Brier scores from the individual probabilities. The [detailed results](fart-water-vapor-results-20261227.json) contain the paired intervals and all subgroups. The saved file `data/performance/fart-moisture-20261227/water/check-predictions.npz` has SHA-256 `a6ae0909fdfb27604a3d5f5185bf04780b0adde491afcc2ffb34bbc9b1e4e349`. Keep these dates out of any new confirmatory test used to justify a change based on this result.
