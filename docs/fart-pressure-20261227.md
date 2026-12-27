# Sea-level pressure and the late December high

The first decision is to leave the pressure forecast alone. An approximately 5 hPa low bias appeared on the recent 48-hour forecasts. The direction and size vary greatly between weather systems. A uniform upward adjustment would be too large for the typical error in the longer sample.

## Where the error occurred

The stored national forecast ledger through 07 UTC December 27 has 70 eligible issues starting at 01 UTC December 24. Thirty of the issues have verifying surface reports at F48. The station mean observed pressure rose substantially. In the archived surface reports the mean available sea-level pressure was 1014.8 hPa at 05 UTC December 25 and 1024.9 hPa 48 hours later. Different stations can report each hour. The altimeter settings also show a broad rise.

Use only stations reporting sea-level pressure. Error is forecast minus observation in hPa. The historic experiment replays 339 separate 2025 valid times with FART's fixed neural forecast. The live forecast includes the adjustments used at issue time. The two samples serve different purposes. They cannot measure a release-to-release improvement.

| F48 area | Recent mean error | Recent MAE | 2025 mean error | 2025 MAE |
| --- | ---: | ---: | ---: | ---: |
| Lower 48 stations | −5.079 | 5.876 | −0.174 | 3.345 |
| West of 105°W | −5.459 | 6.751 | −0.165 | 3.547 |
| 105°W to 90°W | −5.694 | 6.515 | −0.420 | 3.447 |
| East of 90°W | −4.240 | 4.671 | +0.041 | 3.116 |
| North of 40°N | −5.922 | 7.100 | −0.104 | 3.973 |
| At least 1,200 m elevation | −8.529 | 8.981 | −0.229 | 3.948 |

The national average miss reached −8.76 hPa at 05 UTC on December 27. Seventeen of the thirty recent valid hours had a mean error at or below −5 hPa. That happened five times in the 339 historic hours, with ten misses in the opposite direction of at least +5 hPa. Adjacent forecast hours share the same weather. The counts do not represent independent storms.

Removing the mean pressure error from each F48 hour after the fact accounts for about 60% of the recent squared error and 29% of the historical squared error. That calculation is a diagnostic only. The verifying pressure is unavailable at forecast time.

## Can pressure gradients and wind help?

The M1 exported the same initial forecast, its forecast six hours before the target, and the target forecast from the frozen station ensemble. Temperature, dew point, winds, gust and pressure come from the same initialization. A target station cannot supply a later measurement to any predictor. All 1,205 stations including boundary sites can supply context. Only valid measured reports at the 1,080 interior sites count toward verification.

The private experiment used 1,154,683 2020–24 pressure reports to estimate a bounded correction of at most 2.5 hPa. Candidate inputs included a fitted pressure gradient, horizontal heat and moisture transport, surface convergence, vorticity and the shape of the pressure field at two spatial scales. Near an edge the local slope calculation suppresses components that cannot be resolved reliably by the available station locations. Surface wind convergence alone cannot tell us how much mass flows through the entire atmosphere.

The 2025 development set held 710,109 matched F36, F48 and F60 reports. Mean absolute pressure error was 3.2780 hPa on the unmodified core. The smallest error increase for each family across three ridge penalties was

| Correction family | Increase in late MAE, hPa |
| --- | ---: |
| Offset and lead only | +0.0015 |
| Local weather and seasonal terms | +0.0049 |
| Add forecast horizontal gradients and transport | +0.0060 |
| Add the initial weather pattern and gradients | +0.0048 |
| Allow the gradient response to vary with lead | +0.0081 |

All fifteen fits increased both late MAE and RMS error. Each also increased MAE at F13 and F24. Keep this approach out of the public model. The same held-out pressure sample should be used to develop other ideas before any independent 2026 test. A useful next candidate would test what changes when newer upstream pressure observations arrive, especially during widespread pressure rises. Keep that effect separate from the core's own forecast tendencies.

## Reproducibility

* [Forecast export](../scripts/fart_moisture/surface_history.py) on the M1 uses `results/v1`, `results/pressure` and years 2020 through 2025. [Matched station reports](../scripts/fart_moisture/barometer_samples.py) checks every archive against its digest and verifies station order, years and the dates of the underlying forecasts.
* On Vibe run the modules from the repository under the national environment in [the handoff](FART-HANDOFF.md). Let `D=data/performance/fart-moisture-20261227`. Use a separate output path to repeat a fit. `scripts.fart_moisture.pressure_context "$D" 2026122707` reads the time-limited ledger and historic cases. The rolling ledger eventually expires. The compact evidence is in `$D/feedback/2026122707.json` and `$D/pressure/context-2026122707.json`.
* `scripts.fart_moisture.pressure_fit "$D" "$D/pressure/dev-1.npz"` stores the coefficients and count, signed error, absolute error and squared error sums for each launch and candidate. SHA-256 is `7edbd43345ca8aa76a459ba17e1ec68224dc2b0f707993bce7107b9c62996d38`. Use [pressure_dynamics.py](../scripts/fart_moisture/pressure_dynamics.py) and [pressure_fit.py](../scripts/fart_moisture/pressure_fit.py) together. See [the tests](../tests/test_plains_moisture_barometer.py).

## Can errors from older forecasts tell us more?

The production [immediate correction](../pipeline/plains/immediate.py) looks at reports through launch and progressively removes its adjustment by F27. In this experiment the main question is whether the observations that contradicted a **prior FART forecast** still help at F36, F48 and F60. The current analysis usually already contains the latest report. Its difference from that report is a poor source of new information.

The M1 is recomputing FART from six, twelve and twenty-four hours before each historical forecast. For each prior run that can reach the same valid time, we also measure the change in predicted pressure from that run to the current one. An older forecast ending before the target contributes no revision. A newer report can enter predictors only if its observation hour is no later than the current launch. As above, historical reports have nominal times. This experiment cannot recreate every operational delivery delay.

[Vibe's predictor code](../scripts/fart_moisture/innovation_predictors.py) separates a local miss from its six-hour change, surrounding stations, the station network as a whole and a short upstream path. It estimates steering from FART's surface wind and horizontal sea-level pressure gradient, with bounded distance and reduced weight far from measurements. Only recent **errors** from upstream stations inform the projected correction. No pressure or wind observations are moved. [Fits](../scripts/fart_moisture/innovation_fit.py) have zero intercept. They use 2020–24 for fitting and 2025 for choosing among candidates. The earlier lead groups are diagnostic because the live immediate correction already acts there. This is private research on the frozen station component. Also check any promising result against whole issued forecasts before considering a release.

## Six years of forecast revisions · 11:57 UTC

The M1 completed the earlier FART forecasts through 2025 at 11:52:22 UTC. In 2025 it reconstructed 3,512 previous forecasts for the 1,695 cases with available initialization data. Vibe verified all shards, performed the comparison and [resampled entire valid weeks](../scripts/fart_moisture/innovation_report.py). These are matched F36, F48 and F60 forecasts across 50 weeks. Error and the change in error are measured in hPa, °F or mph as appropriate. Wind refers to a signed component. A negative change in mean absolute error is an improvement.

| Field | Reports | Core MAE | Best of 36 fits | Change in MAE | Paired 95% interval |
| --- | ---: | ---: | --- | ---: | ---: |
| Sea-level pressure | 710,109 | 3.27802 | revision 0.45 | −0.00523 | [−0.01180, +0.00122] |
| Air temperature | 1,042,593 | 3.91732 | scaled 0.45 | −0.00237 | [−0.00487, −0.00001] |
| Dew point | 1,039,779 | 4.31556 | change 0.45 | −0.00143 | [−0.00257, −0.00025] |
| Eastward wind | 999,570 | 3.77399 | revision 2.4 | −0.00127 | [−0.00330, +0.00073] |
| Northward wind | 999,570 | 4.29414 | global 0.45 | −0.00285 | [−0.00706, +0.00112] |

The value after each family is the penalty used for its coefficients. These intervals describe each comparison separately, before any adjustment for selecting the best fit. The best pressure fit did nothing at F60 because none of these earlier 60-hour replays reached the same valid time. At F36 it cut mean absolute error by 0.01222 hPa. At F48 the decrease was 0.00347 hPa. Even among cases with a preceding 6-hour pressure rise of at least 1 hPa, the reduction across late leads was only 0.00765 hPa. This is too small to explain or resolve the recent widespread misses.

Leave the live correction unchanged. There is little practical benefit to a second round of station bias correction based on these older runs. The test has not used 2026 radar holdouts or the independent 2026 station replay. Preserve those cases for an approach with stronger evidence. All five sets of coefficients, comparison arrays and weekly summaries are in `$D/pressure/{pressure,temp,dew,u,v}-{fit-1.json,dev-1.npz,summary-1.json}`. Each summary records a digest for its source. The [M1 replay](../scripts/fart_moisture/pressure_offsets.py) writes earlier inputs to `results/pressure/previous` and has no production side effects.
