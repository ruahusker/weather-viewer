# Testing a moisture budget for FART reflectivity

Study design recorded on 27 December before fitting or scoring the new physics. The public reference is the frozen r27e national model. The question is whether carrying water through the atmosphere helps predict where echoes form and survive at F13–60. The only allowed inputs are observations available by issue time, fixed geography and the project's own observation-based forecasts. Radar observed after launch is a label. Weather model analyses, other forecast models and products derived from them are excluded.

## Comparisons

* Start with the existing late-hour environmental prior and sharp generator, including the smooth dry-air controls. Use identical initial inputs, generator weights, random field and radar mask in every arm of a pair.
* Fit an environmental control using current FART predictors. Include pressure-level humidity, instability and lifting signals so that the new model has to earn its extra computation. Compare with the same learning procedure using diagnostics from a time-evolving moisture budget. Also switch off transport in an experiment to distinguish changes attributable to advection.
* Change the late-hour generator inputs only. Preserve early-hour radar tracking, numerical rain totals, probability products, physical profiles, source masks and the public interface. Do not introduce a new rectangular or probability cutoff. Simulated reflectivity is a realization of a forecast distribution. Evaluate calibrated probabilities separately.
* Evaluate the current operational maps directly where retained. Reproduce both arms on matched historical forecasts using the current release weights with identical approximations in each arm. Transient corrections and national stochastic seams cannot be reproduced exactly in a local historical tile. Keep replay, actual issued forecasts and observations separate in the report.

## Splits

The frozen plans are in the Mac research workspace under `results/v1`. Each radar volume has a site ID, measurement time and content hash. Split by valid year before any fitting. Use January 6 through December 15 to leave a buffer around year boundaries. Retain clear cases. Only scan metadata enter the selection. Do not tune on either 2026 outcome set.

| Sample | Valid hours | Forecast/site pairs | Use |
| --- | ---: | ---: | --- |
| 2020–24 | 1,630 | 9,253 | Learn from one preselected lead per time |
| 2025 | 339 | 8,230 | Select on F13, 24, 36, 48 and 60 |
| 2026 main | 343 | 11,560 | Frozen test at the same five leads |
| 2026 replication | 653 | 2,520 | Separate hours and intermediate leads F15–57 |

The primary plan SHA-256 is `78d0788b3f63b77a9a94054dd14e1aa64db594b62ad456fa04713404563d7bad`. Replication excludes 27 times shared with the primary sample. Its SHA-256 is `ee1dc912d1bc71963b4bf98a59c6290803f010bab0ed69cd59e255f09d452a20`. Both plans draw on the same network of 106 radar sites. Nearby scans can share a storm. These are held out for the new component. Prior FART releases have been evaluated on some 2026 observations. A prospective comparison is a separate check.

## Scoring and release decision

* Match to the independently measured multi-elevation reflectivity composite within seven minutes of valid time. Limit historical scoring to observed cells between 15.1 and 143.9 km of the radar. Respect missing coverage. Report skill at 20 and 35 dBZ, inspect weak and strong tails and the frequency of new echoes in places with no forecast returns. Verify rain at ground level separately when possible.
* Primary comparison is [fractions skill score](https://journals.ametsoc.org/doi/abs/10.1175/2007MWR2123.1) at 20 dBZ over 33 km neighborhoods at F36–60. Pool the squared-error and reference terms before computing the ratio. Estimate paired uncertainty from 7-day blocks of valid time with all locations and leads for the same weather kept together. Check larger neighborhoods, CSI, detection, false alarm ratio, coverage bias, calibration and the behavior of organized and isolated storms. Inspect season, lead and geography. A gain obtained by blanketing the map in echoes is unacceptable.
* Favor publication when the primary gain over r27e is credible under a paired 95% interval, improves again in replication and carries through to a comparison with the matched control. Examine whether 35 dBZ skill, false alarms, coverage, motion, early forecasts and the appearance of individual echoes are protected. If an equally capable simpler control accounts for the gain, report that limitation explicitly. No release on an inconclusive or adverse result.
* Before a live switch, check the operational path on the national grid including runtime, peak memory, error recovery, the F12 transition and late-hour pressure fields. Leave room for the next hourly launch. Preserve the previous release and document the decision, diagnostics and rollback in the handoff.


### Scoring details recorded before opening the two 2026 samples

The added controls separate using the surface and echo fields alone, adding raw profiles and three-hour trends, adding vertical moisture and simple lift diagnostics, and evolving condensate and precipitation. Equal-width feature masks are used inside each family. A neighborhood test adds local and upstream features to both arms. Comparing to a control that already has the same simple lift estimate tests the additional value of the water model. The neural control and physics treatment see the same training examples. A ridge regression checks sensitivity to the learning method during development.

* At each radar count cells in the largest eight-connected observed patch reaching 20 dBZ. Report zero, small (1–111) and organized (112 or more, at least 1,008 km²) separately. These describe the part visible inside the sampled footprint. Group the radar centers by longitude west of 105°W, 105–90°W, and east of 90°W. Use calendar seasons in UTC. These groups are diagnostic and are never predictor inputs.
* In addition to the map scores report mean square probability error (Brier score) on fine cells. Accumulate probability bins, counts and events on the same measured support. A high predicted probability does not have to produce a return in a single generated image. Missing observations cannot verify clear air. Report both false alarm ratio (false returns divided by all forecast returns) and the false-positive rate on observed dry cells. A false alarm ratio can improve even while the total area of false alarms grows.
* Collect direct radar observations in the US verification region at 04–23 UTC on December 27. Use the scan midpoint within seven minutes, files completed by ten minutes after valid time, at least two elevation samples above terrain, one at or below 4.5 km above ground. Require suitable coverage from at least 65 radars. A separate 1 km reflectivity check and the fraction of ASOS sites measuring ≥0.01 inch in the previous hour provide context. Compare the latter with any 20 dBZ return within 10 km of the station. An instantaneous composite can include elevated snow, virga or clutter and cannot verify an hourly accumulation by itself.
* Use actual retained issued grids when possible. A reconstruction from earlier observation windows can include reports finalized after the original issue time. Track these separately from a launch re-evaluated from saved FART hourly fields and from the actual public maps. Require a time stamp on each generation and verification. Distinguish forecasts created before valid time. One day of repeated national grids is a weather case study, never that many independent storms.

