# Can FART put the echoes in the right place and move them correctly?

## Before scoring the radar sample

The [first study](fart-moisture-results-20261227.md) improved the size of the rain areas. The principal remaining questions are location, timing and whether the new areas are real. Adding a more expensive water transport calculation did little compared with predicting from FART's vertical profiles. A public forecast needs a benefit at a useful cost.

The [sample calendar](fart-reflectivity-sequences-20261227.json) was committed before collecting the scans. It reserves 120 separate dates in 2026, with ten per month and six separated radars per window. The times avoid the preceding two studies and an earlier radar audit by more than three hours. A storm can last longer than this gap. The 106 radar sites occur six or seven times each. Three consecutive hours at each site give 2,160 scheduled volumes. The M1 obtained 2,118, leaving 42 unavailable. Keep those gaps. For each sequence the M5 replays five archived launches. Lead times start at F13, F24, F36, F48 and F58. The next two hours use the same initialization, giving 1,800 forecasts and 10,590 available site and forecast pairs. All weather inputs are FART's own forecasts made from observations and geography. The radar files supply fixed site coordinates and verification, with no radar values in the input calculation.

## Design

1. Fit candidates only on the 2020–24 selection of the prior sample. Use the 2025 development data to choose models, calibration and physics. Code and weights will be frozen before scoring the new 2026 sequences. Keep the other 2026 radar studies separate. These are replays with FART's fixed weather models, without all transient live adjustments. Historical archives can include late reports.
2. Compare FART's release r27e and the previous `soundings` calibration with new forecasts that can see local temperature, pressure, wind and moisture patterns and their changes around the target. Separate the value of spatial information from the value of physical motion and lifting estimates. Use the same radar targets, 15 km neighborhoods for training and 3 km final maps. Exclude pressure levels below terrain from any new atmospheric features.
3. For the main comparison use 20 dBZ fractions skill at 33 km across F36–60 on observed cells. Compare the selected challenger to both r27e and `soundings`. Report 97.5% paired intervals by resampling seven-day blocks, keeping all sites, hours and methods together. Coarser and finer scales, other lead times and thresholds are secondary. Evaluate probability errors separately. A well calibrated probability field has value even if one particular synthetic map is poor.
4. Check equal-area placement, births, disappearances and retained echoes. For changes, only use locations with corresponding radar observations in both hours. Include static persistence of the forecast and the observed change for context. Review missed echoes, false alarms, strong echoes and geographic variation. A gain that relies on making large diffuse areas will not establish better placement.
5. Measure inference time and memory, including the overlap with the F84 publication deadline. Maintain the existing short-range radar method when testing the later hours. No production decision from development scores alone.

## Forecast decision before opening the independent verification sample

The [decision file](fart-sequence-lock-20261227.json) has SHA-256 `54619a265a829187b5b01801e56b3762428de13ffe8b2efe1b5a4ac81c174117`. It identifies the forecasts, the 2,118 radar volumes, 7,005 matched hour-to-hour steps, the 12 M5 network weights, the profile-only benchmark and the tested code. The M1 made the weather inputs and will generate all the maps. The earlier M5 work comprised network fitting. The analysis uses the 2020–24 training sites and 2025 development scores alone to select the method. The same radar stations can recur across years.

### Evidence on development dates

One row per site, launch and hour gives 8,230 cases in 2025. The table shows pooled 20 dBZ results on 4,938 F36–60 cases. The late FART generator sees the same local forecast weather, and each alternative sees the same random field. These are development estimates with a single texture draw. The archive of per-case results is `context/quant6.npz` (SHA-256 `2db81ff6f53b2fa755105f0c49c9a23185cef0be4a4123d50cc734dc02bb82ae`).

| Method | FSS 33 km | CSI, 3 km | Forecast area / observed | False alarms / forecast |
| --- | ---: | ---: | ---: | ---: |
| r27e | .1317 | .0411 | .255 | .8057 |
| Soundings | .1838 | .0603 | .417 | .8068 |
| Spatial profiles and parcel history with a broader SharpNet prior (P170) | .2226 | .0776 | .765 | .8339 |
| Selected synthesis, named bands during development | .2601 | .0811 | .808 | .8322 |
| Same without band orientation | .2609 | .0812 | .804 | .8316 |
| More conservative threshold | .2422 | .0759 | .665 | .8235 |
| Wider weak echo envelope | .2724 | .0844 | .938 | .8391 |

The selected configuration recovers more area than P170 and marginally lowers its false alarm ratio. It avoids the extra dry-site coverage of the widest method. Orienting the texture along weather gradients produced similar scores and fewer artificial edges per wet pixel. No evidence yet that this orientation improves position. The F13–24 development score increases from .2730 to .3806, with area ratio .985. For F36–60, when both r27e and the candidate predict echoes, trimming to the smaller forecast area gives the candidate a .0158 FSS advantage but 0.42 percentage points *lower* individual pixel precision. The field can improve at regional scales and still miss an individual town. The 35 dBZ FSS improves from .0186 to .1281, but about 92% of the candidate's predicted 35 dBZ cells miss the measured 3 km echoes. Treat precise intense cells with particular caution.

### Locked method and controls

* Predict nested 5, 20, 35 and 45 dBZ probabilities with separate heads for expected area and occurrence within a 15 km square. The selected network uses local pressure profiles, adjacent weather and recent parcel histories. Interpolate to 3 km on actual forecast centers. Where the weather supports rain, increase the expected fraction toward the conditional area given any echo. Vary the intensity using a common advected field. Give local precipitation, 700 hPa moisture and upward motion a bounded effect on texture. Limit strong echoes using SharpNet. Keep probability forecasts separate from sampled maps.
* Start a sequence with the six-step local wind spin-up from the first study. Advance the same state for consecutive hours of the same launch and site. Reset across missing steps and omit their change scores. Use the same unrotated 700 hPa wind convention as the original SharpNet tile reference for all arms. This is a sensitivity to check later, particularly in the west.
* Hold the coverage-to-map transform fixed and remove parcel histories, spatial context or both. Each control uses its own 0.17 SharpNet prior and predicted probabilities. Include an alternative using the original point profile calibration. On development dates the fast cached profile ablation used the spatial reference for the sharp core. The independent sample uses a matched profile reference for that arm. The main comparison remains the selected configuration against r27e and the original 0.235 soundings benchmark.
* Generate and hash all forecasts before reading verification values. Check every batch against the signed-off calendar. Compare the upper two rows of the table and the single selected forecast at F36–60 against exactly the same measured support. Use 8,000 paired draws of seven-day blocks anchored to the start of each three-hour window. The two primary 97.5% intervals use the 1.25% and 98.75% percentiles. Other scores are diagnostic.
* For the 20 km event use the third-highest return, requiring the full projected neighborhood to be observed. This diagnostic uses 3 km projected cells and the original FART probability. The area heads have a different target. Score them directly against observed coverage and report their calibration separately. For persistence tests also measure previously correct echoes that linger after clearing and echoes removed too soon.

No operational input, output or promotion changes with this decision. The development choice is an experiment in storm extent and movement. It cannot establish exact location skill.
