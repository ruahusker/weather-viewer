# FART national forecast verification, December 23, 2026

**The completed surface training improved temperatures slightly through 24 hours. The 48- and 60-hour results were too close to call.** The strongest evidence comes from two different sets of observations. Both showed about a hundredth of a degree Fahrenheit less average error at 24 hours. That difference is too small to notice in an individual forecast.

## What the progress bars tell us

Training explores many versions of the same network. Periodically the Mac saves a snapshot and scores it on a separate year of weather. Lower loss means a better overall score across several weather variables. A later step can improve temperature while worsening other variables. The site runs a separate, tested bundle of files, so the public forecast stays available while training proceeds.

| Surface network | First national release | Best step after training | Steps completed |
|---|---:|---:|---:|
| Upstream | 7,200 | 10,200 | 20,400 |
| Adaptive | 3,600 | 3,600 | 20,400 |
| Evolution | 3,000 | 4,500 | 22,500 |

The historical network generates older forecast errors for training corrections. Air A–D forecast the atmosphere above the surface. They have separate checks against balloon observations. The [training guide](https://www.vibeprojects.us/static/plains.html#trainingGuide) explains each row.

## Temperature results

Both surface versions were evaluated on the same 288 starts between January 3 and December 15, 2026. The networks trained on observations through 2024 and used 2025 for choosing snapshots and calibration. Each comparison below uses exactly the same available station measurements on both sides. The initial national release and the candidate each use their own fitted calibration.

Mean absolute error is the average size of a miss, regardless of whether the prediction was too warm or too cold. Smaller values are better. Extra decimal places help show the differences between averages. Individual temperatures do not have that precision.

| Lead | Station pairs | Original °F | Candidate °F | 95% interval for error reduction in °F |
|---|---:|---:|---:|---:|
| 1 h | 296,828 | 1.1494 | 1.1476 | +0.0013 to +0.0023 |
| 6 h | 296,318 | 2.1934 | 2.1860 | +0.0056 to +0.0091 |
| 12 h | 297,138 | 2.5957 | 2.5872 | +0.0056 to +0.0115 |
| 24 h | 296,312 | 2.9747 | 2.9632 | +0.0068 to +0.0170 |
| 48 h | 297,077 | 4.1022 | 4.1039 | −0.0162 to +0.0110 |
| 60 h | 296,557 | 4.7724 | 4.7760 | −0.0236 to +0.0147 |

These are station-cell results from the 1,080-site network. The table uses every available temperature report. The guide's comparison with persistence additionally requires a valid starting measurement, so its averages can differ slightly.

### An independent set of instruments

We kept 130 U.S. Climate Reference Network stations out of both training and forecast initialization. This test helps show whether improvements carry over to places beyond the input stations. The surface forecasts are matched at the grid cells containing the reference instruments.

| Lead | Station pairs | Original °F | Candidate °F | 95% interval for error reduction in °F |
|---|---:|---:|---:|---:|
| 1 h | 36,639 | 2.4805 | 2.4793 | +0.0004 to +0.0021 |
| 6 h | 36,581 | 2.9993 | 2.9940 | +0.0024 to +0.0083 |
| 12 h | 36,476 | 3.3039 | 3.2951 | +0.0054 to +0.0121 |
| 24 h | 36,610 | 3.6082 | 3.5985 | +0.0046 to +0.0154 |
| 48 h | 36,591 | 4.5301 | 4.5266 | −0.0085 to +0.0146 |
| 60 h | 36,412 | 5.0406 | 5.0390 | −0.0128 to +0.0142 |

We resampled the 50 weeks of forecast starts 1,200 times, keeping all measurements from each week together. Positive reductions favor the candidate. Intervals that cross zero leave the direction uncertain. The intervals describe differences in average error across the sampled weather. They are not prediction ranges for an individual location. There is no adjustment for testing several leads or fields.

## What changed across all 60 forecast hours?

Wind, gusts, dew point, cloud cover and visibility improved slightly in the main station sample. The short-range temperature gain is less clear when we include the longer leads. The average hourly rain amount error rose very slightly, and its interval includes both improvement and deterioration.

| Field and error unit | Original | Candidate | Error reduction | 95% interval indicates |
|---|---:|---:|---:|---|
| Temperature, °F | 3.3019 | 3.2970 | +0.146% | Inconclusive |
| Dew point, °F | 3.5456 | 3.5398 | +0.163% | Lower |
| Wind speed, mph | 3.1260 | 3.1217 | +0.139% | Lower |
| Gusts, mph | 4.3065 | 4.2993 | +0.167% | Lower |
| Pressure, hPa | 2.2466 | 2.2379 | +0.385% | Inconclusive |
| Cloud cover, percentage points | 23.5916 | 23.4995 | +0.390% | Lower |
| Visibility, miles | 0.6884 | 0.6870 | +0.204% | Lower |
| Rain probability, Brier score | 0.036585 | 0.036552 | +0.089% | Inconclusive |
| Hourly rain amount, inches | 0.005694 | 0.005695 | −0.017% | Inconclusive |

Each pair is one forecast and the corresponding observation. We gave every available pair equal weight. “Lower” means the whole weekly interval favored the new model. The Brier score averages the squared difference between the forecast probability and whether at least 0.01 inch of rain fell that hour. Rain amounts include dry hours. These averages cannot establish how well the model handles a heavy downpour or a severe wind gust.

## How did the upper-air forecasts change?

We replayed 288 forecast starts at 71 balloon sites with the first national
release and the candidate that finished training. The table uses the same
forecast times and measured reports on each side. We calculated instability
and shear from observed profiles using the same calculations applied to the
forecast. Each row gives mean absolute error over hours 1 through 60.

| Quantity | Matched readings | First release | Trained candidate | 95% interval for error reduction |
|---|---:|---:|---:|---:|
| 925 mb temperature, °F | 51,940 | 3.4483 | 3.4328 | +0.0098 to +0.0214 |
| 850 mb temperature, °F | 58,089 | 3.2897 | 3.2772 | +0.0068 to +0.0180 |
| 500 mb temperature, °F | 61,605 | 2.7831 | 2.7680 | +0.0090 to +0.0215 |
| Wind shear over 0–6 km, kt | 61,903 | 9.2705 | 9.2424 | +0.0163 to +0.0406 |
| Precipitable water, in | 48,349 | 0.14828 | 0.14755 | +0.00040 to +0.00109 |
| Freezing level, ft | 50,442 | 903.96 | 903.94 | −4.21 to +4.18 |
| CAPE, J/kg | 48,349 | 197.29 | 197.74 | −0.83 to −0.14 |
| CAPE over 0–3 km, J/kg | 48,349 | 21.25 | 21.40 | −0.24 to −0.07 |
| Most unstable CAPE, J/kg | 48,349 | 234.16 | 234.80 | −1.09 to −0.25 |
| Most unstable CIN, J/kg | 48,349 | 19.49 | 19.68 | −0.37 to −0.05 |

Of 57 quantities, 45 had lower errors with intervals above zero. Four had
higher errors and eight had inconclusive differences. The four increases all
involve storm instability or inhibition and range from 0.23% to 0.99%. The
intervals use 1,200 resamples of 50 weeks and apply to each quantity separately.
Many of these quantities depend on the same atmospheric profile.

In a separate paired test, adding the Doppler wind adjustment to the candidate
lowered mean wind-vector error from 7.93 to 7.19 knots over 2,622 comparisons
with observed balloon winds. The weekly 95% interval for the improvement was
0.62 to 0.85 knots. The adjustment applied to 1,753 of the pairs. The result
includes the remaining cases, which retained the unadjusted wind. These
measurements cover the sampled sites and times. They cannot establish accuracy
over open water or everywhere in the new map area.

The underlying reports are `column_comparison.json` and `doppler.json` in
`data/plains/conus/training/mac-approved/blend/`.

## How well did the snow maps perform?

We replayed the initial national release on 350 days from January 4 through
December 19, 2026. We matched 189,647 explicit 24-hour snowfall amounts from
4,340 COOP stations. Missing reports were excluded. Each day a fixed seed
selected one of six sets of report hours before observing snowfall. All
methods and lead times used the same reports. Each estimate covers the
24 hours ending at the indicated lead. The hour 60 row covers hours 37–60.

| End hour | Method | Mean absolute error, all reports | Mean absolute error where at least 1 in fell | Hits out of 3,206 reports of at least 1 in | False alarms at 1 in |
| --- | --- | ---: | ---: | ---: | ---: |
| 24 | Kuchera | 0.054 in | 2.12 in | 910 | 461 |
| 24 | 10:1 | 0.063 in | 2.24 in | 705 | 772 |
| 42 | Kuchera | 0.066 in | 2.30 in | 614 | 705 |
| 42 | 10:1 | 0.075 in | 2.39 in | 500 | 863 |
| 60 | Kuchera | 0.076 in | 2.42 in | 368 | 744 |
| 60 | 10:1 | 0.087 in | 2.49 in | 282 | 960 |

The small all-report errors reflect how often little or no snow fell.
Both methods missed many substantial events. When an inch or more fell,
the first-day forecasts averaged 2.00 inches too little for Kuchera and
2.12 inches too little for 10:1. Both use the same precipitation forecast
and wet-bulb partition. A change in snow ratio alone cannot recover snow
where the model missed the precipitation.

The replay uses the frozen surface and upper-air calibration for
`fart-conus-core-1`. It excludes the live station and recent-error
adjustments. It measures neither the subsequent release nor live skill.
Reproduce with `PLAINS_PREFIX='' bash scripts/train_conus.sh test-winter`
on the training host. The original report is
`data/plains/conus/training/mac-approved/blend/winter-22a/winter.test.json`
on Vibe.

## Does the model keep learning?

The hourly learner can correct local biases using up to 28 days of verified FART forecasts, with the latest four days set aside to check each adjustment. Changing the release starts a separate history.

We also tested a small Mac GPU network that learns from already verified errors. In a walk-forward test of the initial national core on 105 forecast starts, it reduced average pressure error in hours 1–3 from 0.4187 to 0.4152 hPa. Across 220,177 pressure pairs the improvement was 0.84%, or about 0.0035 hPa. It helped on 55 starts, hurt on 26 and left 24 unchanged. The weekly interval was +0.0019 to +0.0053 hPa. Temperature changed by less than 0.0001°F on average. The largest measurable benefit in this trial was pressure, and the practical effect was small.

The daily network needs about two weeks of verified history from the same version. The forecast can proceed with the local learner if the Mac is unavailable or if the proposed adjustment fails its checks.

## Scope and reproducibility

The temperature tables isolate the calibrated surface networks before satellite, radar and live adjustments. They do not measure storm placement, snow depth, warning performance or overall forecast quality relative to another model. All weather inputs and labels come from observations or calculations on those observations and earlier FART forecasts. Historical archives can contain reports that arrived too late for real-time use.

The two frozen comparison reports are `data/plains/conus/training/frozen2/core_comparison.json` and `reference_comparison.json`. The rolling experiment is in `data/plains/probes/online-v5/rolling-launch1.json`. See [the national workflow](plains.md#national-training-and-verification) for the training split and comparison procedure.

## Rain probability experiment

The national precipitation network assigns probabilities to six ranges of 24-hour liquid precipitation. We tested three ways to adjust those probabilities from measured COOP and CoCoRaHS totals. This experiment used FART’s own forecasts and gauge observations. It has no access to another model’s forecasts or comparison scores.

The Mac evaluated corrections on 1,251,593 measured windows in 2025. Six successive groups of dates served as development folds. Each fit excluded all reports in one group and the 72 hours on each side. The selected method recalibrated the final six water outputs using FART’s existing hidden features. It preserved the snowfall weights and would cost no additional work at forecast time.

We froze that candidate before evaluating 1,161,762 later report and lead combinations in 2026. The unit of resampling was the verification week. This keeps neighboring stations and the different forecasts of one storm together within each week.

| 24-hour event | Observed cases | Original Brier score | Trial Brier score | Relative improvement | 95% interval |
|---|---:|---:|---:|---:|---:|
| At least 0.50 inch | 70,609 | 0.045748 | 0.045457 | +0.64% | +0.12% to +1.13% |
| At least 1.00 inch | 27,601 | 0.020739 | 0.020775 | −0.18% | −0.82% to +0.37% |

The lower score is better. The one-inch probability moved closer to the observed frequency in aggregate, but it was no better at identifying which places and times received that much precipitation. The candidate therefore failed the predeclared requirement for improvement at both thresholds. **The original forecast weights remain in use.** The trial weights are isolated in the Mac training directory.

The experiment is implemented in `pipeline/plains/train_gauge_calibration.py`. Its development, independent and paired reports are in `data/plains/conus/training/mac-approved/blend/gauge_trial1/`. A fresh experiment would need its own development and verification plan.
