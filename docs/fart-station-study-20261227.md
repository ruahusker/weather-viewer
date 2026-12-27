# FART station and microwave checks · 27 December 2026

This is a second experiment, separate from the [late radar protocol](fart-moisture-test-plan-20261227.md). Keep precipitation on the ground, echoes aloft, surface reports and balloon measurements separate. Only direct observations, fixed geography, timestamps and FART’s own eligible predictions enter these experiments. All new fits end in 2024. Choose candidates on 2025. Score the 2026 outcomes after recording the candidate, controls and selection criteria. Any new idea suggested by those outcomes needs fresh observations for confirmation.

## Surface study

* Use the same issue and valid times as the radar study. Verify each issue once at all eligible stations, irrespective of how many radars sampled that hour. Report F13–24 and F36–60 separately on the main sample. Replication has intermediate leads. Resample whole seven-day blocks of valid time for paired 95% intervals. Count valid hours and observed station pairs, including fully dry weather. Forecasts verifying on the same day are correlated.
* Start from the pinned FART station ensemble and its projected 3 km map cells. Reconstruct 12 hourly fields leading up to the target, including the 84-hour layer transition where applicable. Carry through the calibrated surface fields, terrain, response, precipitation and fast precipitation amount networks. The historical baseline lacks transient live adjustments, so also check the frozen forecasts actually issued on Vibe. Retrospectively finalized reports do not establish live availability.
* Use the 1,080 sites inside the verification footprint, with missing reports excluded per variable. Select routine gauges using the project's monthly coverage rule, at least 14 days of temperature readings and a gauge report for at least 95% of routine readings. That rule is applied to verification targets only. Require all constituent hours to verify an accumulation. ASOS trace is zero for the 0.01 inch event. Include pressure levels only above the local surface. Preserve time, units, masks and issue identity on every array.
* Use the independent NOAA US Climate Reference Network for a separate 2026 check. Select positions from the local annual headers only. Use T_CALC (final five minutes in °C converted to °F) and P_CALC (hour-ending mm converted to inches) only in verification. Require at least 80% temperature reporting over the study interval. Check location and station identity. Do not use these sites for fitting, setting thresholds, or selecting alternatives.
* Primary precipitation target is the Brier score for at least 0.01 inch in the last hour. Check reliability, six-hour probability, accumulation MAE, RMSE, bias, amounts on wet reports, heavier events and completely dry cases. Score hourly, six-hour and twelve-hour amounts in inches. The surface targets are temperature and dew point in °F, pressure in hPa, speed and gust in mph by mean absolute error, and vector wind by mean magnitude of vector error. Also inspect errors on the tails. Verify each proposed field against its own unchanged reference.
* Compare a small postprocessor with an unchanged prediction and a simpler calibration of the same output. Separate field-by-field gains. Respect probability bounds, gust at least speed, dew point no higher than temperature, the direction convention, accumulation consistency and the 60–61 hour transition. Require a credible paired improvement over FART, consistent signs on replication and supporting independent results where available. A more complex solution must justify its own cost. Avoid broad deployment based on a single season, one day's instruments or a single pooled metric.

## Microwave pilot

Read only channel 18–22 brightness temperatures and the matching beam geolocation from [NOAA's public JPSS archive](https://registry.opendata.aws/noaa-jpss/). These are [ATMS microwave measurements](https://www.star.nesdis.noaa.gov/cris/ATMS_background.php) near the 183 GHz water vapor line. See the [ATMS user guide](https://repository.library.noaa.gov/view/noaa/51025/noaa_51025_DS1.pdf#page=36) for geolocation. The values are in kelvin, with sensitivity to moisture, temperature, viewing angle, clouds and the surface. They cannot be interpreted as a direct measurement of relative humidity, rain rate or reflectivity.

* Sample both NOAA-20 and NOAA-21 for the five hours ending at 10 and 22 UTC. Use May through December 2023 and January through December 2024–26. Dates are the 8th and 22nd, except December when they are the 7th and 14th. January 2023 was an availability probe only. NOAA-20 granules sampled that January appeared in May, and NOAA-21 lacked January pairs. Exclude those dates. Record unavailable windows, late scans and quality exclusions without replacing dates.
* Require matching sensor and geometry IDs, acceptable sensor and scan flags, absolute zenith angle at most 55 degrees and plausible channel ranges. The observation end time and the later of both file creation and public upload timestamps must be at or before the launch. Preserve file identifiers, hashes, counts and timestamps. Use the oldest possible time within each approximately 32 second granule for age. Do not count a missing swath as dry air.
* Compare the unmodified FART prediction, a model that sees only existing predictors and availability/geometry, and an equal-capacity model with the additional five channels. Report both the covered subset and all stations with a fallback. The primary additional-data test is the six-hour lead Brier score for the last hour's precipitation. Secondary checks include changes at leads 2 and 12, and 700 and 500 hPa humidity against the following balloon measurements at lead 2. Bootstrap whole sample dates together. Disclose sample counts, spatial coverage and missing windows. Reassess relative to the simpler control on an independent period before a live forecast switch.
* Any viewer layer must identify pass time, units, satellite, coverage and missing observations. Clean up temporary geolocation and radiance downloads. A useful observed product may be worth displaying independently of whether it improves FART.

## Development checkpoint · 02:53 UTC

The upstream satellite experiment is [locked](fart-microwave-lock-20261227.json) at SHA-256 `6cb3d07b9080267579f00347a9ccd68d0a507d4b4146733efd9989d441e190be`. The instrument and regularized forecast adjustments are in commits `c9011e1` and `65da64e`. Selected the upstream measurements with regularization 0.04 for all five targets. This setting improved the 2025 Brier score at all three leads versus FART and the matched control. The weaker penalty 0.005 helped a little more at F06 but lost to FART at F12. No 2026 target entered that decision. The fit covers 80 launches in 2023–24. One NOAA-21 window had no paired granules in the cache on June 22, 2024. All 96 expected satellite windows were present in 2025.

For each pass the upstream position follows a backward geodesic for the lead plus the age of the observation using predicted 850, 700 and 500 hPa wind with respective weights 0.35, 0.50 and 0.15. Only above-ground levels contribute. This approximates travel using local flow and cannot resolve turning during the trajectory. Require at least three beams within 45 km and a nearest beam within 32 km. Each method gets the same clock, site, viewing geometry and forecast variables. The control masks brightness and its contrasts. Both use an unmodified forecast when a pass is missing. Compare the same 24 days (48 launches) by resampling dates rather than individual sites.

| Target on the 2025 development subset | Observations | FART | Control | With microwave |
| --- | ---: | ---: | ---: | ---: |
| F02 precipitation Brier score | 30,247 | 0.021961 | 0.022008 | 0.021890 |
| F06 precipitation Brier score | 30,179 | 0.022939 | 0.022952 | 0.022794 |
| F12 precipitation Brier score | 30,167 | 0.026601 | 0.026730 | 0.026560 |
| F02 700 hPa RH absolute error in percentage points | 3,499 | 15.59 | 15.73 | 15.29 |
| F02 500 hPa RH absolute error in percentage points | 3,500 | 17.70 | 17.79 | 15.08 |

The atmospheric checks use the future balloon launches directly at their sensor locations. They do not verify the interpolated 3 km maps. At F06 the target is the **hour ending six hours later**. Measurements used as predictors are available by the nominal launch time. Earlier satellite scans placed over the same station without any upstream displacement had no reliable benefit for F06 rain during development.

### Surface calibration experiment

The M5 Pro ran three seeds each for the independent scalar, surface, above-ground profile and three-hour tendency methods in `0d9efd6`. At 1,080 sites, 339 valid 2025 hours and five forecast leads, the unmodified FART replay's temperature and dew point MAEs were 3.37 and 3.69 °F. Pressure MAE was 2.52 hPa. None of the full-strength correction methods improved those three errors. Improvements in the peak wind MAE were under 0.01 mph. The FART wet-hour probability averaged 4.84% versus 4.78% observed over 1,065,755 matched pairs. The unmodified fast hourly amount averaged 0.00255 inch versus 0.00331 observed. While the surface network raised that mean to 0.00331, the error on dry reports rose from 0.00197 to 0.00276 inch. Overall hourly amount MAE increased from 0.00476 to 0.00549 inch. Retain the operational fields and keep the 2026 station score sets unused for this candidate. Test more selective approaches to amounts, events and uncertainty separately.

## Pilot confirmation · 03:03 UTC

The frozen upstream calculation ran on all 96 satellite windows at 48 issues on 24 dates in 2026. A smaller error is better. The ranges below are paired 95% bootstrap intervals for the reduction in error from the unmodified FART replay, resampling the 24 days. The last two rows use absolute error in percentage points. Rain uses Brier score.

| Target | Matched | With upstream data | FART | Control | Microwave | Reduction vs FART |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F02 rain | 30,271 | 28,546 | 0.026862 | 0.026970 | 0.026848 | 0.000015 [−0.000124, 0.000127] |
| F06 rain | 30,227 | 28,320 | 0.029113 | 0.029079 | 0.028981 | 0.000132 [−0.000012, 0.000280] |
| F12 rain | 30,218 | 27,943 | 0.034003 | 0.033961 | 0.033974 | 0.000029 [−0.000172, 0.000207] |
| F02 700 hPa RH | 3,190 | 2,766 | 16.05 | 16.37 | 15.76 | 0.29 [0.05, 0.53] |
| F02 500 hPa RH | 3,183 | 2,760 | 17.91 | 17.77 | 15.19 | 2.72 [2.28, 3.19] |

**Decision.** Keep public precipitation probabilities unchanged. The F06 advantage over the masked control was 0.000098 [−0.000001, 0.000199]. Rain was the primary test and remains inconclusive. At 500 hPa the microwave measurement reduced mean absolute humidity error by about 15% relative to FART at F02, and by 2.59 percentage points [2.23, 2.98] versus the matched control. That is enough to justify a separate humidity trial. The target is an archived balloon launch. This result alone says little about rainfall, accuracy at longer leads, or whether a field interpolated away from a balloon will improve. The archive is on Vibe under `data/performance/fart-moisture-20261227/microwave` and the M5 under `results/microwave`.

## Independent all-hour humidity study

Use all 24 UTC issues on the 3rd and 17th of each month, except the 3rd and 11th in December, starting May 2023. These issue dates differ from the pilot. The fit period ends in 2024. Use 2025 for design, with 2026 held for a frozen confirmation. Look back a maximum of eight hours at each launch. Reject observations created, measured or published too late. No future reports can change the brightness temperatures or viewing support at an earlier launch. Include issues with no satellite data. Learn at the FART balloon anchors and evaluate both at the station and after the actual spatial projection. Compare the FART reference, the same fit using only forecast and geometry and the fit with microwave observations. Keep the forecast unchanged where measurements are unavailable. The primary outcome is 500 hPa relative humidity mean absolute error against the next above-ground balloon measurement at leads 2–13 hours. Resample entire issue dates and inspect the signs by month, forecast lead and sensor age. Examine 700 hPa, the next two launch times, dew point errors and the downstream thermodynamic consequences separately. Require both controls to be beaten and inspect terrain, extremes and spatial continuity before any decision. These are archived observations with simulated launch-time availability of FART inputs. A real-time launch still needs its own receipt-time checks.

### Initial live audit, reports through December 27 at 02 UTC

The saved learner ledger contained 65 compatible issues preceding the cutoff, starting on December 24 at 01 UTC, 1,080 candidate sites and 645 designated ASOS gauges. Counts below are finite pairs. Station values are the saved issued fields before display rounding. Forecast hours are measured from initialization. The public run renders progressively after the observation cutoff. For an early lead, the usable lead time on the site can be substantially shorter than the nominal lead.

| Lead | Issues with lead due | Temperature MAE °F | Dew point MAE °F | Speed MAE mph | Peak wind MAE mph | Sea-level pressure MAE hPa | Gauge pairs | Wet events | Wet-hour Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 65 | 1.14 | 1.10 | 2.25 | 3.27 | 0.35 | 39,580 | 3,666 | .0225 |
| 6 | 62 | 2.30 | 2.47 | 2.90 | 4.31 | 0.99 | 37,765 | 3,217 | .0345 |
| 12 | 57 | 2.75 | 3.08 | 3.14 | 4.68 | 1.59 | 34,735 | 2,673 | .0338 |
| 24 | 46 | 3.06 | 3.41 | 3.30 | 4.73 | 3.34 | 28,050 | 1,534 | .0345 |
| 36 | 37 | 3.66 | 3.76 | 3.53 | 5.05 | 4.87 | 22,591 | 659 | .0222 |
| 48 | 25 | 4.11 | 4.05 | 3.68 | 5.07 | 5.32 | 15,265 | 433 | .0224 |
| 60 | 13 | 4.22 | 4.78 | 4.13 | 5.87 | 4.69 | 7,933 | 332 | .0313 |

At F24 the final temperature forecast had a +0.43°F mean bias on 47,490 pairs. Its MAE was 3.064°F, compared with 3.086°F on the saved core. That difference includes several corrections. The 48-hour sea-level pressure bias was −4.40 hPa on 17,433 matched reports. These hours overlap, span less than four days and sample different weather at different leads. Pressure merits an independent check. Do not add a fixed offset from this event.

The existing 28-day rolling learner held every field at its previous value. It needs at least 48 compatible issues before a four-day test block, 48 distinct training hours, 24 distinct test hours and 12 test issues in each lead group. There were zero issues before the split. The faster recent-error correction is a separate part of the forecast and precedes the saved baseline for the rolling test. Run `python -m scripts.fart_moisture.feedback_audit OUT.json --through 2026122702` in the extended national environment. The live label cache can change as late reports arrive.

## Humidity after the 3 km projection

Vibe and the M5 completed a larger paired test on a separate set of 24 dates, sampling all 24 issue hours on each date. Before reading the verification outcomes, [the selection](fart-orbit-lock-20261227.json) was committed in `36eaf36`. The study uses 88 forecast balloon locations, of which 77 are inside the map. The baseline includes the installed upper-air ensemble, its adjustment and spatial interpolation. The new fit receives direct ATMS channels 18–22 and uses the forecast 700 hPa wind to look upstream. Where that wind would be underground the test falls back to available above-ground levels. The paired control uses the same geometry, availability, environment and training procedure with the brightness measurements hidden. Each pressure level and flight was tested **separately**.

The [scores and provenance](fart-orbit-results-20261227.json) give absolute errors in percentage points of relative humidity. The last column is a paired 95% interval for the reduction in error relative to original FART, resampling whole issue dates.

| Layer and forecast hours | Pairs | FART | Matched control | ATMS | Gain interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| **500 mb, F02–13** | **32,548** | **17.664** | **17.857** | **16.963** | **0.457 to 0.934** |
| 500 mb, F14–25 | 32,455 | 19.182 | 19.279 | 19.016 | 0.042 to 0.289 |
| 500 mb, F26–37 | 32,392 | 20.403 | 20.434 | 20.326 | −0.062 to 0.217 |
| 700 mb, F02–13 | 32,559 | 15.924 | 16.117 | 15.857 | −0.067 to 0.200 |
| 700 mb, F14–25 | 32,454 | 17.180 | 17.186 | 17.134 | −0.057 to 0.157 |
| 700 mb, F26–37 | 32,378 | 18.360 | 18.403 | 18.412 | −0.158 to 0.052 |

The primary comparison improved 22 of the 24 days, 11 months and every lead. Each of 3,885 distinct verifying flight and station pairs can appear more than once. There were 22,829 cases with local satellite support. Other locations can receive a small effect via ordinary spatial interpolation. The separately tuned control with no brightness measurements scored 17.813. The matched gain over the control was 0.894 with an interval of 0.692 to 1.103. Dew point MAE fell from 6.467°C to 6.239°C. The unperturbed projection reproduced humidity to within 0.0002 percentage point. The 6°C maximum change at a forecast balloon site became as much as 6.412°C at a grid cell. Some projection weights are negative. Check this separately from the input bound when considering an operational change.

The largest drawback was a **0.931 point deterioration when observed humidity was under 25%**. Above 75%, error fell by 2.348 points. These categories describe verification. A forecast cannot use future humidity to decide when to turn the correction off. Only 500 mb at the next qualifying flight merits a larger replication now. Keep the other levels and times as controls. An improved humidity forecast does not establish more accurate rainfall or stronger storms.

### Further test with realistic delivery delays

The calendar in `scripts/fart_moisture/humidity_dates.py` reserves 46 additional 2026 dates, 24 issues each, separate from the earlier JPSS checks. F02–13 verification times are 00 or 12 UTC. On these issue dates, the targeted flights do not overlap either of the two preceding ATMS studies. A new estimator can account for dryness using only the prior forecast, available measurements and geometry. Train on 2023–24, select using 2025, require a direct comparison with unmodified FART, local sensor geometry without brightness, and the preceding frozen estimator. Adopt a 20-minute delay after the later public availability of the sensor and geometry files as the primary delivery assumption. Check a longer delay and audit actual Vibe receipts independently. Keep zero change for unavailable measurements. Report the day-paired improvement, dry and moist subgroups, dew point error, supersaturation, terrain masks and boundary changes. Do not use the new 2026 outcomes for selection. This remains a replay. Promotion needs a private trial on the live forecast inputs.

## 500 hPa microwave test with delayed receipt

**Decision made at 07:57:36 UTC before checking the reserved soundings.** The [locked design](fart-humidity-lock-20261227.json) records the hashes of the code, two fitted models, compact forecast arrays for each delay, forecasts of the underlying weather and 92 satellite observation windows. On Vibe the private outputs are under `data/performance/fart-moisture-20261227/humidity/choice/`. No public weather field uses this correction.

The original humidity trial had a large error increase on very dry balloon flights and used ensemble spread that the hourly map publisher does not store. This second test uses the same NOAA ATMS 183 GHz measurements, the original 700 hPa steering choice and an explicit missing-data mask. We removed the need for spread. A robust linear fit includes interactions between the footprint measurements, forecast 500 hPa temperature and humidity, observation age and wind speed. To address the dry-air risk, the lowest observed humidity values receive up to 22% extra weight during fitting on 2023 and 2024 only. The fit with no measured brightness uses the same local weather, beam geometry, coverage, season, age and instruments. The unmodified FART forecast is the primary control.

The change affects only the 500 hPa dew point and its relative humidity. Compute a maximum 5 °C adjustment at each pressure profile, interpolate the change with the ordinary spatial weights, then cap at the local forecast temperature and ±5 °C. Apply this **after** the ordinary temperature, wind, pressure and height reconciliation. Leave unsupported anchors, invalid pressure levels and other levels unchanged. Neighboring stations can contribute through the usual interpolation. No future balloon or future satellite file is available to the forecast.

During preparation, a check revealed one current FART grid point whose dew point exceeded the temperature by 0.039 °C after the signed spatial interpolation. This was in the unmodified input with no test observations open. Preserve the exact baseline. Validate the cap where an adjustment actually occurs. Repeating the entire development search gave byte-identical scores and two identical coefficient files after that guard was corrected.

* Selection used 36,540 projected balloon matches in 2025. The selected configuration `wide` improved the average absolute relative humidity error from 17.274 to 16.480 percentage points. The matched fit with brightness temperatures hidden scored 17.165. Mean absolute dew point error went from 6.480 to 6.177 °C. Improvement for measured RH below 25%, from 25 to below 75% and at least 75% was .62, .75 and 1.42 percentage points respectively. Those data were used for selection.
* The test includes 46 distinct 2026 issue dates, all 24 hours, the first balloon flight at least two hours ahead (F02–13), 138 distinct valid times and 77 in-domain sites. The issue times and target balloon times are disjoint from both original microwave studies. Simulate an extra 20 minutes after each source file became public and separately 60 and 120 minutes. A newly acquired file can never travel backward in time to improve a prediction.
* The primary metric is average absolute relative humidity error in percentage points at +20 minutes over all matched measurements. Resample the 46 dates as units with 8,000 paired draws. Require positive lower bounds of two-sided 97.5% intervals for each of the two primary comparisons. Require improved errors in dry, intermediate and humid observations, better dew point and humidity mean squared error, and continued benefit over the current model at both larger delays. Also inspect per-lead errors, local availability and actual map continuity. A better moisture estimate alone does not establish a better rain forecast.

Reproduction uses `humidity_dates`, `humidity_weather`, `humidity_swaths`, `humidity_fit`, `humidity_lock` and `humidity_verify` in `scripts/fart_moisture`. The last command with `--forecast-only` repeated every forecast and the coverage arrays byte for byte at 07:58 UTC without opening the balloon answers.

### Result on the delayed calendar

At 07:59 UTC, after `2491d33` was on GitHub, Vibe reproduced the frozen forecasts and evaluated them against the reserved balloon flights. All predeclared score checks passed. The [detailed results](fart-humidity-results-20261227.json) have SHA-256 `f1e36b36438fee0ae32639580d934fae011122f48b5b06c33ca445ca4ecb019f`. The archive contains **61,420 forecast and balloon pairs**, including repeated predictions for 138 valid flight hours. Uncertainty is grouped by issue date. There were 46 issue dates, 1,104 launches and up to 77 in-domain balloon sites.

| Extra delivery delay | Timely upstream match | FART MAE | No brightness data | With ATMS | Improvement vs FART, 97.5% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 20 min | 41,734 | 18.185 | 18.002 | 17.309 | .877 [.757, .996] |
| 60 min | 38,411 | 18.185 | 18.022 | 17.411 | .774 [.664, .885] |
| 120 min | 32,619 | 18.185 | 18.048 | 17.588 | .597 [.501, .692] |

The numbers measure relative humidity in percentage points. The primary 20-minute test improved over FART on all 46 issue dates. The improvement over the control with identical support and withheld brightness temperatures was .693 [.576, .808] on average, with 44 better dates. In the dry, intermediate and wet observed groups the gains over FART were .719, .620 and 1.871. The very humid group still had 31.53 points of mean absolute error. The overall dry bias improved only from −5.41 to −5.14 points. Mean absolute 500 hPa dew point error fell from 6.56 to 6.24 °C. F02 through F13 all improved, with larger gains at F02 and F03. There was little change in locations without a timely observed footprint.

**Decision.** Move to a private operational trial. This result supports a limited 500 hPa moisture correction. It cannot establish changes to rainfall skill, convective timing or the rest of the atmospheric profile. Keep the forecast unchanged while checking those boundaries.

### Replay with local receipt times

`humidity_live` reuses `data/observations/atms` from the existing [microwave layer](https://www.vibeprojects.us/wx/static/atms.html). It requires the actual local receipt time of each NOAA-20 and NOAA-21 source granule to be at or before the issue time. A file containing some later additions can still supply earlier granules. Missing receipts, expired overpasses and empty spatial coverage make no correction. No satellite downloads occur during the forecast. The reader checks the spatial interpolation and anchor order in each FART issue. Balloon stations that did not report at launch are distinguished from the full set of 88 forecast sites.

The first seven replays ran on Vibe by 08:03 UTC. For 12 UTC verification (06:00 CST), 00–02 UTC preceded the local feed's first intake and gave zero correction. The 03/04/05/06 UTC launches had timely upstream observations at 63/45/22/8 of the 88 forecast sites. Acquiring the stored samples and computing increments took 0.04–0.10 s per launch. Trial data are in `humidity/live/`. The trial also stores fractional adjustments at F01 and F14–16 for continuity experiments outside the selected score window. Exclude those hours from claims based on the held-out F02–13 test. Keep real-time and reconstructed tests separate.

### Application between launches

The first eight private replays, 00–07 UTC, use the same local-receipt checks. `humidity_pilot` reconstructed all 77 in-domain balloon profiles from each public run. It stored the paired estimates for the 12 UTC flight at 08:17 UTC, before receiving those observations. A station can receive a small adjustment from nearby anchors even without its own direct upstream sample. An entire launch without any eligible observations gets zero adjustment everywhere.

Using a different predicted wind trajectory at every forecast hour allowed the sampled swath to change abruptly. Among the five launches with data, the largest adjacent-hour change in the **500 hPa dew point correction** was 6.68 °C and the largest change in the humidity correction was 10.67 percentage points. The public weather remained unaffected.

`humidity_curve` instead uses the single matched ATMS adjustment already verified for the first eligible balloon time, 2–13 hours from issue. Every brightness temperature is still available at issuance. Scale the increment linearly from zero at the later of F00 or the previous flight time. Decay it to zero by the earlier of F17 or the next flight time. Apply it after the FART pressure calibration, only in air above ground, with the same 5 °C limit and saturation checks. For these same station forecasts the largest incremental jumps fell to 0.65 °C and 2.47 points. The reference and adjusted values at the verifying hour were identical to those from the original private method, bit for bit, across all eight launches. The independent 46-date result applies only to those validating times. The surrounding hours are interpolation and still need operational checks.

## Deployable predictor and national checks

The release candidate reads the compact NOAA-20 and NOAA-21 ATMS archive already used by [the viewer](https://www.vibeprojects.us/wx/static/atms.html). `atms_columns` checks file identities and times, instrument, beam coordinates, angle, quality-screened brightness temperatures, and Vibe's local receipt cutoff. A bad hourly swath is skipped. The upstream sample needs at least three valid beams within 45 km and one within 32 km. It uses the FART forecast's above-terrain 700 hPa wind and falls back to a weighted layer where that surface lies underground.

`atms_adjust` uses the 92 fixed predictors from the [selection](fart-humidity-lock-20261227.json) with the approved weight identity. It changes the dew point by at most 5 °C at the first eligible balloon time. `humidity500` stores this one set of 88 station increments and the lead in the existing layer metadata. The national projection can influence neighboring pixels even if their own station has no beam match. After the ordinary FART layer calibration, the point reader and the renderer use identical weights and apply saturation and terrain checks. A missing or unusable pass gives zero increments. A forecast with no usable measurements keeps its original layer metadata. The atmospheric network and vertical residual model still receive their original inputs. Only dew point is changed, interpolating vertically from 700 to 400 hPa. The moisture-dependent diagnostics are then recalculated.

The deployable version reproduced the sealed increments exactly for all 291,456 anchors across the three data-delay trials. All 255,024 projected columns reproduced both RH and dew point exactly. Point replays with actual local receipts for 00–08 UTC matched the stored private pilot values. The 00–02 UTC replays with no data stayed unchanged. The point projection accumulates the 13 station weights in the same order as the sparse matrix used on the map. When comparing one sounding hour against a longer query, preserve the input batch length in each control. Existing layer calibration can differ at float32 roundoff between batch sizes.

`humidity_grid` compared the national F00–17 grids from three issues, 1,867,520 cells each. Every reconstructed control matched its original encoded 500 hPa humidity map at every cell. The table measures the change from adding the correction. Accuracy evaluation remains separate.

| Issue | Direct matches out of 88 | Largest dew point adjustment | Largest hourly change of that adjustment | Peak RH change | Additional CPU for all grid adjustments |
| --- | ---: | ---: | ---: | ---: | ---: |
| 03 UTC | 63 | 5.00 °C | 0.70 °C | 14.62 points | 1.32 s |
| 05 UTC | 22 | 2.88 °C | 0.41 °C | 8.63 points | 1.29 s |
| 07 UTC | 6 | 2.28 °C | 0.46 °C | 9.66 points | 1.28 s |

Supplemental diagnostics sampled 8,227 cells per hour per run. There were no changes to temperature, wind, heights, non-adjacent humidity, freezing level, shear or the warmest temperature used by the winter products. Diagnostics sensitive to humidity did change. The precipitation-type algorithm requires a continuous moist layer deep enough to support an origin for the precipitation. In 03 UTC, six of 4,712 jointly classified cells changed class, two lost classification and four gained one. In 05 UTC these counts were one of 3,762, zero lost and two gained. In 07 UTC only precipitable water changed in the sampled diagnostics. These are diagnostic sensitivities. They give no measured advantage for snowfall, precipitation type, instability or simulated echoes. More testing is needed before changing the public model.

The next check reserves all eleven 00–10 UTC forecasts of a single 12 UTC balloon flight. All corrections must have been computed before 11 UTC. Keep the published FART, geometry-only control and measured ATMS predictions together. Compare errors within station, then weight each station equally. Require at least 35 measured and 20 changed stations. A degradation from the public forecast over 0.50 RH points or 0.20 °C dew point at this flight holds the release. A pass is only a check against a large operational regression. The independent, paired 46-date result remains the primary reason for considering deployment.
