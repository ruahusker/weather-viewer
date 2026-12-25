# FART accuracy roadmap

**Research notes · December 25, 2026 · baseline r12**

[Operating handoff](FART-HANDOFF.md) · [Radar study](fart-continental-reflectivity.md) · [84-hour evaluation](fart-84-hour-verification/README.md) · [Processing benchmark](fart-mac-processing-20261225.md)

**First experiment.** Give FART an hour of storm history. Test whether a sequence of radar scans, cloud-top temperatures and lightning observations helps it locate the next storm, keep a mature storm alive and let a weakening storm disappear. Begin with the current sensors and output grid. This isolates the value of more frequent measurements before buying data or moving processing.

Everything below is a proposal. No new feed or server change was enabled by this note. See [Priority 1–3 campaign results (25 Dec 2026)](fart-priority-campaign-20261225.md) for the first completed architecture experiments against `r12`:

- **`StormUNet-v1` (2D residual U-Net):** F07–12 composite 20 dBZ CSI rose `0.0932 → 0.1593` (95% weekly CI `[+0.0167, +0.1139]`) and F04–06 35 dBZ CSI rose `0.0724 → 0.1094` (bias `0.34 → 0.96`); `r12` still leads F01–03 via explicit `bounded-advection-v2` tracking. Next step: layer tracking onto `StormUNet` and re-verify on a fresh holdout.
- **`SynopticPlainsNet-v1` (NDBC buoys + 6h Evolution + spatial dropout):** Controlled 2026 buoy ablation showed statistically significant improvements on **both** temperature and pressure from F12 through F48 (peaking at `−0.0516 hPa` at F36 and `−0.0377 °F` at F48). Needs a full ~20k-step run with GOES-West and North American border stations.
- **`SpatialDownscaler-v1` (3DEP terrain MLP):** Beat held-out ASOS (`−0.102 °F`) and `25–50 km` USCRN (`−0.021 °F`), but degraded remote `≥50 km` USCRN (`+0.237 °F`). Rejected due to airport-to-rural distribution shift; future attempts must train on non-airport stations (keeping USCRN reserved).
- **`QPFDistNet-v1` (ordinal/quantile QPF):** Lower hourly MAE at every lead group (up to `−23.7%` at F49–60), −2 to −10 pts lower wet-hour FAR, and 3.8×–25.5× higher F04–24 `≥0.10"` CSI across 4.34M valid 2026 gauge pairs. See the [overnight campaign report](fart-overnight-campaign-20261225.md) for the full 24h audit: `1.00″` rain CSI jumped 2.8×–9.5× and `3.0″`/`6.0″` snow hits rose 2×–11×, **but** aggressive `wet_cutoff=0.20–0.35` regressed `1.0″` Kuchera COOP snow hits (failed live gate). Remove the `0.01 in/hr` floor and soften the light-snow cutoff in the next round.

See the [overnight campaign report (25 Dec 2026)](fart-overnight-campaign-20261225.md) for the follow-up gates keeping `r12` live:
- **`StormUNet-v1 + bounded-advection-v2` (4,084 cases):** Strong on `spatial_check` F04–12, but failed disjoint `echo-audit-v2_pooled` (2,342 cases) on F04–06 20 dBZ and F07–12 35 dBZ; scale beyond 5 training radar sites and 4.2k steps.
- **`SynopticPlainsNet-v1` (3 × 20k steps):** ASOS raw T gap vs `v2a` shrunk 71–75% (`F24: +0.418 → +0.120°F`, `F48: +0.306 → +0.076°F`), statistically tied `v2a` on rural USCRN F01/F48, and confirmed significant ASOS F12–48 NDBC buoy gains — **recommended next move is grafting NDBC buoy attention onto `v2a` (`v3`) rather than training a smaller backbone from scratch.**

## What needs work

| Forecast | Evidence from FART | What to improve |
|---|---|---|
| Storms at hours 1–12 | The [continental study](fart-continental-reflectivity.md) found stronger evidence of improvement within 33 km than at an exact grid cell. Strong returns still had low placement scores. | Separate missed initiation, wrong motion, excessive decay and false storms. Keep narrow cores without inventing detail. |
| Rain and snow | In the [December 24 05Z case](fart-hrrr-verification-20261223.md#december-24-with-storm-tracking), FART detected 89% of wet station hours, but 41.2% of its wet forecasts were false alarms. One case cannot establish a typical rate. | Reduce light precipitation spread while preserving heavier events. Check timing, phase and totals separately. |
| Temperature and wind | An [older national replay](fart-hrrr-verification-20261223.md#temperature) had 1.13°F mean absolute error at hour one at airports and 2.44°F at independent sites. The samples differ. | Test places far from airports, valleys, ridgelines, coastlines and nighttime inversions. |
| Days two and three | In the [extension test](fart-84-hour-verification/README.md), mean absolute temperature error was 5.38°F at hours 61–84 and gust error was 5.04 mph. | Measure incoming weather farther upstream and improve the transition from hour 60 to 61. |

## Which inputs to try, in order

### 1. Follow each storm for an hour

The current motion estimate uses two scenes about 20 minutes apart. The satellite path uses GOES-19 infrared band 13 and water-vapor band 9. Lightning already contributes some short-term trends. The first change should test how these measurements evolve together.

1. Preserve the current release as the baseline. Reconstruct the preceding 60 minutes using the actual scan times. Start with a 5-minute timeline where observations permit. Include time since observation and a missing-data flag for every source. Keep clear air distinct from an absent scan.
2. Test radar history alone. Track changes in echo area, core strength, height and convergence from radial velocities. Repeat with cloud-top cooling and water-vapor changes, then with lightning growth and decay. Score each addition separately on the same launches.
3. Compare a few extra GOES bands and GOES-West coverage over the Pacific and Rockies. Use measured radiances or brightness temperatures. Correct for satellite viewing angle and cloud displacement using only eligible observations and geometry.
4. Add differential reflectivity, differential phase and correlation coefficient from Level II as predictors. FART already uses correlation for some filtering. Check whether these extra measurements help separate rain, hail and melting snow. Exclude site identifiers as shortcuts and test missing radars, range edges and beam blockage.

Start in `pipeline/plains/{motion,sensors,volume,lightning,echo_domain,storm_live}.py`. See [NOAA Level II measurements](https://www.ncei.noaa.gov/products/radar/next-generation-weather-radar) and [GOES imagery and lightning](https://www.ncei.noaa.gov/products/goes-terrestrial-weather-abi-glm).

### 2. Improve precipitation amounts and winter forecasts

Use quality-checked observed gauge increments for rain amounts. Train separate predictions for whether precipitation occurs and how much falls when it does. Evaluate first wet hour, missed heavy hours, false alarms, wet-area bias, dry spells, and 1-, 6- and 24-hour amounts. Account for gauge resets and reporting windows. Never label missing reports as zero.

For winter, pair reliable snowfall and liquid-equivalent measurements over the **same interval**. Use balloon temperature and moisture profiles, surface wet-bulb temperature and measured radar structure. Compare snow occurrence, rain-to-snow timing and accumulation against observations. Keep 10:1 and Kuchera output as separate diagnostics. Do not train on either rendered snow map. Hold out entire winter storms, including mixed precipitation.

### 3. Detect fronts and outflows between hourly reports

The December 25 00Z issue accepted 8,935 CWOP reports, including 8,573 with pressure. Start by improving how those observations are used. FART already estimates three-hour pressure changes. Test 5-, 15-, 30- and 60-minute changes in pressure, wind, temperature and dew point where the reporting cadence allows. Check the timing of observed frontal passages.

Build changes from consecutive readings at the **same instrument**. Keep station pressure, altimeter setting and sea-level pressure distinct. Remove stuck sensors, duplicate sites, abrupt sensor resets and persistent temperature exposure errors. Anchor the personal stations to nearby independent ASOS and mesonet instruments. Limit the influence of dense neighborhoods. Keep personal locations private. Check actual report delay before using a feed in real time. [NOAA ASOS archive](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC00544) · [MADIS observation timing](https://madis.ncep.noaa.gov/madis_OMO.shtml)

### 4. Fill gaps between balloon launches

Test aircraft water-vapor reports on climbs and descents. First count fresh profiles by altitude, hour and distance from forecast sites across the Plains. Look for gaps at night and away from major airports. NOAA lists WVSS-II as public in real time, with general public access to other aircraft reports after 48 hours. Verify the feed, permissions and actual latency. Delayed reports can support historical verification. Exclude unavailable reports from simulated live inputs. [NOAA aircraft access rules](https://madis.ncep.noaa.gov/acars_restrictions.shtml)

Compare with existing balloon and Doppler observations. Score humidity, temperature, wind-vector error, shear and inversion depth on independent profiles. Evaluate 850 and 925 mb only above ground. Preserve the terrain mask.

### 5. Look upstream for the 24–84 hour forecast

Test direct microwave measurements from polar satellites over the North Pacific, western North America and Canada. Start with a small set of [ATMS](https://star.nesdis.noaa.gov/jpss/ATMS.php) brightness-temperature channels. Retain swath time, viewing angle and missing coverage. Avoid retrieved profiles that use a model background. Test added buoy and ship reports of winds, air temperature and pressure after checking provenance, units and position.

On land, evaluate measured soil temperature, soil moisture, snow depth and radiation for overnight lows and afternoon highs. Preserve USCRN as an independent check. Choose other stations with permission for ingestion. Score hours 24–48, 49–60 and 61–84 separately, including changes across hour 61. These experiments need many weather systems and seasons.

## How to decide whether an idea worked

- **Protect the observation-only rule.** Allow direct measurements, instrument calibration, static geography, time and FART's own eligible estimates. Reject forecast products, reanalysis, model-assisted observation corrections, model-filled gaps and third-party model quality flags. Save source, units, observation time, arrival time and a file hash. Use only what would have arrived by the issue cutoff.
- **Freeze the test before looking at the answer.** Pick a baseline, dates, regions, lead groups and primary metric in advance. Keep storms, stations and date blocks separate across training, tuning and final evaluation. Previously inspected examples are useful diagnostics. Reserve new cases for promotion, with enough separation to prevent overlapping 84-hour targets. Keep observations from dry days and sensor outages.
- **Measure accuracy and coverage together.** At 20 and 35 dBZ report critical success index for exact placement and fractions skill score within 33 km for nearby coverage, plus false alarms, misses and area bias. Break out hours 1–3, 4–6 and 7–12. Compare rain probabilities with Brier score, amounts and surface fields with mean absolute error, and wind with vector error. Report sample sizes, missing coverage and uncertainty by resampling whole weather periods. Verify storms crossing former radar boundaries. Treat unobserved ocean cells as unknown.
- **Require a useful gain.** Compare each candidate with the frozen FART baseline on identical observations. Check for damage to other leads, strong storms, independent stations and sparse regions. Keep the existing release checks and document any tradeoff. A sharper-looking map or a single successful forecast cannot establish a general improvement.
- **Use HRRR only for a separate scorecard.** After the FART choice is locked, compare both forecasts against later observations at matching issues, valid times and locations. Never use HRRR data, errors or scores to select features, weights or thresholds. Report only the leads both forecasts provide.

## Learning and processing

The existing hourly and daily learners make limited corrections once verified history is sufficient. They do not retrain the radar, upper-air or extended-range networks. Check accepted changes against the unadjusted output. A future experiment could train a candidate periodically on newer observations in an isolated workspace, keep the deployed release fixed during testing and require independent validation before promotion.

Keep hourly production on Vibe and GPU training on the Mac for now. The [two-hour benchmark](fart-mac-processing-20261225.md) found the Mac CPU quicker for that workload. Its GPU saved little time per forecast. If inputs grow, measure the cost of preparing radar and satellite observations on the Mac, including transfer latency and the effect of a missed connection. Use an isolated full-cycle test before moving the publisher. Preserve the 57-minute first-attempt budget, fallback without the Mac, six visible runs and two downloaded runs.
