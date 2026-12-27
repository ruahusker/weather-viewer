# FART precipitation amounts and event probabilities · 27 December 2026

## Question

The hourly precipitation map is labeled **expected inches**. The rain network applies a wet-weather gate to a second network's distribution. It can drive a small expectation to almost zero while the forecast still reports a chance of rain. The consistency check was right to flag this in [the pressure and precipitation audit](fart-columns-20261227.md). Keep that check. For a nonnegative hourly total in inches, the three published chances on the 0–1 scale imply a lower bound of `0.01 P(0.01) + 0.09 P(0.10) + 0.40 P(0.50)`. A hard floor alone can produce many unwanted light accumulations.

## Development

The M1 replayed the FART precipitation networks in 2025 on 4,478,005 quality-controlled hourly reports. It also reconstructed three sets of 24 consecutive hours at daily cooperative gauge locations, ending at F24, F42 and F60. A different reporting time was drawn for every UTC verification date independently of amount. All three forecasts have the same valid time. Of 126,671 selected station–dates across 342 dates, 122,836 had finite water reports, giving 368,508 comparisons. This is development using an existing model that saw some 2025 weather. Real-time corrections were unavailable in these replays.

* The ungated estimate uses the FART hourly distribution's lower sum and tail, with a factor of 1.375. It slightly reduces hourly squared error and removes most of the hourly aggregate deficit in this sample. It retains the public probability of 0.01 inch. It combines the two FART estimates for 0.10 and 0.50 inch and enforces consistency with the mean. It is checked again at the rounding used by numerical maps.
* This choice increases absolute errors and can make genuinely dry areas look wet. For the last 24 hours ending at F60, the mean grew from 53% to 86% of the measured total, and RMSE fell 2.3%. But the proportion of dry reports with an expected amount of at least 0.01 inch rose from 21% to 67%. An expectation can exceed 0.01 even where rain is unlikely. It is a poor yes/no forecast.
* A separate model estimates the probability of at least 0.01 inch in 24 hours and the median amount. The simple model uses four variables from FART, the sum and maximum of hourly wet probabilities, the 24-hour expected amount and the ending lead. It estimates ordered probabilities, respecting the hourly union bounds. Use the fitted median for absolute-error comparisons. Replacing the expected amount with a median would break the meaning of several other products.
* Development used five validation folds with four-week groups, removing the adjacent weeks from training. At F60 the simple median reduced absolute error from 0.098 to 0.093 inch compared with the existing amount. Thresholding the new chance at 50% reduced false alarms on dry days to 9%, with detection falling from 63% to 41%. The probability score improved slightly against a fixed storm-duration estimate. This needs independent confirmation.

## Decision before opening 2026

The [frozen decision](fart-water-lock-20261227.json) contains the selected coefficients, test definitions and hashes. SHA-256 `c36cfa81de8be5d246327dce299dbb94e29ff752a850d0aeed500021b49ac336`. Compare the existing calculation, the floor, the probability blend and the selected mean. Use cooperative observers for the primary daily sample. Repeat with CoCoRaHS. Test hourly and daily squared errors, daily Brier loss against a fixed dependence approximation and daily median absolute error against the existing map. Use 5,000 paired resamples of whole seven-day blocks, pooling the three daily leads and keeping all station and time dependencies within each block. The four primary intervals are 98.75% each. Report false alarms, light rain, heavy amounts, 10:1 snow, Kuchera snow and the results by lead.

Private Vibe study files are in `data/performance/fart-moisture-20261227/amounts/`. Reproduction uses `rain_samples`, `rain_calendar`, `bridge`, `rain_daily`, `rain_score.evaluate` with `rain_amount.ALTERNATIVES`, `rain_dist_dev` and `rain_lock` under `scripts/fart_moisture/`. No live forecast changed.

## Hourly verification · 08:32 UTC

The decision and fit were published to GitHub at `515d8b5` before the M1 evaluated the 2026 inputs. The 4,343,154 matched hours cover 51 valid-week blocks. Different forecasts can share the same observations. Local tests use `rain_confirm hourly` followed by `rain_evidence hourly`. The hourly result SHA-256 is `53e35aca257cc97703e50ddf7c198107e2fb083b061b5c13324bdfae6e2a6691`.

* The selected expected amount reduced mean squared error by 0.99%, from .00108625 to .00107547 square inches. The 98.75% paired interval for the change was [−.00001403, −.00000791]. It won in 48 of 51 weeks. The mean was .003291 inch, much closer to the measured .003383 than the existing .002679. The selected amount passed every threshold check, including after packing. The old calculation failed the rounded lower bound on 1,014,822 of these eligible hours.
* **Do not replace the operational rain map on this evidence.** Absolute error increased by 14.2% (.004605 to .005259 inch), with increases in 50 of 51 weeks. The fraction of dry reports showing at least .01 inch rose from 5.51% to 6.99%. On the 38,990 hours with at least .10 inch observed, absolute error rose by .00245 inch, or 1.1%. Hourly probability scores at .10 and .50 inch did not improve. The new fit addresses expected amounts while leaving a serious visibility and detection tradeoff.

## Daily verification · 10:02 UTC

The M1 ran 2026 forecasts through the calibrated FART atmosphere. Each selected gauge has three windows of 24 consecutive hours ending at F24, F42 and F60, with the same valid time. Replays omit transient real-time corrections. Station networks can include nearby observers and the same storms. The 98.75% intervals below use paired resampling of 50 weeks in each network, with locations and lead times kept together.

| 2026 gauge reports | Valid forecast windows | Fixed probability Brier | Fitted Brier | Paired change, 98.75% interval | Weeks better |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cooperative, 342 dates | 328,617 | .129640 | .127621 | −.00202 [−.00310, −.00102] | 37 / 50 |
| CoCoRaHS, 340 dates | 402,063 | .128438 | .125163 | −.00327 [−.00455, −.00213] | 41 / 50 |

The event is **at least 0.01 inch of water in 24 hours**, including melted snow. The control combines FART hourly probabilities using fixed dependence. WX Viewer did not already have this daily probability for FART. Relative reductions in Brier loss were 1.56% and 2.55%. Both improved at each lead, with smaller gains at F60. With 50% as the dividing line, detection improved from 43.9% to 51.0% on cooperative reports and 46.6% to 53.6% on CoCoRaHS. False alarms on dry reports also increased from 6.4% to 8.3% and 5.7% to 7.4%. Average forecasts were 25.2% and 25.6% versus event frequencies of 25.1% and 27.5%. At F60, areas assigned 70–80% had rain only 62% and 69% of the time. Show probabilities with calibration limits, particularly late in the period.

The four-input fit clips to the maximum hourly probability and the sum of hourly probabilities capped at one. These bounds are exact for the union of hourly events. For a total, several subthreshold hours could add up to a measurable day. Its upper clip is an empirical modeling choice. Verify consistency with existing six-hour and heavy-rain products before release.

**Keep the existing amount maps.** The selected mean reduced 24-hour squared error by 4.85% and 3.47% while increasing average absolute error by 12.15% and 11.45%. The rate of measurable predictions on dry reports nearly tripled. Absolute snow errors also increased on both networks, by 12.8–15.3% for Kuchera and 14.4–19.8% for 10 to 1. Replacing the amount with the median would reduce overall absolute error by 6.73% and 5.28%, yet increase mean absolute error on observed totals of at least an inch from 1.29 to 1.39 and 1.29 to 1.40 inches.

Use `rain_confirm predict --source` with each network, then `rain_confirm score --source` with its recorded receipt, and `rain_evidence`. Keep the `amounts` directory as the first argument in all three commands. The `predictions.npz` receipts for `cooperative` and `daily` are `80c3b12fc22018ebb58142a778b31cbe45737a21e3e36f68c043ba0565826c83` and `3344c5b3db96f1bee5e8d89a6af2cd210b59c4a92d8862735ff7c9ac9b7083a1`. The 9,051 unmatched cooperative windows have missing water values and are excluded. No probability layer has been released on these checks alone.

### Preparing the daily probability for a map · 10:16 UTC

Placement on the viewer requires one probability per cell and trailing window. Leave the existing hourly and 6-hour probabilities and heavy-amount probabilities unchanged. A 24-hour measurable total must be at least as likely as any fully contained six-hour wet event and as a half-inch or greater total in the same 24 hours. Use the maximum of the frozen chance, the 19 contained six-hour forecasts and the half-inch probability. The operational half-inch event already bounds the 1-inch probability. Test the displayed values after 0.01 percentage point rounding. A preliminary 2025 check of the first 84 dates changed 5,720 of 91,191 forecasts by more than .000001 and reduced Brier loss from .11797 to .11790. These 2025 dates were available for development.

The next checks reuse both 2026 samples above. They are **secondary consistency checks**. All 2026 raw scores above were already known when this procedure was specified. Do not refit or change any threshold. Require the two-sided 98.75% interval to remain below zero relative to fixed dependence on each network, no increase over fixed at any of the three leads, and no increase in pooled loss over the original fit greater than .0002 in either network. That tolerance is one tenth of the smaller original gain. Require exact forecast identities, matching support and counts, agreement within .000001 with the original raw probability, and no failures of the event hierarchy after packing. Require an end-to-end private check of memory, runtime, old-product parity, missing inputs, the web API and display before release. Monitor new cases separately. Do not extrapolate into F61–84.

The checksums at this decision are SHA-256.

| File | Digest |
| --- | --- |
| `pipeline/plains/wet_day.py` | `80c94faa984b54d046d4eaa4d19dcb80c3ff7b4e47ea77b24cf800cb8cb907b1` |
| `scripts/fart_moisture/rain_nested.py` | `3d083bad03c1ade10e1cb8269505720ded5062bb5b7222c82e49c5373115b141` |
| `scripts/fart_moisture/wet_day_check.py` | `6c9eab3a3a180fae3a7e1c56873848b8653396a689c5f351573cc62be09d82cd` |
| `scripts/fart_moisture/rain_evidence.py` | `7548dd8ae9a31954d436d3bec6fe28c5819fb1e158f19a573ae61095474a428a` |

### Display consistency and precipitation checks · 10:59 UTC

The secondary consistency test passed on each network. These are the same 2026 samples used in the original probability study. No additional fit or threshold changes were made. Negative changes in Brier loss favor the new map.

| Network | Windows | Fixed | Original fit | Nested map | 98.75% paired interval vs fixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Cooperative](fart-wet-cooperative-20261227.json) | 328,617 | .129640 | .127621 | .127519 | −.003202 to −.001106 |
| [CoCoRaHS](fart-wet-daily-20261227.json) | 402,063 | .128438 | .125163 | .124974 | −.004762 to −.002318 |

Each network provided 50 weekly blocks. Nesting raised 15,046 and 17,993 forecasts respectively, with zero hierarchical failures. The maximum absolute discrepancy from the original probabilities was 0.00000012 in fractions. The relative reductions against the fixed control are 1.64% and 2.70%. The probability of precipitation was measured over 24-hour windows ending at F24, F42 and F60. Intervening hours are within the fitted range. No controls or results here come from another model.

| Lead | Cooperative fixed → map | CoCoRaHS fixed → map |
| --- | ---: | ---: |
| F24 | .108849 → .105312 | .106373 → .100804 |
| F42 | .128817 → .126841 | .127257 → .123685 |
| F60 | .151254 → .150406 | .151684 → .150432 |

The cooperative F60 interval includes zero. Across all leads, at 50% the new map detected 51.2% and 53.8% of wet windows. It also called 8.3% and 7.4% of dry windows wet. A probability threshold is a user decision, and the map shows the full chance. Average chances were 25.3% and 25.7% against frequencies of 25.1% and 27.5%. Do not interpret a lower mean squared probability error as better amounts or a guarantee for an individual event.

An [M1 check](fart-wet-parity-20261227.json) of all 4,343,154 eligible historical station-hours at the 14 stored leads found zero differences in existing QPF from sharing the distribution calculation. The alternative auxiliary depth differed from the test calculation by at most 9.4 × 10⁻¹⁰ inch. It is internal to the new probability calculation. The public rain, snow, phase and hourly probability formulas stay intact.

For replication use `wet_parity` with the local training path, amounts directory and output file. The site evidence covers the 14 archived leads. `wet_national` exercises all 60 on cached observations. `wet_package` verifies both network records, the fitted calibration, predictor hashes and time separation, then stages the optional companion `fart-wet-day-v1` with manifest SHA-256 `7c298907287452861fe356fea2e3c4fb8ddee7957ba9479bf57a375fe78c0139`. Staging does not enable it. An opt-in service release and viewer checks are separate.

### Publisher release · 11:09 UTC

On Vibe, a private replay of 09Z through hour 60 produced all 37 maps at 3,328 × 1,976. The 69,098,240 values over the forecast grid passed probability bounds and time-window checks. A sample of 159 grid blocks matched the existing hourly amount calculation exactly. The incremental calculation took 10.72 seconds and rendering 8.25 seconds on the replay host. These are measurements of this path alone. The live service runs other calculations concurrently.

The desktop and phone layouts both passed `tests/fart-wet-day.browser.cjs` with a temporary, loopback-only FastAPI instance using private maps and grids. The test checks the map list, points inside and outside the available hours, the grid endpoint, both legends, the product button, downloaded frames and a drag from the first to last hour. Set `WX_TEST_RUN` and `WX_TEST_URL` for an explicit forecast and site, with `WX_PLAYWRIGHT_PATH` and `WX_CHROMIUM` if needed.

Vibe completed the 10Z issue before the switch. At 11:08:50 UTC the idle publisher was restarted on r29. Both staged and mounted checks passed for 240 files, 15 companions and snapshot digest `2ecbcfc25f034b7bd19e6a85e87bc00ba45e9f10f98fcc39732505cbf10ea742`. The only new enabled companion is `fart-wet-day-v1`. The 500 hPa humidity experiment remains off. Older forecasts do not advertise the new layer. Keep their original products.

To roll back r29 while it is still the active snapshot, use the existing idle-window release procedure in [the handoff](FART-HANDOFF.md#staging-activation-and-rollback). The Vibe research directory `data/performance/fart-moisture-20261227` holds the exact pre-change `rollback-r28b.conf` and checked manual helper `swap29.py`. Run it with `r29 r28b check`, then `r29 r28b install` only during idle with no ongoing publication. Recheck the mounted r28b pin from the handoff and the public status. This preserves existing forecasts. Do not run this helper from a newer snapshot or as a scheduled job.

### First public issue · 12:01 UTC

The 11Z r29 forecast made [F24](https://www.vibeprojects.us/wx/?view=models&model=plains&run=2026122711&param=pop_24h&fxx=24) available during processing and finished F60 at 12:01:01 UTC. Both the phone and desktop tests passed against the public site. The point API gave the right period and percentage units at F60 for Kansas City, Seattle, Raleigh, Washington and Dallas–Fort Worth. The published F60 values were 4.76%, 79.86%, 7.86%, 28.16% and 4.06%, respectively.

All 37 public images decoded at 3,328 × 1,976. Each matched its server file byte for byte and had a unique digest. [Checking the full numerical archive](../scripts/fart_moisture/wet_published.py) verified 69,098,240 probabilities. The 24-hour value matched the largest included shorter-period or heavier-event probability at 2,900,812 cells and exceeded that floor at the remaining 66,197,428. No ordering or range errors occurred.

The local evidence under `$D/amounts` is `url-2026122711.json` (SHA-256 `bef8704b5facc0af9c86c55f0f1eb5facb3a94a33cbafdee1da65544d6b70517`) and `published-2026122711-60.json` (SHA-256 `8910a15bc79d76d613e580bea5f1129975ffcd73f703f8dd01ec8b3b2c7c0da9`). Public deep links expire with the six-run retention window. These checks cover delivery and consistency. Forecast accuracy for this issue requires observations after the window closes.
