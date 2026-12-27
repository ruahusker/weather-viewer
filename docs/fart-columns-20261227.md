# Giving the hourly forecast more time to finish

## What changed in r28a

Seven national maps and an all-lead check were run against the same December 27 03Z FART data from r27e. The map generator now keeps adjacent cells together in memory within each pressure level and variable. It computes the log-pressure correction only between forecast anchors. The mixed-layer parcel routine reads the same arrangement. Small sounding queries retain their original calculation.

Source [7c43a0b](../scripts/fart_moisture/profile_cost.py) changed only `columns.py` and `parcels.py` in the operational code. The r28a snapshot also changes the bind path in the publisher override. It keeps r27e's model weights, observation inputs, RAM guard, scheduler, renderers, coverage, 84-hour horizon and all 14 companion packages. The mounted base remains `fart-conus-v2a`.

## Paired CPU measurements

| Check | Values compared | r27e (CPU s) | r28a (CPU s) | Reduction |
|---|---:|---:|---:|---:|
| 1,867,520 cells each at F00, 06, 13, 38, 60, 63, 84 | 270,790,400 | 163.04 | 132.81 | 18.54% |
| 60,243 cells, every 31st cell at each of F00–84 | 106,087,923 | 70.50 | 57.90 | 17.88% |

Both runs required identical data types and exact values with missing cells at the same positions. There were zero mismatches. These checks overlap and measure vertical diagnostics alone. CPU savings in parallel workers may translate into a much smaller improvement in the time to publish. The 03Z release had less than a minute to spare.

The private snapshot checks covered 233 files plus 14 companions. All 89 focused tests passed, including profile comparisons, diagnostics, the extension, streaming, winter products and retention. The full existing grid audit still identifies a separate problem, described below. No validation rule was relaxed.

## Hourly rain inconsistency on r27e

The private validation used the actual r27e 03Z maps and numbers. It checked sounding agreement at 11 leads and the grid and map inventory. The standard full numerical audit stopped at the first F01 hourly rain failure. A separate diagnostic counted every failed numerical check over all 85 hours. The only failure type was the relationship between rain chances and expected depth.

For nonnegative hourly rainfall, define `p`, `t`, `f` as the probabilities of at least 0.01, 0.10, 0.50 inches, each expressed as a fraction. Even if every event were exactly at its threshold, the average would be at least `0.01 p + 0.09 t + 0.40 f` inches. This counts each part of the distribution once. The existing audit allows 0.0006 inches for packed precision.

The QPF companion suppresses small amounts when its own wet probability is low. The displayed rain probabilities are based on a different part of FART. They can still imply more rain than the expected amount. This happened in 11,561,217 of 112,051,200 cell-hours (10.32%) at F01–60, including 126,204 at F01 and 336,824 at F60. The count includes ocean cells. It does not measure forecast error against observations. This was present in the archived forecast before r28a. These diagnostics do not depend on the new memory layout.

Compare candidate solutions against direct gauges, plus independent 24-hour observer reports for liquid and snowfall. Hold the raw precipitation input to the reflectivity generator fixed to keep comparisons paired. Do not use this issue to change any echo weights.

## Evidence and rollback

Private Vibe files under `data/performance/fart-moisture-20261227/` include `cost-national.json`, `cost-all-leads.json`, `logs/r28a-fixed-focus.log`, `logs/audit-28-2026122703-g.log`, `logs/survey-2026122703.log`, `logs/verify-r28a-staged.log` and `rollback-r27e.conf`. Check the current mount with the matching hash in the [handoff](FART-HANDOFF.md#production-identity-at-handoff). To revert, restore r27e's verified override between issues using the [switch procedure](FART-HANDOFF.md#staging-activation-and-rollback). No weights or active links need changing.

## Activation

Vibe published the 04Z r27e cycle at 05:12:23 UTC in 3,374.3 seconds. The site returned six complete cycles, 153 parameters and 11,246 maps. F60, F61 and F84 temperature files and point values were checked over HTTPS. At 05:12:33 UTC the publisher was idle, held no update lease and had no children. The exclusive write lock was available. Only the publisher was restarted. Its new mounted snapshot passed `scripts/check_fart_release.py` and the public model status endpoint returned `v2a · r28a`. The first eligible r28a observation cutoff is 05Z.

## First completed cycle

The 05Z r28a cycle published at 06:07:53 UTC on 27 December in 3,097.1 seconds, with 349.9 seconds left on its clock. The previous 04Z cycle took 3,374.3 seconds. Machine load and atmospheric inputs differ between launches. The controlled calculation benchmark above is better evidence for a causal speedup. F60 finished at 06:00:33. The tail still waited for memory at F71 and F77.

The public status showed r28a and updated during rendering. After publication the six listed complete runs were 00Z through 05Z. The advertised hours agreed with the grid index for all 153 parameters, and all 11,246 WebP files were nonempty. F60, F61 and F84 temperature maps matched the served bytes and decoded at 3,328 by 1,976 pixels. The three point queries returned 37.98, 42.22 and 41.38 °F at 41.26° N, 95.94° W. The reflectivity and precipitation type products go through F60, 1 km reflectivity through F12. The verification receipt is `logs/public-2026122705.log`.
