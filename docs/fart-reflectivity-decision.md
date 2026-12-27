# How we will judge FART reflectivity, hours 13–60

**Decision to make.** Should one change to FART’s simulated composite radar replace the version currently on the site? Keep the existing version if the evidence is weak or the change leaves false echoes behind moving storms. Work on hours 0–12, new sensors, wind and other products stays parked.

## What counts as a better forecast

Use [NEXRAD Level II](https://www.ncei.noaa.gov/products/radar/next-generation-weather-radar) reflectivity measured at the forecast's valid time. Construct the composite from the measured elevations. Compare the current FART algorithm and one challenger on exactly the same launch, lead, observation coverage and 3 km grid. Use the same forecast weather, initialization, and random texture in both. No other model supplies inputs or targets. Keep verification observations out of both forecasts.

The first number to read is **Fractions Skill Score (FSS) at 20 dBZ in 33 km squares**. In each 11 × 11 square, compare the share of cells with an echo at or above the threshold. A small displacement can still earn partial credit. A score of 1 is a perfect agreement of fractions. It is not a percent correct. [MET verification guide](https://dtcenter.org/sites/default/files/community-code/met/docs/user-guide/MET_Users_Guide_v8.0.pdf#page=414)

| Question | Measure | What could fool it |
| --- | --- | --- |
| Did FART put the rain band in the right area? | FSS at 33 km, with a 99 km check for broad patterns | A larger rain shield can raise FSS. Repeat with the same forecast area in both versions. |
| Did it identify actual echoes? | Hits divided by observed echoes, and critical success index (hits divided by hits + misses + false alarms) | Predicting an echo everywhere increases detection. Include dry locations and completely missed events. |
| How much extra weather did it invent? | False cells per 1,000 observed below the threshold, false fraction of predicted echoes, and total forecast versus observed area | One ratio can improve even as more clear locations receive a false echo. |
| Did echoes form and clear on time? | Onset and exit skill over one and two hours. Count stale echoes when radar clears and retained echoes where radar stays active. | Simply erasing echoes reduces trails. Compare on the same earlier hits for both methods and check the continuing storms. |
| Did the improvement survive beyond large systems? | Separate weak returns (5 dBZ), the main 20 dBZ test and stronger cores at 35 and 45 dBZ. Split dry, small and organized cases. | A few widespread storms can dominate the pooled result. |

**Why both false-alarm measures matter.** In an [earlier, separate replay](fart-moisture-results-20261227.md#where-the-gains-come-from), 20 dBZ FSS at hours 36–60 rose from .1215 to .1716. But false forecasts rose from about 10 to 16 per 1,000 locations below 20 dBZ. When both forecasts were limited to the same area, FSS was .2633 versus .2645, with no clear placement advantage. That change stayed off the site.

### Fair comparison

- Use the [reserved calendar](fart-following-dates-20261227.json). It spans 120 dates, ten radar sites per date, 106 distinct sites and three consecutive valid hours. Test F13–15, F24–26, F36–38, F48–50 and F58–60. Report each window. The last three test the hardest long-range problem. The first two check the earlier forecast and the transition after F12. These are samples across the range. They do not verify all 48 hours individually.
- Historical replays use the r27e reflectivity algorithm that remains in r29. They cannot exactly reconstruct all live adjustments. Report actual issued forecasts separately. The forecast grids are based only on FART's own observation-driven pipeline.
- Use real [scan times and coverage](../scripts/fart_moisture/samples.py). The scan midpoint must be within seven minutes of the target and the scan must start after the launch. Use finite radar returns between 15.1 and 143.9 km from the radar. The [neighborhood score](../scripts/fart_moisture/metrics.py) requires a measured center with at least 90% coverage. Missing data never count as dry. This test cannot certify the open ocean, radar shadows, or rainfall reaching the surface.
- For [equal-area placement](../scripts/fart_moisture/placement.py), keep as many strongest cells in each map as the smaller prediction has above threshold. Rank using only forecasts. The comparison applies where both maps forecast some echo. An empty map still counts in the main scores.
- Keep a storm's sites and forecast leads together. Estimate uncertainty with 8,000 paired resamples of seven-day blocks. Multiple launches verifying against one scan are not independent storms. Reserve the 2026 outcomes for a single check after selecting one method on 2025 development dates. Record the code, weights, tolerances and forecast checksums before that comparison.

### Decision rule

On December 27 at 13:18 UTC, the owner chose a limit of **three additional false echoes per 1,000 observed cells below 20 dBZ**. This replaces the provisional one-cell allowance. The other limits are project recommendations for this experiment. Use one existing candidate, the `narrow` rule from the previously opened 2025 pilot with the `point` fit. That pilot already informed selection. A successful replay on those dates only qualifies a method for independent testing.

| Check on the late group | Requirement |
| --- | --- |
| Main score | Improve FSS at 20 dBZ and 33 km by at least .010 on the 0–1 scale. On reserved dates require the paired 95% interval for the gain to be above zero. |
| Placement | With the same forecast area, 20 dBZ FSS must improve. Keep the uncertainty interval and the number of comparable cases visible. |
| Detection | Increase both detection and critical success index at 20 dBZ. |
| False alarms | Allow up to 3 additional false cells per 1,000 measured below 20 dBZ (an increase of at most 0.3 percentage points). The fraction of forecast 20 dBZ echoes that are false must stay flat or fall. Report actual counts. |
| Trails and missed clearing | Among common prior hits where radar cleared, allow no more than one percentage point more lingering echoes. Among common prior hits where radar stayed active, allow no more than one point less retention. Report onset and exit scores too. |
| Other strengths | Do not lower 5 dBZ FSS. Preserve all pixels at 35 dBZ and above, including their intensity. |
| Other forecast hours | Check earlier sample windows separately. Do not trade away their skill to win at F36–60. |

The preliminary screen uses the [2025 paired development archive](../scripts/fart_moisture/late_replay.py). Each pair is one hour apart and ends at F24, F36, F48 or F60. The primary group uses the last three endpoints. Use F24 as an earlier check. If the candidate fails a requirement on the development set, record a hold and leave the independent radar sample available for a future improvement.

### Publication decision

Report a clear **hold** or **eligible for a national trial**. A positive test is followed by a separate national check of the F12–13 handoff, motion and false boundaries, unchanged stronger cores, runtime, memory, disk rotation and the ability to finish the normal 84-hour release on schedule. Never deploy on an attractive example map or on a single score alone.
