# Storm development before FART reflectivity

**Private experiment, begun 27 December 2026 at 23:17 UTC.** The public run remains r29a. All experiment paths live outside the viewer and the production release tree. The [earlier input study](fart-moist-precursor-20261227.md#what-the-generator-can-learn-from-the-6-km-fields) found that point sampling passed only 36.0% of native 6 km columns directly into the coarse predictor. The old adapter preserved zero rain probability and the generator prohibited echoes over 69.9% of missed late 20 dBZ pixels. Turning off weather support everywhere caused too many false returns.

## Question and decision before verification

Do native, evolving 6 km fields add useful information about where echoes develop, grow, persist and clear? Use them **before** the 3 km generator samples precipitation. Forecast inputs may use only the issue's FART station and sounding forecasts driven by observations, fixed geography, FART's own weights, physical equations and FART's seeded noise. No forecast, analysis or derived product from an external model may enter this experiment. No later observations, launch or radar target in the input tensor. The physics is guided by three-hourly forecasts of the same launch. It is not an independent free-running NWP model. Training uses direct NEXRAD Level II observations as labels. The radar archive is never a predictor.

Use four paired arms with the same baseline atmosphere and noise.

1. Reconstruct the unchanged public r29a late-echo algorithm. Its generator is the same as r29. Require an independent check against the existing replay on 3,159 overlapping 2025 maps.
2. Train a weather-only control with the same architecture and training procedure. Zero out the extra physical inputs.
3. Train the storm network on the full, aligned 6 km physics and the same weather. This is the decision arm.
4. Break the location correspondence of the physics at inference while retaining the same weights and weather. Measure whether the true positions matter.

Use 2024 and 2025 for fitting and development. Keep every target from a launch day together. Use a single locked comparison on new 2026 valid times. Follow the [release criteria](fart-echo-lifetime-20261227.md#release-criteria) and [owner's false-cover limit](fart-reflectivity-decision.md#decision-rule). Freeze code, configuration, weights, predictions, scoring and radar inventory before the join. No threshold or variant chosen on the 2026 outcomes can qualify. A miss keeps the challenger private.

- Primary F36–60, 20 dBZ in 33 km squares. Require at least +.010 FSS with the paired 95% interval above zero over 8,000 week-block resamples. Require improved equal-area placement, critical success index and detection. Allow at most 3 additional false echoes per 1,000 measured clear cells. The fraction of forecast echoes that are false cannot rise.
- Preserve 5 dBZ skill and exact membership and intensity at or above 35 dBZ. Freeze F13–15 entirely. Protect pooled F13–35 skill and CSI. Report F13–23, F24–35, F36–47 and F48–60 separately, including timing and development. Check both the new support region and the existing supported region.
- At one and two hours, compare common initial hits. Allow at most one percentage point more lingering after dissipation or one point less retention of continuing echoes. Require evidence of improved development or clearing beyond a blanket change in coverage. Report entry, exit, changes in separation between retention and lingering, and behavior near the transition to updated fields.
- A gain against r29a alone cannot establish a contribution from physics. Check the matched weather-only and location controls. A private national transition, movement, seam, delivery, fallback and runtime check is also necessary for rollout. A patch replay cannot certify an operational switch.

## Schedule selected by clocks and geography

[Case selection](../scripts/fart_storm/cases.py) uses one launch per date and seven three-hour windows per launch, with 16 radars at least 320 km apart in each window. All 106 national sites appear in each cohort. Missing measurements stay missing, including missing pixels in a partially covered map. Never replace a site or day because of its weather. Measure with the [same site, time and range checks](../scripts/fart_moisture/following_verify.py) as the earlier studies. Count scan requests before availability checks.

| Group | Year | Launches | Integration hours | F13–23 | F24–35 | F36–47 | F48–60 | Total maps |
|---|---|---|---|---|---|---|---|---|
| fit | 2025 | 24 | 1,371 | 1,888 | 2,000 | 2,112 | 2,064 | 8,064 |
| extra | 2024 | 12 | 689 | 960 | 1,008 | 1,008 | 1,056 | 4,032 |
| reserve | 2026 | 30 | 1,734 | 1,872 | 2,256 | 2,880 | 3,072 | 10,080 |

The [reserve](../scripts/fart_storm/reserve.py) uses 630 distinct verification hours. It excludes 3,518 earlier radar verification hours, including [short-range studies](../scripts/fart_storm/earlier.py), and avoids their sites and sites within 320 km for six hours either side. The 30 launches span all months, at least 172 hours apart. Weather systems can still recur across samples. All leads F13 through F60 are represented. The initial geographic selection found too few eligible stations on a proposed window. Feasibility is now checked before the calendar draw. No radar values or quality scores informed the selection.

The [M5 station path](../scripts/fart_storm/station.py) uses the same frozen core and air companions as earlier replays. Only the requested dates change. The additional 30 launches have full air support to F60. The [r29a replay](../scripts/fart_storm/reference.py) uses original patch weather, weather-derived prior and support, 700 mb wind-advected noise, fixed network, random seed and small-echo cleanup. It does not reconstruct every live adjustment or the precise noise field on the entire country. The comparison is against a matched r29a retrospective control.

## Integration and verification

- [M1 solver](../scripts/fart_storm/physics.py) · National 466,870-column grid at 6 km with 12 terrain-following layers, eight CPU workers. No drawing or radar labels. Save the 80 × 80 native neighborhood before any decimation, with five states h−2 through h+2 per three-hour sequence. Each prediction uses only the states through its own lead. Positive wind components point to increasing column and row. Per-site coordinates use the native stagger relative to the output, including even and odd center positions.
- The 18-second test failed stability before F01 at cell 250320. Discarded. The 12-second trial ran through F06 in 116.86 seconds, with peak rain .915 versus .911 at 9 seconds. The solver checks water closure within .01 mm, finite state and maximum transport Courant number below one every hour. If a launch fails, discard the entire trajectory and restart it at 9 seconds.
- [M5 weather](../scripts/fart_storm/weather.py) · The 3 km baseline inputs remain unchanged. The network receives a separate aligned history. Hide temperature, humidity, wind, motion and shear where a required level lies below the surface. Check geometry, clocks, hashes, pressure inputs and masks independently.
- [Radar](../scripts/fart_storm/radar.py) · The initial M5 decoder import lacked optional netCDF4. No scans from that failed pass entered the experiment. Reuse the existing isolated Level II decoder initialization. Check receipt and individual file digests, actual times and locations. Require separate sealed forecasts before preparing the reserve labels.

## Evidence and locations

Vibe workspace `/home/main/weather-viewer`. For scripts use `python -m scripts.fart_storm.<module> J ...` with the project environment, `WX_PLAINS_DOMAIN=conus`, `WX_PLAINS_EXTENDED=1` and the **60-hour core**. Limit numerical library thread counts to one. Do not run this test against public output directories.

| Machine | J |
|---|---|
| Vibe | `data/performance/fart-moisture-20261227/analysis-20261227` |
| M1 | `/Users/steve/plains-ai/research/fart-moisture-20261227/results/analysis-20261227` |
| M5 | `/Users/steveblum/plains-m5/research/fart-moisture-20261227/results/analysis-20261227` |

Each Mac uses the research project's `.venv/bin/python` and its private FART observation archive. The test resides in `J/storm` with logs under `logs/`, calendars under `rosters/` and separate group folders. Each method is bound to its sources and calendar. Preserve all receipts. The trial does not add a timer, public fields or retention rules.

| Record | SHA-256 |
|---|---|
| Public r29a | `9ef280c7bd81b3769af742d161588aace04a8dd779cb82436a0be9dd7b8f2af2` |
| Generator source | `ca94dad85ab42577a550962c8dd10e12487fa94c7b11b7f4a642aab938938287` |
| [Roster fit](fart-storm-rosters-20261228/fit.json) | `571529bfbbb4899fe9cfc303d056b303b63f72ff802884ec194b4f9d1b710bb3` |
| [Roster extra](fart-storm-rosters-20261228/extra.json) | `37cccd0aa9040e532a9dee7f3864bd8fec10d3e0f2bb8f6ac47b5f68dffd4280` |
| [Roster reserve](fart-storm-rosters-20261228/reserve.json) | `e18c65fbc0541cd3a28a83f05622260c4bf5243058f574aa08854536de168083` |
| Reference station method | `aa1fd2392edfbd82e02b9ec0fbc6dc57d36b33574ac752a44a31dfbc02df5fc3` |
| Reserve station receipt | `40fcc35a3ced34e70deead7968140b6bfe6b6ba7be19adf51525028d08666e12` |
