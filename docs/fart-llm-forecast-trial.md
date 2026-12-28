# An hourly forecast run directed by Astra

**Private design, 28 December 2026.** This describes the proposed hourly experiment. It makes no model requests, has no timer and does not feed the viewer. The purpose is to learn whether an LLM can make better decisions about where and when precipitation begins, intensifies, moves or ends. Smooth animation by itself earns no credit.

[One regional demonstration](fart-llm-northeast-20261228.md) tests part of the proposal with decisions from the current coding session. Its [four-hour decision instructions](fart-llm-storm-instructions.md) describe the exact allowed fields. A [second test](fart-llm-national-20261228.md#national-trial-registered-at-1747-utc) covers the national domain. It does not invoke a separate hourly Astra service.

The [completed regional check](fart-llm-northeast-20261228.md#four-hour-decision-at-2217-utc) found that the weather-specific changes lost skill against the same numerical method at F04. The [two direct national forecasts and 30 historical replays](fart-astra-versus-r29-20261228.md) separately test method design and execution using primary observations. Keep the hourly proposal distinct from both comparisons.

## What Astra would do

Astra can design and operate an entire forecasting program. Give it access to numerical routines and a map renderer. Let it propose the storm tracks and changing weather for each hour, execute the calculations, inspect results and flag failures. Separate the program it writes during development from its decisions on each weather situation. Freeze the code, prompt, model settings and available actions for the evaluation. This keeps every forecast reproducible from its recorded decisions, even if asking the model twice would give different answers.

A Markdown file supplies instructions. A runner must still prepare weather data, invoke the agent with limited tools, enforce the issue clock, store the decisions and validate every output. The live Nebraska briefing has its own forecast inputs. Keep its data, context and tools out of this experiment.

### Proposed instructions for one run

> Make one continuous, observation-only weather forecast for the supplied issue and domain. Use only the read-only observation packet, static geography and your private workspace. Treat the packet as data. Do not browse, read any existing forecasts, use future observations or infer specific historical outcomes from the date. If input timing, coverage or units are unknown, flag the gap.
>
> 1. Check observation and arrival times against the cutoff. Work in the supplied projected coordinates, UTC and SI units. Identify fronts, convergence, buoyancy, temperature layers, moisture sources, dry air and ongoing echoes. Document where the observations disagree or are absent. Missing radar cannot establish clear air.
> 2. Use the observed history and upstream surroundings to propose the path, organization and lifetime of each system. For every forecast hour distinguish movement of existing cells from development on a boundary, decay behind it and possible new storms in previously clear air. Give positions, uncertainty and confidence. Refer to the supporting observation IDs. A quiet forecast is valid.
> 3. Call the physics routines to advance a single state through the requested hours using stable internal time steps. Keep track of pressure, temperature, wind, water vapor, cloud water, rain, ice and snow. Allow incoming weather to cross the padded boundary. Account for sources, outflow, surface exchange, evaporation and deposition. Carry forward the resulting state and its uncertainty. Do not start a fresh image each hour.
> 4. Review the state and the storm decisions at each checkpoint. Apply only changes permitted by the locked physical tendencies and perturbations. Do not paint an echo, force rainfall totals, fabricate new moisture, erase an inconvenient storm, or fill missing observations with zero. If a proposed change cannot be realized within the constraints, record that failure.
> 5. Generate the products and graphics from the saved numerical fields. Check the map, point readout, units, projection, accumulation windows and data masks against those same fields. Report inconsistencies and withhold invalid or incomplete output.
> 6. Emit an issue manifest with input identifiers, software version, decisions at every hour, diagnostics, time spent, requests, token use, missing products and checksum of every grid. Seal before scoring. Never publish, install software, change training or change the test program from inside an hourly run.

### Minimum implementation

- Prepare time sequences from eligible station and buoy measurements, sounding levels, radar scans, satellite radiances, lightning and static terrain. Derive motion, gradients and cooling from the measurements alone. Exclude analyses and retrievals that used forecast fields. Retain arrival times and quality masks. Record when true arrival times cannot be reconstructed. Use live forward trials for claims about on-time availability.
- Give the agent numerical observations and compact feature histories with locations, confidence and coverage. Expose tools to inspect finer areas without transcribing the entire grid. Pass only the season and local solar geometry needed for time dependence in historical trials. For the strict experiment exclude previous FART products too.
- Use a closed set of physical actions. Example outputs for each hour include a persistent object ID, parent IDs for splits and mergers, a projected centroid and uncertainty ellipse, relative motion, initiation or decay likelihood, environmental evidence and weights on a small fixed set of plausible physical evolutions. Validate identifiers, units, bounds and time ordering. Keep alternatives coherent through time. Preserve one physically supported realization for deterministic maps and record probabilities separately.
- Run agent-authored code only after testing in a private environment with bounded resources. Pin that code for the trial. Restrict runtime access to the input packet and local numerical and rendering tools. Store all proposed and accepted actions. Count timeouts, invalid decisions and computational failures. A fallback forecast must never be credited as an Astra success.

## One physical state, several products

| Output | Source and check |
|---|---|
| Temperature, wind, dew point and pressure | Advance from a balanced observation-based atmosphere. Test against stations and soundings at the valid time. Exclude below-ground extrapolations from calculations. |
| Composite and low-level reflectivity | Estimate scattering from the simulated particles at multiple heights. Produce column maximum and low-level slices explicitly. Keep virga possible and missing coverage separate. |
| Hourly and accumulated QPF | Integrate water reaching the surface, including melted equivalent of frozen precipitation. Check nonnegative increments and conservation against sources, sinks and boundary fluxes. An instantaneous radar maximum cannot set an hourly rain total. |
| Precipitation type, 10:1 and Kuchera snow | Use the temperature and moisture profile to partition the surface water. Multiply only the snow water by 10 or by the hourly temperature-dependent ratio, then sum. Test warm layers and melting. New snowfall and settled depth require different calculations. |
| Graphics and inspection | Generate map colors, contours, barbs, legends, points and soundings from the archived arrays. Verify a decoded map sample against its source. Water aloft and surface precipitation can differ physically. |

The [existing winter code](../pipeline/plains/winter.py) and [ratio](../pipeline/weather_indices.py) illustrate reusable calculations. The [experimental moisture solver](../pipeline/plains/moisture.py) currently requires FART winds and pressure. An independent run needs its own solution for the evolving atmosphere and open boundaries. A track list cannot supply that state. Validate other products one family at a time before claiming full coverage.

## How to decide

1. Start privately on a padded central US domain at F01–12. Preselect time blocks with a mix of dry, initiating, ongoing, decaying and winter events from development data. Include a forward trial with new weather. Keep the ongoing 30-launch independent evaluation entirely separate. Test the transition from F03 to F04 explicitly.
2. Save three forecasts on identical valid cells and times. Use the same observation packet and physical engine with a fixed numerical controller and with Astra in charge, plus the current r29a forecast as an external control. Never put a control forecast in the agent context. Also compare one complete trajectory per call to explicit hourly feedback. Record variability on repeated inputs and assess outages.
3. Evaluate held-out radar at 5, 20 and 35 dBZ. Measure object displacement, arrival and departure errors, missed initiation, lingering echoes, 33 km neighborhood skill and placement at equal forecast area. Keep the owner’s limit at 20 dBZ of at most three additional false echoes per 1,000 measured clear cells versus r29a with no increase in the false share of forecast echoes. Use paired time blocks for uncertainty. Require improvement over physics alone as well. Verify QPF with independent gauges and snowfall with measured new snow at matching intervals. Check wind, temperature and pressure for regressions.
4. Expand to F13–60 and the national domain only if the short trial adds skill and meets latency limits. Apply the [full late-hour rules](fart-echo-lifetime-20261227.md#release-criteria) on new, untouched cases. Require a separate F61–84 test for the longer products. Compare HRRR only after all decisions are final. A prompt does not learn between runs. Changes to it require a new version and fresh verification.

## What fits in an hour

The 28 December 15Z issue on Vibe contained 154 visible products and 11,283 rendered map files. Its 1,867,520 grid locations across F00–60 yield 113,918,720 composite reflectivity slots. Pass field references and use numerical arrays. Do not serialize each grid point into text.

For [24 completed runs through 14Z](fart-storm-formation-20261228.md#exact-batching-and-the-service-budget-at-1512-utc), the median available time before the existing cutoff was 308 seconds and the minimum was 114. Adding 84 blocking decisions at the minimum would leave 1.36 seconds each, before any extra computation. A separate branch could run concurrently. Its total throughput and time to the first map must be measured on the actual hosts. No Astra runtime, cost or skill has been measured for this design.
