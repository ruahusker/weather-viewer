# Continental simulated reflectivity in FART

[Operating guide](FART-HANDOFF.md) · [Radar research](fart-radar-detail/README.md) · [Forecast viewer](https://www.vibeprojects.us/wx/?view=models&model=plains&param=reflectivity&fxx=1)

## What changed

The earlier FART forecast kept each product inside its initial radar mosaic. This made individual radar footprints visible over the Atlantic, near the Canadian border and wherever neighboring scans were missing. The first repair removed hatching and softened incomplete launch histories on the map. It could not predict a return on the other side of a coverage limit.

At F00 the three reflectivity fields still represent measurements. Preserve their missing cells. At F01–12 the continental forecast can simulate an echo anywhere on the 3 km grid. A fully available field contains 1,867,520 predictions, including clear cells. Negative 32 is the clear code. A missing measurement is distinct from a clear return. At F13 the simulated reflectivity products end. Other products can continue to F84.

[Inspect a 17 UTC replay for every lead and layer](https://www.vibeprojects.us/wx/static/fart-radar/continental.html). This case was used for visual development. The replay was reconstructed from archived launch inputs. The previous maps use the originally stored fields. Both versions use the viewer palette and their own coverage treatment. Images use native grid coordinates with state boundaries. Live Leaflet overlays have a separate projection to Web Mercator.

## A forecast at one cell

1. **Prepare the observations.** Use a pair of measured GOES-East infrared window and water vapor views about 20 minutes apart. The sector provides the interior. The optional full disk supplement checks the observation and file creation times, platform and bands. A short download budget protects the rest of the run. The supplement and sector are combined across a 90 km transition where both are available.
2. **Estimate motion.** A cloud feature can move, grow colder or warm. The algorithm integrates the displacement on a coarser grid, then samples the original high resolution measurements at the final upstream position. It also keeps a local view. Repeated interpolation of the displayed image would lose narrow features.
3. **Simulate the continental field.** Two networks use the local and upstream cloud features with FART's own calibrated surface and upper-air forecasts. This path has no radar predictors or radar-site coordinates. The networks learned from later measured returns. They estimate the probability of exceeding several reflectivity levels for each product. The deterministic conversion uses the local cloud anomaly and cooling to locate the stronger parts of a system. The probabilities remain available in the research results.
4. **Limit extrapolation over water.** From 145 to 325 km to the fourth nearest forecast station, the continental predictor transitions toward the satellite-only estimate where usable imagery exists. With missing imagery it falls back to FART weather predictors. This estimate is much less constrained over water. No other weather forecast fills the gaps.
5. **Use tracked storms where reliable.** A separate pair of networks forecasts radar evolution from the initial scans and FART's own atmospheric fields. This path can form or decay echoes. Its influence depends on the fraction of usable observations in the surrounding history window and a broader neighborhood. Clear measurements count toward that support. The blend is continuous across the union of nearby radar footprints. A partial outer sweep without a sampled column receives extra scrutiny.
6. **Keep discrete features.** The blend accounts for the difference between averaging dBZ and averaging linear reflectivity. From hour 2 through 4 the constraint on losing stronger tracked cells ramps up. It uses the predicted storm at that hour, so it releases a cell as the storm decays. Measured cloud contrast can moderate weak, broad returns. There is no random noise or cosmetic sharpening. Keep the 1 km estimate at or below the composite value.
7. **Render and serve.** A complete forecast bypasses the old coverage fade. The display threshold is 5 dBZ. The forecast and the point query use the same stored grid. Precipitation type uses FART's simulated composite return and atmospheric profile. Hail, echo tops and integrated liquid still need the radar column and have shorter windows.

This produces estimates, including some false echoes. Strong storms can be displaced or disappear too quickly. The forecast has no independent observations of distant oceanic storms during verification. Neither a smooth coast nor a single successful case establishes accuracy there.

## Files and failure checks

| File in pipeline/plains | Responsibility |
|---|---|
| `echo_satellite.py`, `abi_history.py`, `echo_full_disk.py` | Archived launch images, channel projection, timing and live supplement |
| `echo_environment.py`, `echo_examples.py`, `echo_domain.py` | Motion, weather features, current and upstream views, 3 km prediction batches |
| `echo_background.py`, `train_echo_background.py`, `echo_reliability.py`, `echo_texture.py` | Network, training, probability conversion and local contrast |
| `echo_blend.py`, `echo_anchor.py`, `storm_live.py` | Coverage weighting and matching the two forecasts at the same lead |
| `echo_scores.py`, `echo_compare.py`, `echo_metrics.py` | Matched comparisons, probability skill, intensity, spatial skill and edge counts |
| `echo_holdout.py`, `echo_holdout_cases.py`, `echo_verify.py` | Reserved locations, alternate atmosphere replay, receipts and acceptance |
| `companions.py`, `publish.py`, `render.py`, `streaming.py`, `audit.py` | Bundle validation, forecast execution, publishing, incremental frames and numerical checks |

Inspect `run_meta.json → plains.echo_domain` for version, domain size, `uses_radar`, `uses_satellite` and `full_disk`. The last field records the supplemental pair. A missing pair can leave the sector available. The publisher keeps F00 observational even after a sensor outage. Read each product's actual hour list. A simulated field can begin at F01. Inspect `plains.observations.echo_simulation` by hour and layer for the total, radar coverage and returns beyond coverage at 5 and 20 dBZ. Counts refer to cells, including multiple cells per storm. The run's `observations.json` carries the supplemental scene identifiers. The pinned evaluation is `simulation.json`. Keep that file linked in both progressive and complete releases. The older `growth.json` describes the tracked component alone.

## Earlier experiments

The source calendar selects one lead per date. It does not inspect the weather to choose cases. For the first two trials the Mac trained two members for 7,200 steps each on its Apple GPU. There were 1,712 dates and 6,451,133 eligible cells through December 2024. The development set contained 357 dates in 2025 with 10,538,346 cells. The satellite networks excluded 14 coastal sites from both sets, including seven along the Atlantic. Those sites provide a geographic test for that component. The entire forecast system has seen historical radar and station observations.

The first 2026 evaluation used 346 dates and 2,326 site and time combinations. The radar-free component beat the atmosphere-only predictor on composite 20 dBZ Brier score by 1.80%. The combined forecast failed its prespecified base reflectivity test. Its 20 dBZ critical success index fell from 0.191 to 0.164 and its 33 km fractions skill score fell from 0.447 to 0.420. The first blend was withheld. Its files remain in the private `revised/` folder on Vibe and `held-back/` on the Mac.

The second blend uses the very same networks and probability cutoffs. The constraints were compared using 1,473 development site and time combinations, with 18 cloud contrast and growth settings. The selected settings are `start=13`, `rise=0.80` and `detail=8`. This version improved the composite 20 dBZ development CSI from 0.204 to 0.215 and FSS from 0.472 to 0.505. It covered about 9% more area than observed at this threshold. These are development numbers.

The second selection was locked at 19:25 UTC on December 24, before scoring the alternate sample. The two machines agreed on the selection receipt `eded35c6165eed1cea973bbf9e5c716140eb930bbf6456ec7ccffd64f7a69c1c`. Repeating the earlier test confirmed that the stand-alone component scores and the tracked baseline were unchanged. The combined base CSI was now 0.190 and FSS 0.459. This repeat is diagnostic because the first results were already known.

The second evaluation used forecasts 11 hours away from each original issue time and six other radar sites per date. Each selected position in the frozen catalog is at least 480 km from that date's seven original positions and from the other five new ones. The roster was fixed before retrieval. Its SHA-256 is `206359e93ce62d367847baa8c5155d625f83f2b4e51c31e1ffbfed8e6a26eb76`. Some observations are missing. The calendar covers the same year and some of the same weather systems. The large cell counts do not represent independent storms.

The second evaluation used 340 usable dates and 1,957 site launches. The combined forecast improved the 20 dBZ point and neighborhood scores on all three layers. With all radar withheld, the mean squared probability error at 1 km was 0.05% higher than the station-only forecast. At the base it was 0.20% higher. Both results failed the release check. This version stayed private in `anchored/`.

## Expanded training and the independent check

The Mac trained two fresh networks with 10,800 optimizer steps each on the Apple GPU. The expanded sample drew from the original calendar and five additional separated stations per date. There were 12,767,165 eligible examples over 1,718 launch dates from 2020–24. Development used 357 dates in 2025. The two selected checkpoints were at global steps 2,400 and 14,400. Selection is by the later-year objective. The last step does not necessarily generalize best.

A direct loss trains the station branch on all eligible examples. At inland locations, mix its exceedance probabilities with the joint probabilities using a separate weight per hour and layer. A common weight across thresholds preserves their ordering. Learn the weights from the mean squared probability error at 5, 20 and 35 dBZ, with three times the weight for 20. Pool nearby leads and resample whole weeks 1,536 times. Use the 16th percentile of the estimated response and fit a non-increasing sequence between zero and one. At F12 the resulting joint weights are 0.50 for composite, 0.42 at 1 km and 0.41 for base. This changes how the network uses the cloud signal. It does not spatially smooth the radar map. Calibration and cutoff fitting accept the development calendar only, including its 24 UTC launches keyed to the preceding selection day.

The final check combines two rosters chosen before acquisition. The new launch times are six hours on either side of the original hour modulo 24. There are four radar tiles at each time. The eight new sites are at least 480 km apart and at least 320 km from earlier test positions for that date and positions verifying at the same UTC time. Each verification tile has radius less than 144 km. The two samples are always scored together. Missing reports are omitted without substituting other sites. Sharing 2026 weather limits what the results say about other years.

The selection receipt was frozen at 23:17 UTC on December 24 before checking either group. Both hosts produced identical verification reports. On 345 calendar days there were 689 usable launches and 2,634 site launches at 106 radar sites. Each launch tests one lead. The echo-free areas inside a valid radar scan count. Missing observations are excluded.

| Product | 20 dBZ CSI, prior → new | 20 dBZ 33 km FSS, prior → new | 35 dBZ CSI, prior → new | 35 dBZ 33 km FSS, prior → new |
|---|---|---|---|---|
| Composite | 0.2447 → 0.2498 | 0.5418 → 0.5646 | 0.1077 → 0.1166 | 0.3297 → 0.3496 |
| 1 km | 0.2286 → 0.2337 | 0.5252 → 0.5461 | 0.0547 → 0.0628 | 0.1991 → 0.2239 |
| Base | 0.2157 → 0.2139 | 0.4928 → 0.5039 | 0.0474 → 0.0477 | 0.1808 → 0.1825 |

These are pooled F01–12 results on common radar-supported cells. CSI divides hits by hits plus misses and false alarms. FSS checks nearby coverage. Larger values are better. The slight decrease in base CSI at 20 dBZ and the low absolute skill for strong returns are real limitations. Neither visual detail nor broad coverage establishes precise storm location. The separate radar-free check reduced 20 dBZ probability error relative to station-only forecasts by 2.16% for composite, 1.42% at 1 km and 1.40% for base. The 95% intervals from resampling the 50 weeks were 1.35–2.95%, 0.57–2.29% and 0.57–2.26% respectively.

The release checks keep the existing limits. A member must match its training receipt, candidate hashes, source, parent, calendar and chronology. Each component must beat the weather-only Brier score at 20 dBZ and meet coverage, bias and spatial skill checks. In common radar coverage the 20 dBZ CSI loss may be at most 0.020 and the 33 km FSS loss at most 0.025 for each layer in both hours 1–3 and 1–12. This test of covered cells uses full radar confidence on each cropped tile. The coverage transition needs separate full-domain checks. A score at 35 dBZ is reported separately because the 20 dBZ criteria cannot guarantee placement of stronger cores.

### How consistent was the change?

For composite reflectivity at 20 dBZ, resampling the same 50 calendar weeks 5,000 times gave a 95% interval of −0.0017 to +0.0121 for the change in CSI. The point estimate rose by 0.0051, but the interval includes zero. For the 33 km FSS the change was +0.0228 with an interval of +0.0114 to +0.0353. Near the Atlantic the CSI interval was −0.0038 to +0.0407 and the FSS interval was +0.0107 to +0.0821. This gives stronger evidence for improved storm coverage nearby than for exact placement in a 3 km cell. These paired intervals are in `expanded/paired-intervals.json`.

### Did it reduce the outlines of radar sites?

The [24 December 17Z replay](https://www.vibeprojects.us/wx/static/fart-radar/continental.html) compares the released weights with the previously issued maps. For each hour from F01 through F12 we examined adjacent cells straddling the **old** footprint on the 3 km grid. We counted pairs with a return at or above 20 dBZ on only one side. Blank cells outside the old field count as below threshold for this display diagnostic only. The skill scores exclude missing observations.

| Area and product | Earlier | Continental |
|---|---:|---:|
| Full grid, composite | 25,198 | 3,329 |
| Atlantic, composite | 12,016 | 1,348 |
| Atlantic, 1 km | 10,582 | 2,480 |
| Atlantic, base | 10,401 | 1,301 |

The Atlantic composite count fell by about 89%. At the lower display threshold of 5 dBZ it fell from 18,464 to 1,464. An actual storm may cross a footprint, so some adjacent cells should differ. This one case measures how often an echo stops at the former boundary. It cannot establish that all rings disappeared or that an offshore echo occurred. See `replay/edge-new.log` and the comparison against subsequent scans. Hour zero still shows real radar limitations.

### First live run

The first operational issue was December 25 at 00Z. It used local radar, recent GOES sector images and the supplementary full disk. The first simulated hour appeared at 00:22 UTC. At 00:28:52 UTC we preserved a numeric comparison set and hashes of 26 F00–12 images before the first verifying hour. All 39 public images for the three layers were checked against the stored fields. The 26 hashes still matched after the run finished at 00:59:57 UTC. Numerical forecast skill and public image consistency are separate checks.

## Reproducing and checking the release

The [resume notes](FART-ECHO-RESUME.md) identify the job, paths, host roles and recovery commands. Preserve the archives and their provenance. The exact code and digests are in `data/performance/fart-open-radar-20261224/expanded/` on Vibe. `src/` holds copies of the recipe source. `recipe.sha256` pins the code and `before-check.sha256` pins the eight training and development artifacts. `challenge.json` and `compare-challenge.json` contain the two scoring paths. The final verification report has SHA-256 `dfeb2c57f5c9c2b779d4952d8e1b7161c81546da48f22eb8fcef17640a6e815b`. The selection receipt has SHA-256 `582a947e796c2f84a53b3a810112201066497730a435d26c6b0246d4017061b1`.

The following are the main module calls on the Mac. Use a separate workspace for new research. Keep the approved directory immutable. The normal Mac reader is `.venv/bin/python`. Raw NEXRAD retrieval uses `probes/later-env/bin/python`. The two archives and all station geometry must match the held-out historical context. Vibe collected part of the raw sample when the Mac lid interrupted remote access. It used the identical frozen calendars and collection code. Both machines checked the rosters before accepting transferred cases.

```bash
export PYTHONPATH=. WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1
export WX_PLAINS_TRAIN_DEVICE=mps OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=.venv/bin/python
# The original site, ranks 0–1, station replay and sector archive are prerequisites.
for k in 2 3 4
do
  probes/later-env/bin/python -m pipeline.plains.storm_spatial train "$k" || exit 1
  WX_PLAINS_EXTENDED=0 "$py" -m pipeline.plains.storm_cases --spatial train --rank "$k" || exit 1
done
"$py" -m pipeline.plains.echo_examples expanded --workers 3
"$py" -m pipeline.plains.train_echo_background
"$py" -m pipeline.plains.echo_scores calibrate
"$py" -m pipeline.plains.echo_scores development
"$py" -m pipeline.plains.echo_compare development
(
  cd data/plains/conus/training/echo_continental_v3
  test ! -e before-check.sha256 || exit 1
  shasum -a256 network-1.pt network-2.pt cutoffs.npy response.npy selection.json scores.jsonl development.json compare-development.json > before-check.sha256
)
```

The following steps reproduce the original check. Use fresh observations for evaluating future changes.

```bash
for sample in v2a v2b
do
  export WX_PLAINS_ECHO_AUDIT=$sample
  "$py" -m pipeline.plains.echo_holdout design
  "$py" -m pipeline.plains.echo_holdout clouds --workers 2
  WX_PLAINS_EXTENDED=0 "$py" -m pipeline.plains.echo_holdout_cases atmosphere
  for slot in 0 1 2 3
  do
    probes/later-env/bin/python -m pipeline.plains.echo_holdout radar --slot "$slot" || exit 1
    WX_PLAINS_EXTENDED=0 "$py" -m pipeline.plains.echo_holdout_cases radar --slot "$slot" || exit 1
  done
  "$py" -m pipeline.plains.echo_holdout_cases prepare --workers 2
done
unset WX_PLAINS_ECHO_AUDIT
"$py" -m pipeline.plains.echo_scores challenge
"$py" -m pipeline.plains.echo_compare challenge
"$py" -m pipeline.plains.echo_verify data/plains/conus/training/echo_continental_v3
```

The publisher confirms the radar companion verification digest, the exact base model, the source and the manifest before using this bundle. Raw observations and FART are the only weather inputs. The separate HRRR comparison cannot select weights, tune thresholds or affect the public run.
