# Does a fresh Astra decision improve the forecast?

Private retrospective study, registered December 28 at 19:48 UTC. [Study overview and the separate 18Z direct forecast](../fart-astra-versus-r29-20261228.md). [Experiment log](../fart-storm-formation-20261228.md). The live release stays on r29a.

## Results on the full 2026 replay

**Keep FART r29a.** It placed 20 dBZ echoes better than the Astra forecast with issue-specific decisions on 25 of 30 dates. Both forecasts missed a large share of observed echoes. The difference is large enough to matter even after grouping all nearby radars and lead times by launch. This comparison says nothing about whether either forecast matches HRRR.

[Download the radar comparison](https://github.com/ruahusker/weather-viewer/raw/refs/heads/main/docs/fart-astra-archive-20261228/review.html). Open the file in a browser, then choose the date and the three-hour example. The 30 dates include 74 distinct sequences. See June 15 at 18Z for a large echo that all three forecast methods captured to different degrees. June 24 at 06Z shows a large miss in all three. The largest observed area is intentionally selected for each example by default. These images illustrate the forecasts. The scores below include **every available scene**. [Selection and binning](../../scripts/fart_astra/review.py) · [File receipt](review.json)

[All scores by issue, lead and period](report.json) · [Recount and distribution of misses](diagnosis.json) · [Model instructions](engine/FORECAST.md) · [Recorded decisions](decisions/README.md) · [Input schedule](schedule.json) · [Forecast receipt](sealed.json)

| Radar check | r29a | Astra program | Astra with decisions |
|---|---:|---:|---:|
| 20 dBZ FSS, hours 13–60 | .22292 | .05116 | .05581 |
| Hours 13–35 | .29665 | .06136 | .07119 |
| Hours 36–60 | .16154 | .04395 | .04473 |
| Detection, hours 13–60 | 9.43% | 1.95% | 2.15% |
| Critical success index | .07468 | .01715 | .01876 |
| Forecast echoes that were false | 73.58% | 87.64% | 87.14% |
| False calls per 1,000 clear cells | 14.33 | 7.56 | 7.95 |
| 5 dBZ FSS | .2177 | .1050 | .1146 |
| 35 dBZ FSS | .0457 | .0258 | .0263 |
| 35 dBZ peaks matched within 24 km | 737 | 97 | 95 |

FSS is Fractions Skill Score in 33 km squares. A perfect match scores one. The radar sample includes 9,783 of 10,080 scenes and 69,973,223 measured cell comparisons. Radars overlap. All comparisons use identical measurable coverage. At 20 dBZ the change with issue-specific decisions against r29a was −.1671 with a paired 95% interval of −.2413 to −.0836. The interval for F36–60 alone was wider, −.2260 to +.0103. The more restrictive 9,306-scene subset also favored FART, .22157 versus .05792.

The [independent recount](../../scripts/fart_astra/diagnosis.py) reproduced the hits and false alarms exactly and recalculated FSS using integer window sums and double precision. **Missing systems were the biggest loss.** Of all observed cells meeting 20 dBZ, 86.7% were in an hour and radar footprint with no corresponding forecast echo anywhere in that measurable footprint for Astra with decisions. This was 57.0% for r29a. Moving an existing cell cannot solve those cases. At 35 dBZ, the radar saw 28,029 peaks. FART forecast 3,382 and matched 737. Astra with decisions forecast 553 and matched 95. Peaks were matched one to one. Repeated sightings and overlapping sites are included.

On the 92,988 predicted cells per method retained by reducing each frame to the smaller forecast area, Astra with decisions scored .1983 versus .1881 for r29a. The change interval was −.0699 to +.1073. This placement check excludes frames where one side had no echo. It does not establish a placement advantage. For observed dry-to-wet changes across one hour, critical success was .0231 for FART and .0019 for Astra with decisions. For wet-to-dry changes it was .0251 and .0026. The second false-alarm condition fails even though Astra meets the extra-false-coverage limit. Forecasting too little can reduce total false alarms while making a higher share of the calls wrong.

### What did the fresh inference add?

Compared to its own fixed program, the fresh Astra decision added .00465 FSS, paired interval +.0013 to +.0088. It helped on 16 launches, hurt on six and tied on eight. Its F13–35 gain was .00983, falling to .00078 at F36–60. Of 183 regions chosen by the forecaster, 103 favored convection, 74 favored broader precipitation and six suppressed development. The latest direct intervention ended at F53. Later differences came from the evolving weather simulation. The change was too small to close the gap.

### When the forecasts disagreed

The [four-way table](agreement.json) counts observed radar, FART, the Astra program and Astra with fresh decisions at the same cell and valid hour. The [recount](../../scripts/fart_astra/agreement.py) reproduced the original counts for all four thresholds. The table below concerns 20 dBZ from F13 through F60. The two forecast columns compare FART with Astra including decisions.

| FART | Astra | Measured comparisons | Observed echoes | Observed share |
|---|---|---:|---:|---:|
| Echo | Echo | 21,689 | 9,069 | 41.81% |
| Echo | Clear | 1,270,427 | 332,329 | 26.16% |
| Clear | Echo | 583,586 | 68,769 | 11.78% |
| Clear | Clear | 68,097,521 | 3,210,890 | 4.72% |

Of 3,279,659 echoes missed by FART, Astra identified 68,769, or **2.10%**. The 514,817 additional false calls correspond to **7.76 per thousand radar-clear comparisons**. The paired 95% interval was 4.81 to 11.06. Both exceed the limit of three. Specifically where a fresh Astra decision added an echo beyond both its own base program and FART, the radar confirmed 7,133 of 42,807 new calls. This subset contained just 0.22% of all FART misses and had an 83.3% false share. Coincident forecasts also did not guarantee accuracy, especially at F36–60 where 477 of 5,144 overlapping calls were confirmed.

These are counts of grid cells across repeated and overlapping scenes. This is an exploratory diagnosis after opening the archive. None of the forecast engines saw another forecast, and there is no combined forecast in the viewer.

### Surface weather

[Matched station check](../../scripts/fart_astra/station_compare.py). The registered historical FART drivers went through terrain adjustment, the surface response and precipitation modules on the same 655 ASOS pixels used for the Astra forecasts. It is a reconstruction with fixed archive weights. The live site has additional analysis inputs and corrections. The clock and site order were checked against all 30 archived initial observation arrays. The gauge comparison requires at least 336 routine reports and 95% gauge completeness for the month, plus the catalog gauge flag. Missing hours invalidate an accumulation.

| Mean absolute error | Paired samples | FART reconstruction | Astra program | Astra with decisions |
|---|---:|---:|---:|---:|
| 2 m temperature, °C | 1,151,027 | 1.77 | 3.24 | 3.24 |
| 2 m dew point, °C | 1,150,669 | 1.91 | 3.31 | 3.31 |
| Wind speed, m/s | 1,140,922 | 1.36 | 2.25 | 2.25 |
| Gust or reported peak, m/s | 1,140,923 | 1.93 | 3.27 | 3.27 |
| Sea-level pressure, hPa | 1,138,608 | 2.22 | 3.93 | 3.93 |
| One-hour liquid, mm | 1,134,540 | .127 | .103 | .105 |
| Six-hour liquid, mm | 1,023,821 | .672 | .613 | .620 |
| F60 total liquid, mm | 16,878 | 4.39 | 5.52 | 5.52 |

The hourly liquid result is sensitive to the many dry hours. Astra with decisions detected 7.1% of measured wet hours at 0.01 inch. FART detected 46.9%. When a gauge actually reported that much, errors were 1.84 mm versus 1.63 mm. Mean measured F60 totals were 5.37 mm. FART forecast 4.24 mm and Astra with decisions forecast 1.32 mm. The latter's mean absolute error was 1.13 mm higher, with a paired interval of +.59 to +1.77 mm. A [separate check against volunteer rain and snowfall reports](precipitation.md) verified 24-hour amounts from 29 of the 30 launches. Reconstructed FART detected 54% of measurable Kuchera snow events compared to 7% with fresh Astra decisions. These archive scores do not establish skill at F61–84.

### Map sheets and cost

The two launch dates were selected before any scores were calculated. These are full-domain experimental forecasts from the fresh Astra decisions. Verification uses measured radar coverage.

- January 14 at 02 UTC · [F06](maps/2026011402/F06.png) · [F36](maps/2026011402/F36.png) · [F60](maps/2026011402/F60.png)
- June 24 at 06 UTC · [F06](maps/2026062406/F06.png) · [F36](maps/2026062406/F36.png) · [F60](maps/2026062406/F60.png)

On M5 the 30 launches took 112.61 s for the automatic runs and 115.35 s for the decision runs with up to four workers. Median numerical time was 6.89 and 7.10 seconds per issue. These times exclude inference, data retrieval and a full public map suite. Thirty individual medium-effort calls took a median 10.39 seconds each. CLI usage summed to 614,400 input tokens, including 12,288 cached, and 8,900 output tokens. This excludes the original coding and pilot sessions. The pre-issue archive contained 9,226 of 9,540 requested antenna-hour pairs. Every start had both satellite channels at launch. Two earlier satellite files were missing.

### Reproducible verification

[Seal](../../scripts/fart_astra/seal.py) all forecasts before invoking [radar verification](../../scripts/fart_astra/verify.py) or the station comparison. [Aggregate results](../../scripts/fart_astra/report.py) with 8,000 paired resamples by issue. Every r29a radar scene reproduced its previously filed scores exactly. [Forecast manifests](records/README.md) include the full-domain output digest for each hour. [Radar](scores/receipt.json) and [weather](station-counts.json) records identify the saved inputs and results. The Vibe workspace retains the numerical samples. The handoff includes the commands and paths.

## Fixed forecast methods

1. **FART r29a** uses the archived control. The r29a change to r29 concerned execution of the independent gust calculation. The two releases have the same echo method.
2. **Astra program** is GPT‑6.3 Astra's own [numerical forecast](engine/forecast.py), with no intervention at issue.
3. **Astra with decisions** uses the same code with a new isolated medium-effort GPT‑6.3 Astra decision at each launch. It sees its own [instructions](engine/FORECAST.md), a map and numbers drawn exclusively from issue observations, and returns zero to ten moving regions of development or suppression in a [fixed format](engine/schema.json). Physical conditions limit their effects. A [dedicated caller](../../scripts/fart_astra/operator.py) rejects tool activity. Replies are recorded once and can be reused without any further inference.

[Program checksums](engine.sha256) have SHA-256 `488a3f5c8c175061adb8cbfb989bba91cd08edb66db1512148a587910259e48d`. [Development instructions](../fart-astra-archive-instructions.md). The only issue shown during writing of that program was June 3, 2024 at 22 UTC. No scores or other forecasts were supplied. The 2026 dates were already used to evaluate earlier FART work. All of them must stay in the study. This is a diagnostic comparison.

The forecast program uses an 18 km mesh for advecting heat, moisture and upper-air properties and for initiating precipitation. The initial radar pattern is moved on the fine grid and decays within ten hours. Wind, humidity, temperature, pressure changes, cloud-top temperature, buoyancy, convergence, terrain and prior activity influence new storms. All national outputs are on a 3 km grid. Realistic placement of individual 3 km cells remains an open question. The model has limited representation of incoming weather beyond the domain. Its composite and 1 km layers are estimates from low-level radar. Hourly rain, both snow ratios and total precipitation depend on the resulting echoes.

## Inputs, computing and storage

[Pre-issue retrieval](../../scripts/fart_astra/archive.py), [partial ABI coverage](../../scripts/fart_astra/infrared.py), [packing](../../scripts/fart_astra/historical.py), [static sampling schedule](../../scripts/fart_astra/schedule.py) and [forecast runner](../../scripts/fart_astra/runner.py). All 30 launches use the archived clock, 25 hourly ASOS slots, two eligible balloon cycles, five observation times over the preceding 120 minutes for NEXRAD N0B and GOES infrared and water vapor, plus terrain and geography. No community stations or lightning in this archive. Some satellite and radar data are absent. Missing launch history remains missing. The measurements may contain later reporting revisions. This tests a different set of weather situations and sensors from the December 28 direct run.

All 85 hours from F00 through F84 are calculated on 1,867,520 active points per hour for both methods. The M5 checks 13 arrays each hour for coverage, dewpoint, gust and snow and precipitation budgets, records a digest of the complete hour and retains exact floating-point composite extracts at fixed verification windows, all fields at 655 ASOS pixels, coverage counts, and selected sheets. The schedule controls what is saved. It never enters the forecast calculation. The comparisons are made later on Vibe, away from inference.

The separate 2024 practice test of this process used two 85-hour runs on M5. The program alone took 7.75 seconds for calculation, 15.10 including full checks, saved samples and three maps. A fresh Astra decision took 10.96 seconds, with 20,724 input and 289 output tokens, followed by 7.76 seconds of calculation, 15.12 total including checks and maps. The initial 13 grids matched exactly. The F24 count at 20 dBZ went from 24,540 to 29,421. No practice outcomes were used. The autonomous M5 and Vibe practice runs differed by at most two cells in the national threshold counts at 20, 35 and 45 dBZ, so use one host for all forecast pairs.

## Verification plan

Use [all scheduled radar triples](../fart-independent-20261228/README.md) and their exact measured cells. Report F13–60, F13–35 and F36–60. The main score is 33 km neighborhood agreement at 20 dBZ. Higher is better. Use critical success, detection, false share, extra false calls per thousand radar-clear cells, 5 and 35 dBZ, coverage-matched placement, and consecutive-hour changes as checks. Retain the owner's limit of three additional false calls per thousand clear cells and no increase in the share of echoes that are false. Compare both Astra versions with the identical control, then compare the two Astra versions directly. Bootstrap whole issues together. Never count neighboring pixels as independent cases. Do not pick a subset, retune or release a winner on this sample.

Where exact station references exist, compare to matched ASOS reports. Keep station-level reconstructions distinct from final rendered maps and liquid totals. Snow consistency alone cannot validate snowfall skill. No HRRR or other model forecast enters either Astra mode, the observations or the verification targets.
