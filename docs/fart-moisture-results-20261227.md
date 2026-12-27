# Late reflectivity experiments · 27 December 2026

## What the first tests show

The largest improvement comes from **how FART uses its existing forecasts**. A small calibration using the forecast vertical profile and recent changes produced better coverage of organized precipitation than r27e. The comparison does not support putting the extra water and heat calculation into production. Clear downsides remain for small echoes and false alarms. Continue the national trial of the profile calibration, including live radar and rain gauge checks, before changing a public forecast.

[Study plan](fart-moisture-test-plan-20261227.md) · [Selection and hashes](fart-moisture-lock-20261227.json) · [National study plan](fart-plan-20261227.md)

The M1 Pro replayed 14,080 site and lead pairs from 106 radar sites. The primary set has 2,312 radar volumes at 343 valid hours, each compared with five leads. The replication set has 2,520 volumes at 653 other valid hours, each paired with a single intermediate lead. The hours are disjoint, though storms can span both sets. Some of these archived data have been used to evaluate earlier FART releases. The new study selected methods on 2025 before scoring either 2026 set. No other forecast model was involved. The reference is a reconstruction of r27e on identical historical tiles. Local random fields, archival reporting and omitted transient corrections differ from the original live forecasts.

## 36–60 hours, 20 dBZ

The main score (FSS) compares the fraction of each 33 km neighborhood with at least 20 dBZ. Higher is better, with 1 a perfect match. CSI uses pixel hits divided by hits, misses and false alarms. Detection is the fraction of observed echo cells hit. False alarm ratio is the share of predicted echo cells that missed. Area ratio compares the total number predicted with the number observed. None is a general percentage accuracy for the model.

| Sample and method | FSS 33 km | FSS 99 km | CSI | Detection | False alarm ratio | Area ratio | FSS 33 km, 35 dBZ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main · r27e | .1215 | .1665 | .0376 | .0452 | .8170 | .2468 | .0159 |
| Main · profile calibration | .1716 | .2302 | .0562 | .0737 | .8087 | .3855 | .0480 |
| Main · water and heat | .1687 | .2264 | .0550 | .0719 | .8100 | .3782 | .0438 |
| Main · matched environment | .1667 | .2235 | .0546 | .0710 | .8092 | .3720 | .0456 |
| Main · stationary column | .1682 | .2258 | .0550 | .0722 | .8129 | .3859 | .0463 |
| Replication · r27e | .1202 | .1558 | .0374 | .0445 | .8100 | .2341 | .0121 |
| Replication · profile calibration | .1889 | .2571 | .0632 | .0857 | .8062 | .4423 | .0581 |
| Replication · water and heat | .1836 | .2494 | .0616 | .0841 | .8127 | .4489 | .0726 |
| Replication · matched environment | .1940 | .2670 | .0646 | .0876 | .8020 | .4423 | .0747 |
| Replication · stationary column | .1996 | .2712 | .0669 | .0911 | .7995 | .4545 | .0783 |

These late groups have 6,936 and 1,172 site/lead cases. The primary FSS gains over r27e were as follows. Paired bootstrap intervals resample whole 7-day blocks with all included locations and leads. The stricter intervals allow for the two prespecified comparisons.

| Method | Main gain | Main 95% | Main 97.5% | Replication gain | Replication 95% | Replication 97.5% |
| --- | ---: | --- | --- | ---: | --- | --- |
| Profile calibration | +.0501 | [.0348, .0660] | [.0334, .0688] | +.0688 | [.0376, .1008] | [.0320, .1054] |
| Water and heat | +.0472 | [.0318, .0640] | [.0304, .0670] | +.0635 | [.0322, .0978] | [.0283, .1018] |

The incremental physics gain over profile calibration was −.0029 [−.0109, .0059] and −.0053 [−.0232, .0138] at 97.5%. Against the matching environment without evolving heat or water the differences were +.0020 and −.0103. The stationary column beat the transported candidate in replication by .0159. Do not select it after seeing those scores. The maximum absolute budget residual was below 2.4 × 10⁻⁷ in the recorded diagnostics, the largest Courant number was below 0.75, and water never went negative. Numerical stability alone cannot establish predictive value.

## Where the gains come from

* **Organized echoes.** When the observed radar footprint had a connected 20 dBZ feature covering at least 112 cells, the profile method improved 33 km FSS from .131 to .193 in the main test and .127 to .211 in replication. Across the two samples, FSS improved at each tested lead. The main F13–24 pooled score rose from .266 to .297. At F60, the score was still only .100.
* **Smaller echoes.** With some 20 dBZ echo present but no feature that large, FSS fell from .034 to .029 and .057 to .052. The predicted/observed area ratio in those cases rose from .88 to 1.36 and 1.00 to 1.66. Inspect these failures before a release. This grouping is based on the future observation and cannot directly control a forecast.
* **False alarms.** In the late main set, the calibrated map increased hits from 106,449 to 173,796 and false cells from 475,197 to 734,766. At 20 dBZ the fraction of observed dry cells receiving a false echo rose from 1.01% to 1.55%. Of the cells receiving echoes that r27e did not predict, 72,755 were hits and 308,845 were false alarms. That is about 4.2 false alarms per hit in that subset. The *ratio* of false alarms fell slightly because the total forecast area grew. Both methods missed most observed cells, especially at 35 dBZ.
* **Placement.** On the 666 main late pairs where both forecasts had 20 dBZ echoes, retaining the same number of highest-intensity forecast cells per footprint gave .2633 vs .2645. The gain's 95% interval was [−.0017, .0042]. Replication on 123 such pairs gave .2248 vs .2251 [−.0089, .0073 for the difference]. There is no clear evidence of more precise placement of the areas already forecast. Coverage, intensity and detection account for much of the operational-threshold change.

![Current FART and both experiments against independent radar in three percentile cases](fart-moisture-replay-20261227.png)

The rows were chosen by a fixed rule among 266 late main cases with an organized observed feature and at least 100 cells at 20 dBZ in each of r27e and the profile prediction. They show a loss, a near tie with large location errors, and a coverage improvement. The circular cutout restricts all four images to the observed radar footprint for verification. It is absent from the public forecast maps.

## Reproduction

On Vibe, use `D=data/performance/fart-moisture-20261227` and `P=data/plains/env/bin/python` from the project root. Set `WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1` and keep scientific library thread counts at one. The M1 Pro research directory contains the original rosters, inputs and forecasts. The report checks the original selection digest, coefficient hashes, mode list, seed, case counts and disjoint hours.

```sh
"$P" -m scripts.fart_moisture.adjudicate "$D/replay" docs/fart-moisture-lock-20261227.json
"$P" -m scripts.fart_moisture.gallery "$D" "$D/replay/gallery.png"
```

The frozen comparison is in `replay/main.npz` and `replay/repeat.npz`. Beside them are the overall, stratified, equal-area and audit JSON files. Site tiles are under `tiles/main` and `tiles/repeat`. Weather and observations for the real-time check are separate.
