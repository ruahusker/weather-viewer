# Astra's national forecast from 18 UTC on December 28

**Private research replay.** The dedicated GPT‑6.3 Astra run at medium effort used weather observations and geography to make this forecast. The live site continues to serve r29a. These maps illustrate the forecast. See the [comparison and limitations](../fart-astra-versus-r29-20261228.md) for performance against observations.

[1 hour](f001.png) · [3 hours](f003.png) · [6 hours](f006.png) · [12 hours](f012.png) · [24 hours](f024.png) · [36 hours](f036.png) · [48 hours](f048.png) · [60 hours](f060.png) · [84 hours](f084.png)

![Experimental 12-hour national forecast showing reflectivity, total precipitation, temperature, dew point, wind, pressure and two snow estimates](f012.png)

## How to read the maps

All accumulations start at 18 UTC on December 28. Times on the sheets are UTC. The bottom row shows accumulated new snowfall in millimeters with no settling or melting. At 10 to 1, one millimeter of liquid snow equivalent produces ten millimeters of snow. The temperature-dependent estimate uses an approximate warm-layer calculation. A narrow band with an uncertain temperature can give very different snow totals. The upper panels use mm for total liquid equivalent and dBZ for simulated composite radar. The maps extend to F84 for the experiment. Operational comparisons are limited by availability.

## What was checked

Astra produced 85 hourly files with 13 fields on 1,867,520 active 3 km cells. This took 42.75 seconds of calculation and writing, 70.35 seconds including the nine map sheets and Astra's checks. The complete interaction from launch to final report took about seven minutes and thirteen seconds. The numerical timing alone excludes interpreting the observations and writing the code. It also excludes preparing the observation packet. The issued program has case-specific features, so it cannot move to a new issue unchanged.

An [independent audit](../../scripts/fart_astra/audit.py) reopened all files, matched the delivery hashes, checked every grid value, reconciled the snow and precipitation budgets, and decoded all nine map sheets. Numerical checks do not verify the weather. [Audit receipt](sealed.json) · [File hashes](sha256.txt) · [Hourly diagnostic ranges](diagnostics.csv).

The original [calculation](forecast.py.txt), [map generator](maps.py.txt) and [checks](verify.py.txt) are preserved as plain text for review. The observation packet and numerical files stay on Vibe. The input formats and requested output are in the [run instructions](../fart-astra-run-instructions.md).
