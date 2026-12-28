# Astra's independent 20Z forecast

**December 28, 2026 · Experimental · Private comparison.** The clock on each sheet is the nominal issue. All numerical output and maps were fixed by 20:39:43 UTC, 20 minutes and 17 seconds before the first valid hour. The weather site continued to use FART r29a. [Study design and scores](../fart-astra-versus-r29-20261228.md) · [Earlier 18Z replay](../fart-astra-2026122818/README.md) · [30-date archive study](../fart-astra-archive-20261228/README.md)

[1 hour](f001.png) · [3 hours](f003.png) · [6 hours](f006.png) · [12 hours](f012.png) · [24 hours](f024.png) · [36 hours](f036.png) · [48 hours](f048.png) · [60 hours](f060.png) · [84 hours](f084.png)

![Astra's experimental hour 12 showing reflectivity, accumulated liquid, temperature, dew point, wind, pressure and two snow estimates](f012.png)

## What the forecast does

GPT‑6.3 Astra at medium effort chose its own weather method for this particular afternoon and wrote the [calculation](forecast.py.txt), [map renderer](maps.py.txt) [readback checks](validate.py.txt) and [sample extractor](points.py.txt). Its prescribed paths for a coastal low, a Pacific front and a northern disturbance help determine how clouds, pressure, wind, heating, precipitation and snow evolve. Its circulation calculation runs on a 15 km mesh, with 3 km output. The corresponding spacing on a map does not establish independent 3 km weather skill. The prescribed paths depend on this particular launch. Do not use this script unchanged for another day.

Astra estimated movement from radar changes and steering winds, then reduced the influence of the observed echoes during the first 12 hours. Later echoes depend on calculated precipitation rates and simulated texture. The program uses an approximate warm-layer treatment for snow and has no closed water or energy budget. The largest western mountain snow totals are especially uncertain. Snow panels show accumulated new snow in millimeters of depth. The precipitation panel includes the liquid equivalent of frozen precipitation.

## What the forecast could see

The isolated workspace contained weather observations and geography, Python libraries and [these instructions](../fart-astra-prospective-instructions.md). It could not open the site grids or other forecast code. It had no outside weather access. The inputs included 637 ASOS temperature reports at issue, individual CWOP readings, the 00Z and 12Z balloon cycles, five snapshots of NEXRAD lowest-sweep data and GOES-19 infrared and midlevel water vapor, and three sets of 104 radar volumes. The final volume ended at 20:09:47 UTC. The raw packet also included lightning. Astra chose which observations to use.

The observation cutoff was 20:25 UTC. The complete interaction lasted 856.6 seconds. The numerical run took 188.4 seconds including file writes, 204.3 seconds through drawing and 240.2 seconds including its own readback. Those shorter timings exclude interpretation and coding. [Delivery record](manifest.json) · [File hashes](sha256.txt) · [Independent checks](sealed.json)

The run contains 85 hours with 13 fields at each of 1,867,520 active cells. The file and physical consistency checks establish that the requested arrays exist and agree internally. Only later comparisons using measured weather can establish forecast performance.
