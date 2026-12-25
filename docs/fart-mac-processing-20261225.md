# FART processing test on the Mac and Vibe

**December 25, 2026, 00Z observations.** The M1 Pro MacBook Pro has 16 GiB of unified memory. Vibe has 12 virtual CPUs and about 31 GiB of RAM. Vibe continued serving the website and issuing forecasts throughout. This was a one-worker latency test, with no change to deployment or training.

## What ran

The private replay used the r12 production functions for analysis (F00) and the first forecast hour (F01). Both machines used the same station history, balloon launches, cooperative records, earlier FART error history, two archived radar and GOES scenes, 104 raw Level II volumes and the same approved weights. An offline guard blocked data requests. The test computed station and upper-air predictions, projected atmospheric fields, predicted radar echoes, calculated diagnostic products, compressed grids and rendered 88 layers at F00 and 128 at F01 on the full 3 km domain.

The clock starts before loading the approved release and ends when both hours finish rendering. Python imports, final test comparisons and transfer of inputs between hosts are excluded. The table breaks out selected parts of the total. Other work includes projections, feature preparation, calibration and surface calculations. Values are individual timings in seconds except for the total.

| Host and device | Total | Neural calls | Radar volumes | Columns | Grid writing and maps |
|---|---:|---:|---:|---:|---:|
| Mac CPU | 5m 12s | 3.82 s | 85.0 s | 58.0 s | 58.9 s |
| Mac with GPU inference | 5m 17s | 9.47 s | 84.8 s | 57.8 s | 58.4 s |
| Vibe CPU during 00Z | 11m 09s | 7.50 s | 152.0 s | 54.0 s | 85.6 s |
| Vibe CPU between FART runs | 7m 34s | 7.32 s | 135.3 s | 51.6 s | 86.6 s |

The first Vibe test overlapped the live forecast. The test process alone had over 5 GiB swapped out at one sample. The second test used the gap between FART cycles with swap disabled for the test process, matching the production service’s swap policy. Other services were still active. The Mac CPU took 31.2% less time than Vibe in the second test.

## GPU findings

A private adapter moved the three surface networks, four air networks, two storm networks and two satellite and weather networks to PyTorch MPS. It synchronized outputs and returned them to the host for the unchanged downstream routines. CPU fallback for unsupported Metal operators was disabled. Device setup, first-use compilation and data movement count toward neural time. The full replay took 4.7 seconds longer on the GPU in this sample. That is a small difference on a five-minute run.

A short repeated test of the surface and air predictions alone covered 1,205 surface targets, 61 lead times and 18 output channels. Median time over seven calls after warmup was 0.315 s on CPU and 0.166 s on MPS. The warm GPU saved about 0.15 seconds per call. This separate measurement excludes radar inference. GPU training on the Mac remains useful because it repeats large computations many times.

## Output checks

All four runs matched input hashes, scan counts, grid shape, neural call counts and map inventory. We compared nine stored F01 fields, including temperature, dewpoint, pressure, precipitation, wind, and three reflectivity products. Missing-value locations agreed for all nine. The two Vibe runs produced byte-identical arrays in the nine-field check. Composite reflectivity differences relative to the Mac CPU are shown below. Mixed hardware and numerical libraries can change borderline values.

| Comparison | Cells crossing 20 dBZ out of 1,867,520 | Largest absolute difference |
|---|---:|---:|
| Mac GPU | 0 | 0.03 dBZ |
| Vibe, concurrent | 1 | 5.50 dBZ |
| Vibe, between runs | 1 | 5.50 dBZ |

This is a performance and numerical agreement test. Verification against later measurements is separate. The two-hour replay excludes live collection, supplementary feeds requested only on refresh, the optional full-disk scene, the F61–84 extension, streaming, public serving and overnight pruning. The normal Vibe service can overlap two render hours, three in the tail, and use three radar readers. The measurements cannot predict throughput over all 85 frames or establish which machine would finish a full forecast sooner.

## Evidence

The private benchmark under `data/performance/fart-open-radar-20261224/mac-hour/` on Vibe includes `bench.py`, `setup-env.sh`, `localonly.py`, `warm.py`, `compare-bench.py`, the inputs manifest and per-run JSON and logs. The Mac workspace was `~/plains-ai/probes/fart-hour-20261225/`. The fixture manifest SHA-256 is `e065733822b74b2f23d0904aeb94ae7b35c4a12479c4019300d2f1d65f0f0868`. The benchmark program SHA-256 is `bfaa80eb4555d95e127635c36db1e32b82b4b7475fd6c691c792b358e24a0b87`. The comparison has no role in learning or forecast selection.

The full fixture remains on Vibe. We removed the 712 MiB duplicate input directory on the Mac after verifying both copies. To repeat the test, copy the isolated fixture from Vibe, including the two empty radar site directories and relative `active` link, check `fixture.sha256` and use fresh output names. No service configuration was changed.
