# Continental FART reflectivity handoff

Follow [FART-HANDOFF.md](FART-HANDOFF.md) for operations and retention. This file covers the continental echo release. Times are UTC. Always inspect the installed service before making any changes. The live weather process uses a versioned snapshot and ignores subsequent edits in the working tree.

## Current status, 25 December 2026

**The one-time batch finished.** The expanded pair was approved, checked independently on both machines and deployed from snapshot `r12` with `fart-echo-domain-v1`. Use [the production handoff](FART-HANDOFF.md) to check current health and [the release report](fart-continental-reflectivity.md) to evaluate it. The owner requested that the Mac retain its enabled sleep override. Daily learning runs separately.

The rest of this file records the earlier review and recovery procedure. Those scripts have already run. Do not rerun acquisition, selection, packaging or activation for this release. Preserve originals, receipts and previous versions.

## Progress at 20:14 on 24 December 2026

* The public service is using r11d. Its F00 radar is measured and its F01–12 surface has a display treatment for incomplete radar histories. Forecasts beyond the radar footprints require the new version.
* The Mac is running a finite training and evaluation batch. It continues on its own while the laptop is awake and connected. It cannot publish a release. The website and the hourly weather process can continue independently of training. Regular daily learning is a separate process.
* FART uses observations, static geography, clock features and its own weather estimates. Never load HRRR, other operational models, model analyses, forecast-derived guidance or model-derived quality flags into any FART training or forecast code. The isolated comparison at the end of this note is permitted for scoring only.
* The aim is to remove visible circles at the edge of each contributing site and preserve separate echoes. On the new path, F00 remains measured. At each of F01–12 the cloud and weather networks simulate all 1,867,520 active cells at 3 km, including clear cells. Tracked radar adjusts these estimates wherever it has support. Cloud motion, contrast and cooling and a lead-specific core retention rule help preserve separate storms without holding the initial image fixed. The simulations can initiate, strengthen and decay. Beyond radar range there is much less verification. The general forecast ends at F84.
* Keep existing user changes intact. Much of the checkout is untracked or previously changed. Do not reset it. Preserve two downloaded and six rendered runs. Preserve the other project holds.

## Mac job

On the Mac change to `/Users/steve/plains-ai`. Vibe's current SSH target is the existing WX_PLAINS_DAILY_HOST in the service drop-in. No credentials belong in documentation. The working job, logs and run lock are under `probes/open-radar-20261224`. The immutable selection goes into `data/plains/conus/training/echo_continental_v3`. The similarly named older directory `echo_expanded` belongs to a different experiment.

```bash
cd /Users/steve/plains-ai
p=probes/open-radar-20261224
ps -p "$(cat "$p/batch-v3-final.pid")" -o pid=,etime=,command=
tail -12 "$p/batch-v3-final.log"
ls -lt "$p"/*.log | head
```

The single batch runner is `batch_v3.py`. It checks the source receipt, joins existing retrievals and uses up to eight independent archive readers. It builds features, fits two 10,800-step networks on Metal, calibrates on 2025, locks the selection, then scores the two predeclared 2026 samples together. It writes separate logs per stage. A stopped process can be resumed from the same directory with the same inputs after investigating any exception. Successful stages have .ok records. Archive retrieval can resume on the same roster. The runner has an exclusive lock. Never start a second collector for a slot that's still active.

```bash
export PYTHONPATH=. WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
nohup /usr/bin/caffeinate -i nice -n 9 .venv/bin/python -Bu "$p/batch_v3.py" >> "$p/batch-v3-final.log" 2>&1 </dev/null &
echo $! > "$p/batch-v3-final.pid"
```

The first two experiments were withheld. The first, in Vibe's revised folder, lost too much base-reflectivity skill. The second, in anchored, improved the radar blend but lost a small amount of station-only probability skill on two products when all radar was withheld. Keep all those receipts. The third adds up to 5,190 training tiles in 2020–24, a directly supervised station-only fallback, and a lead response estimated by resampling entire development weeks. The 14 coastal locations stay out of network fitting and calibration. The two new 2026 rosters v2a and v2b have distinct issue times and spatially separated targets. Count the launches separately from the calendar days. The 2026 tests share one weather year.

## Vibe review and manual deployment

From `/home/main/weather-viewer` set the paths below. Use the manual scripts separately, checking each result. They do not run on a schedule.

```bash
O=data/performance/fart-open-radar-20261224
M=$O/manual
tail -1 "$O/monitor.log"
sha256sum -c --quiet "$O/expanded/recipe.sha256"
systemctl is-active weather-plains
grep -o 'promotion/r[0-9a-z]*' /etc/systemd/system/weather-plains.service.d/preview.conf | sort -u
```

The finite progress reader `bash "$M/monitor.sh"` mirrors counts to the Monitor while this specific batch runs. Check whether it is already connected before starting another. It reads logs only. A stale dashboard can indicate an interrupted SSH stream. Check the Mac directly before interpreting stale counts as a stopped job.

1. After both challenge scores exist, use `bash "$M/mirror.sh"` to retrieve the four payload files, development scores, selection receipt and challenge reports. The mirror verifies the Mac digests. Run `bash "$M/audit.sh"` to recompute approval on Vibe. An unsuccessful audit leaves the current site running. Keep failed results. Never weaken the gate or choose a checkpoint or intensity threshold with the held-out scores.
2. Review the approval and score reports, including 20 and 35 dBZ outcomes by lead. For a passing candidate run `bash "$M/package.sh"` once to create the unused release fart-echo-domain-v1. Run `bash "$M/stage.sh"` once. It creates r12 from the verified r11d, pins the new release and checks the snapshot against the checkout. Existing release and snapshot names must never be overwritten. Run `bash "$M/preflight.sh"`.
3. During idle time use `bash "$M/rehearse.sh" YYYYMMDDHH` with a recent complete run. Inspect the log and check memory before activation. Run the regression commands in the main guide. Use `WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1 data/plains/env/bin/python -B -m unittest tests.test_plains_echo_domain -q` for the two national calendar tests.
4. Use `bash "$M/activate.sh"` during a verified idle window at minute 52–59 or 00–14. It checks the installed configuration, hashes, process state, heartbeat and publisher lock and restarts only weather-plains. The reverse script is `bash "$M/rollback.sh"` if the new version must be withdrawn. Check the service and logs after either operation. Stay on the current release if a prerequisite fails.
5. Watch the first updating issue through F84. After F12 run `bash "$M/check-live.sh" YYYYMMDDHH` to compare the numerical fields, all 39 web maps and browser behavior. Use `RUN=YYYYMMDDHH node "$O/guide.cjs"` for the model guide. The final numerical audit is `WX_PLAINS_DOMAIN=conus WX_PLAINS_EXTENDED=1 data/plains/env/bin/python -B -m pipeline.plains.audit YYYYMMDDHH --full`. Check the guide, viewer, Monitor, retention and the next issue. Mirror the handoff to the Mac.

## Independent checks

On Vibe under `data/performance/fart-hrrr-verification-20261223/continental`, read design.md and followup.md. The untouched 17 UTC private diagnostic uses the second candidate. The first public issue is separate. Use retain_approved.py with that issue after F12 is published and before its first valid hour. The original public fields and receipt must be preserved before scoring. Each later valid time needs its own raw volume capture before local cache expiry. Keep all HRRR comparison files in this isolated area. If a capture is missed, report the gap. The private comparison page draft and early trial charts are not final forecasts. Only publish evidence rendered from approved weights.
