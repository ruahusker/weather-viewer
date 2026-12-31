#!/usr/bin/env python3
"""Build compact 100% observation-only NOAA-20/21 ATMS Ch 1,2,6-10 archive on 21 km grid.

Saves yearly compressed archives `data/plains/conus/atms_temp_v1/atms_temp_v1_{year}_{stride_h}h.npz`
with:
  - `hours`:     int64 UTC epoch hours
  - `bands`:     (1, 2, 6, 7, 8, 9, 10)
  - `bt_min`:    float32 (140.0)
  - `bt_max`:    float32 (310.0)
  - `age_max_h`: float32 (8.0)
  - `data`:      uint8 (N, 8, 240, 384) -> 7 BT channels + pass age

Absolute boundary: ONLY raw NOAA-20/21 `ATMS-SDR` + `ATMS-SDR-GEO` brightness temperatures.
Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or satellite retrievals.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline.atms import MONIKER
from pipeline.plains.atms_temp_v1 import (
    AGE_MAX_H,
    ATMS_TEMP_CHANNELS,
    BT_MAX,
    BT_MIN,
    TEMP_BANDS,
    decode_bt_u8,
    fetch_day_temp_points,
    rasterize_cycle_points,
)
from pipeline.plains.neural_atmos_v2 import NX_V2, NY_V2

LOG = logging.getLogger("build_atms_temp_v1_archive")


def _free_gib(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024.0 ** 3)


def build_year(
    year: int,
    out_dir: Path,
    stride_h: int,
    workers: int,
    work_dir: Path,
    min_free_gib: float,
    day_workers: int = 1,
) -> Path:
    out_path = out_dir / f"atms_temp_v1_{year}_{stride_h}h.npz"
    if out_path.is_file():
        LOG.info("Skipping existing %s (%.1f MB)", out_path.name, out_path.stat().st_size / 1e6)
        return out_path
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    start = datetime(year, 1, 1, 0, tzinfo=UTC)
    end = datetime(year + 1, 1, 1, 0, tzinfo=UTC)
    now_cap = datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - timedelta(hours=1)
    if end > now_cap:
        end = now_cap

    cycles: list[datetime] = []
    cur = start
    while cur < end:
        cycles.append(cur)
        cur += timedelta(hours=stride_h)

    n = len(cycles)
    data = np.zeros((n, ATMS_TEMP_CHANNELS, NY_V2, NX_V2), dtype=np.uint8)
    hours = np.array([int(c.timestamp() // 3600) for c in cycles], dtype=np.int64)
    ok_cycles = 0
    t0 = time.monotonic()
    chunk_sz = max(1, int(day_workers))
    LOG.info("Building %s: %d cycles (stride=%dh, day_workers=%d, workers=%d)", out_path.name, n, stride_h, chunk_sz, workers)

    last_day = (end - timedelta(seconds=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    all_days: list[datetime] = []
    d_tmp = start - timedelta(days=1)
    while d_tmp <= last_day:
        all_days.append(d_tmp)
        d_tmp += timedelta(days=1)

    buf: list[tuple[datetime, datetime, np.ndarray]] = []
    ci = 0
    day_count = 0

    for offset in range(0, len(all_days), chunk_sz):
        free = _free_gib(work_dir)
        if free < min_free_gib:
            LOG.error("Aborting ATMS-temp %d: free disk %.2f GiB < %.2f GiB floor", year, free, min_free_gib)
            raise SystemExit(2)

        chunk = all_days[offset : offset + chunk_sz]
        tasks = [(d, sat) for d in chunk for sat in MONIKER]
        fetched: dict[datetime, list[tuple[datetime, datetime, np.ndarray]]] = {d: [] for d in chunk}
        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=len(tasks)) as day_pool:
                futs = {day_pool.submit(fetch_day_temp_points, work_dir, sat, d, workers): d for d, sat in tasks}
                for fut, d in futs.items():
                    fetched[d].extend(fut.result())
        else:
            d, sat = tasks[0]
            fetched[d].extend(fetch_day_temp_points(work_dir, sat, d, workers))

        for day_cur in chunk:
            buf.extend(fetched.pop(day_cur))
            next_day = day_cur + timedelta(days=1)
            while ci < n and cycles[ci] < next_day:
                arr = rasterize_cycle_points(buf, cycles[ci], lookback_h=AGE_MAX_H)
                data[ci] = arr
                if (arr[7] != 0).any():
                    ok_cycles += 1
                ci += 1

            cutoff = next_day - timedelta(hours=12)
            buf = [g for g in buf if g[0] >= cutoff]
            day_count += 1
            if day_count in (2, 10) or day_count % 30 == 0 or day_cur == last_day:
                el = time.monotonic() - t0
                cov = float((data[max(0, ci - 1), 7] != 0).mean() * 100.0) if ci > 0 else 0.0
                rate_s = el / max(1, ci)
                eta_min = rate_s * max(0, n - ci) / 60.0 if ci > 0 else 0.0
                LOG.info(
                    "  %d day=%s cyc=%d/%d (ok=%d, last cov=%.1f%%, free=%.1fGiB, %.2fs/cyc, elapsed=%.0fs, eta=%.0fm)",
                    year, day_cur.strftime("%Y-%m-%d"), ci, n, ok_cycles, cov, _free_gib(work_dir), rate_s, el, eta_min,
                )

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        hours=hours,
        bands=np.array(TEMP_BANDS, dtype=np.int16),
        bt_min=np.float32(BT_MIN),
        bt_max=np.float32(BT_MAX),
        age_max_h=np.float32(AGE_MAX_H),
        data=data,
    )
    tmp.replace(out_path)
    LOG.info(
        "Saved %s: %.1f MB (%d/%d valid cycles) in %.0fs",
        out_path.name, out_path.stat().st_size / 1e6, ok_cycles, n, time.monotonic() - t0,
    )
    return out_path


def run_test_one(workers: int) -> None:
    cycle_dt = datetime(2026, 4, 10, 0, tzinfo=UTC)
    w_start = cycle_dt - timedelta(hours=AGE_MAX_H)
    days = sorted({w_start.replace(hour=0, minute=0, second=0, microsecond=0), cycle_dt.replace(hour=0, minute=0, second=0, microsecond=0)})
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="atms_temp_test_") as td:
        work = Path(td)
        buf: list[tuple[datetime, datetime, np.ndarray]] = []
        for d in days:
            for sat in MONIKER:
                buf.extend(fetch_day_temp_points(work, sat, d, workers, window_start=w_start, window_end=cycle_dt))
    arr = rasterize_cycle_points(buf, cycle_dt, lookback_h=AGE_MAX_H)
    cov = float((arr[7] != 0).mean() * 100.0)
    el = time.monotonic() - t0
    with tempfile.NamedTemporaryFile(suffix=".npz") as tf:
        np.savez_compressed(tf.name, data=arr[None])
        sz_kb = os.path.getsize(tf.name) / 1024.0
    LOG.info(
        "TEST-ONE OK: %s in %.2fs | granules=%d | cov=%.1f%% | %.1f KB/cycle (4yr 6h est=%.1f MB)",
        cycle_dt.isoformat(), el, len(buf), cov, sz_kb, sz_kb * 5840 / 1024.0,
    )
    for bi, band in enumerate(TEMP_BANDS):
        ok = arr[bi] != 0
        if ok.any():
            bt = decode_bt_u8(arr[bi][ok])
            LOG.info("  Ch %2d: min=%.1fK mean=%.1fK max=%.1fK", band, bt.min(), bt.mean(), bt.max())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/plains/conus/atms_temp_v1"))
    ap.add_argument("--years", type=int, nargs="+", default=[2025, 2026, 2024, 2023])
    ap.add_argument("--stride-h", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--day-workers", type=int, default=1)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/atms_temp_v1_work"))
    ap.add_argument("--min-free-gib", type=float, default=25.0)
    ap.add_argument("--test-one", action="store_true")
    args = ap.parse_args()

    if args.test_one:
        run_test_one(args.workers)
        return
    for y in args.years:
        build_year(y, args.out, args.stride_h, args.workers, args.work_dir, args.min_free_gib, day_workers=args.day_workers)


if __name__ == "__main__":
    main()
