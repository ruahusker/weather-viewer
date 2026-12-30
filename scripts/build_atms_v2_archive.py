#!/usr/bin/env python3
"""Build compact 100% observation-only NOAA-20/21 ATMS 183 GHz archive on 21 km (384x240) grid.

Reuses `pipeline.atms` (`ATMS-SDR` + `ATMS-SDR-GEO`, channels 18-22 only, strict
quality flags, strictly causal `available <= cycle_dt` and `0 < age_h <= 8.0`).
Processes one day at a time into a temporary directory and deletes raw `.h5`
granules after each day so disk usage stays tiny.

Stores compressed yearly `.npz` files with `uint8` shape `(N, 6, 240, 384)`:
  - ch 0..4: bt18..bt22 quantized (`0` = missing, `1..255` => `150.0..310.0 K`)
  - ch 5:    pass age (`0` = missing, `1..255` => `0.0..8.0 h`)

Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or satellite retrievals.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

# Ensure repo root is importable when executed directly as scripts/build_atms_v2_archive.py
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pipeline.atms import BANDS, FOLDER, MONIKER, Source, decode, download, file_string, in_region, inventory

LOG = logging.getLogger("build_atms_v2_archive")
_H5_LOCK = threading.Lock()

NX_V2 = 384
NY_V2 = 240
DX_KM_V2 = 21.0
DY_KM_V2 = 21.0
LON0_V2 = -110.0
LAT0_V2 = 44.0

BT_MIN = 150.0
BT_MAX = 310.0
BT_STEP = (BT_MAX - BT_MIN) / 254.0
AGE_MAX_H = 8.0
AGE_STEP = AGE_MAX_H / 254.0


def project_v2(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat_c = np.clip(np.asarray(lat, dtype=np.float64), 12.0, 76.0)
    lon_a = np.asarray(lon, dtype=np.float64)
    y_km = (lat_c - LAT0_V2) * 111.2
    x_km = (lon_a - LON0_V2) * (111.2 * np.maximum(np.cos(np.radians(lat_c)), 0.22))
    col = np.rint(x_km / DX_KM_V2 + 0.5 * (NX_V2 - 1)).astype(np.int64)
    row = np.rint(y_km / DY_KM_V2 + 0.5 * (NY_V2 - 1)).astype(np.int64)
    return col, row


def encode_bt_u8(kelvin: np.ndarray) -> np.ndarray:
    out = np.zeros(kelvin.shape, dtype=np.uint8)
    ok = np.isfinite(kelvin)
    if ok.any():
        q = np.rint((kelvin[ok] - BT_MIN) / BT_STEP) + 1.0
        out[ok] = np.clip(q, 1.0, 255.0).astype(np.uint8)
    return out


def encode_age_u8(age_h: np.ndarray) -> np.ndarray:
    out = np.zeros(age_h.shape, dtype=np.uint8)
    ok = np.isfinite(age_h) & (age_h > 0.0) & (age_h <= AGE_MAX_H)
    if ok.any():
        q = np.rint(age_h[ok] / AGE_STEP)
        out[ok] = np.clip(q, 1.0, 255.0).astype(np.uint8)
    return out


def decode_bt_u8(code: np.ndarray) -> np.ndarray:
    out = np.full(code.shape, np.nan, dtype=np.float32)
    ok = code != 0
    if ok.any():
        out[ok] = BT_MIN + (code[ok].astype(np.float32) - 1.0) * BT_STEP
    return out


def _free_gib(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024.0 ** 3)


def _fetch_safe(root: Path, item: Source) -> Path:
    """Download ATMS granule outside HDF5 lock; serialize h5py.is_hdf5 checks."""
    import h5py

    dst = root / Path(item.path).name
    if dst.is_file():
        if dst.stat().st_size != item.size:
            dst.unlink(missing_ok=True)
        else:
            with _H5_LOCK:
                ok = h5py.is_hdf5(dst)
            if not ok:
                dst.unlink(missing_ok=True)
    if not dst.exists():
        blob = download(item.satellite, item.path)
        if len(blob) != item.size:
            raise ValueError("Incomplete ATMS granule")
        tmp = dst.with_suffix(".partial")
        tmp.write_bytes(blob)
        with _H5_LOCK:
            ok = h5py.is_hdf5(tmp)
        if not ok:
            tmp.unlink(missing_ok=True)
            raise ValueError("Invalid ATMS container")
        tmp.replace(dst)
    if dst.stat().st_size != item.size:
        raise ValueError("Truncated granule")
    return dst


def _fetch_day_points(
    work_dir: Path,
    sat: str,
    day_dt: datetime,
    workers: int,
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> list[tuple[datetime, datetime, np.ndarray]]:
    """Download, filter, decode one UTC day for `sat`; return [(start, available, pts)] then delete raw h5."""
    import h5py

    day_dir = work_dir / f"{sat}_{day_dt.strftime('%Y%m%d')}"
    day_dir.mkdir(parents=True, exist_ok=True)
    results: list[tuple[datetime, datetime, np.ndarray]] = []
    try:
        records: list[Source] = []
        for group in FOLDER.values():
            try:
                records.extend(inventory(day_dir, sat, day_dt, group))
            except Exception as exc:
                LOG.warning("ATMS inventory skipped %s %s %s: %s", sat, day_dt.strftime("%Y%m%d"), group, exc)
                return []

        readings: dict[str, Source] = {}
        geos: dict[str, Source] = {}
        for item in sorted(records, key=lambda r: r.available, reverse=True):
            if window_start is not None and item.start < window_start:
                continue
            if window_end is not None and item.start >= window_end:
                continue
            if item.path.startswith("ATMS-SDR-GEO/"):
                geos[Path(item.path).name] = item
            else:
                readings[item.identity] = item

        candidates = sorted(
            {g.identity: g for g in geos.values() if g.identity in readings}.values(),
            key=lambda v: v.start,
        )
        if not candidates:
            return []

        def nearby(pair: tuple[int, float]) -> tuple[int, bool]:
            i, margin = pair
            try:
                p = _fetch_safe(day_dir, candidates[i])
                with _H5_LOCK:
                    with h5py.File(p, "r") as f:
                        g = f["All_Data/ATMS-SDR-GEO_All"]
                        return i, bool(in_region(g["Latitude"][...], g["Longitude"][...], margin).any())
            except Exception:
                return i, False

        def extract(i: int) -> tuple[datetime, datetime, np.ndarray] | None:
            try:
                sensor = readings[candidates[i].identity]
                p = _fetch_safe(day_dir, sensor)
                with _H5_LOCK:
                    with h5py.File(p, "r") as f:
                        ref = geos.get(file_string(f, "N_GEO_Ref"))
                if ref is None or ref.identity != sensor.identity:
                    return None
                q = _fetch_safe(day_dir, ref)
                with _H5_LOCK:
                    pts = decode(p, q, sensor)
                if len(pts) == 0:
                    return None
                # Use exact S3 arrival when live-streamed; on historical S3 backfills (e.g. early 2023
                # uploaded May 2023), use strictly causal operational creation time + 10 min latency.
                def _causal_avail(src: Source) -> datetime:
                    if (src.modified - src.created) <= timedelta(hours=6):
                        return src.available
                    return max(src.end, src.created) + timedelta(minutes=10)
                return sensor.start, max(_causal_avail(sensor), _causal_avail(ref)), pts
            except Exception as exc:
                LOG.debug("ATMS extract skip %s: %s", candidates[i].identity, exc)
                return None

        with ThreadPoolExecutor(max_workers=workers) as pool:
            n = len(candidates)
            probes = set(range(0, n, 8)) | {n - 1}
            for j in range(1, n):
                if (candidates[j].start - candidates[j - 1].end).total_seconds() > 10:
                    probes.update((j - 1, j))
            region: set[int] = set()
            for j, keep in pool.map(nearby, [(j, 11.0) for j in sorted(probes)]):
                if keep:
                    region.update(range(max(j - 7, 0), min(j + 8, n)))
            selected = [j for j, keep in pool.map(nearby, [(j, 0.0) for j in sorted(region)]) if keep]
            for item in pool.map(extract, selected):
                if item is not None:
                    results.append(item)
    finally:
        shutil.rmtree(day_dir, ignore_errors=True)
    return results


def _grid_cycle(
    cycle_dt: datetime,
    granules: list[tuple[datetime, datetime, np.ndarray]],
) -> np.ndarray:
    """Grid strictly causal ATMS beams (available <= cycle_dt, 0 < age <= 8h) onto (6, 240, 384) uint8."""
    best_age = np.full((NY_V2, NX_V2), np.inf, dtype=np.float32)
    bt_sum = np.zeros((len(BANDS), NY_V2, NX_V2), dtype=np.float64)
    age_sum = np.zeros((NY_V2, NX_V2), dtype=np.float64)
    cnt = np.zeros((NY_V2, NX_V2), dtype=np.int32)

    # First pass: find freshest available pass age per cell
    eligible: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    for start_dt, avail_dt, pts in granules:
        if avail_dt > cycle_dt:
            continue
        age_h = (cycle_dt - start_dt).total_seconds() / 3600.0
        if not (0.0 < age_h <= AGE_MAX_H):
            continue
        col, row = project_v2(pts[:, 3], pts[:, 2])
        ok = (col >= 0) & (col < NX_V2) & (row >= 0) & (row < NY_V2)
        if not ok.any():
            continue
        cc, rr, bt = col[ok], row[ok], pts[ok, 5:10]
        np.minimum.at(best_age, (rr, cc), np.float32(age_h))
        eligible.append((age_h, rr, cc, bt))

    # Second pass: average all beams within 0.5h of the freshest overpass at each cell
    for age_h, rr, cc, bt in eligible:
        keep = age_h <= (best_age[rr, cc] + 0.5)
        if not keep.any():
            continue
        rr_k, cc_k, bt_k = rr[keep], cc[keep], bt[keep]
        for bi in range(len(BANDS)):
            np.add.at(bt_sum[bi], (rr_k, cc_k), bt_k[:, bi])
        np.add.at(age_sum, (rr_k, cc_k), age_h)
        np.add.at(cnt, (rr_k, cc_k), 1)

    out = np.zeros((6, NY_V2, NX_V2), dtype=np.uint8)
    hit = cnt > 0
    if hit.any():
        for bi in range(len(BANDS)):
            mean_bt = np.full((NY_V2, NX_V2), np.nan, dtype=np.float32)
            mean_bt[hit] = (bt_sum[bi, hit] / cnt[hit]).astype(np.float32)
            out[bi] = encode_bt_u8(mean_bt)
        mean_age = np.full((NY_V2, NX_V2), np.nan, dtype=np.float32)
        mean_age[hit] = (age_sum[hit] / cnt[hit]).astype(np.float32)
        out[5] = encode_age_u8(mean_age)
    return out


def build_year(
    year: int,
    out_dir: Path,
    stride_h: int,
    workers: int,
    work_dir: Path,
    min_free_gib: float,
    day_workers: int = 1,
) -> None:
    out_path = out_dir / f"atms_v2_{year}_{stride_h}h.npz"
    if out_path.is_file():
        LOG.info("Skipping existing %s (%.1f MB)", out_path.name, out_path.stat().st_size / 1e6)
        return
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
    data = np.zeros((n, 6, NY_V2, NX_V2), dtype=np.uint8)
    hours = np.array([int(c.timestamp() // 3600) for c in cycles], dtype=np.int64)
    ok_cycles = 0
    t0 = time.monotonic()
    chunk_sz = max(1, int(day_workers))
    LOG.info("Building %s: %d cycles (stride=%dh, day_workers=%d, workers=%d)", out_path.name, n, stride_h, chunk_sz, workers)

    # Walk ordered day chunks, fetching (day, sat) concurrently and gridding chronologically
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
            LOG.error("Aborting ATMS %d: free disk %.2f GiB < %.2f GiB floor", year, free, min_free_gib)
            raise SystemExit(2)

        chunk = all_days[offset : offset + chunk_sz]
        tasks = [(d, sat) for d in chunk for sat in MONIKER]
        fetched: dict[datetime, list[tuple[datetime, datetime, np.ndarray]]] = {d: [] for d in chunk}
        if len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=len(tasks)) as day_pool:
                futs = {day_pool.submit(_fetch_day_points, work_dir, sat, d, workers): d for d, sat in tasks}
                for fut, d in futs.items():
                    fetched[d].extend(fut.result())
        else:
            d, sat = tasks[0]
            fetched[d].extend(_fetch_day_points(work_dir, sat, d, workers))

        for day_cur in chunk:
            buf.extend(fetched.pop(day_cur))
            # Grid all cycles falling on this UTC day (skip day_cur == start - 1 day, which only seeds lookback)
            next_day = day_cur + timedelta(days=1)
            while ci < n and cycles[ci] < next_day:
                c_dt = cycles[ci]
                arr = _grid_cycle(c_dt, buf)
                data[ci] = arr
                if (arr[5] != 0).any():
                    ok_cycles += 1
                ci += 1

            # Trim decoded granules older than 12h before next day's start
            cutoff = next_day - timedelta(hours=12)
            buf = [g for g in buf if g[0] >= cutoff]
            day_count += 1
            if day_count in (2, 10) or day_count % 30 == 0 or day_cur == last_day:
                el = time.monotonic() - t0
                cov = float((data[max(0, ci - 1), 5] != 0).mean() * 100.0) if ci > 0 else 0.0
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
        bands=np.array(BANDS, dtype=np.int16),
        bt_min=np.float32(BT_MIN),
        bt_max=np.float32(BT_MAX),
        bt_step=np.float32(BT_STEP),
        age_max_h=np.float32(AGE_MAX_H),
        age_step=np.float32(AGE_STEP),
        data=data,
    )
    tmp.replace(out_path)
    LOG.info(
        "Saved %s: %.1f MB (%d/%d valid cycles) in %.0fs",
        out_path.name, out_path.stat().st_size / 1e6, ok_cycles, n, time.monotonic() - t0,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/plains/conus/atms_v2"))
    ap.add_argument("--years", type=int, nargs="+", default=[2025, 2026, 2024, 2023])
    ap.add_argument("--stride-h", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--day-workers", type=int, default=1)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/atms_v2_work"))
    ap.add_argument("--min-free-gib", type=float, default=15.5)
    ap.add_argument("--test-one", action="store_true")
    args = ap.parse_args()

    if args.test_one:
        cycle_dt = datetime(2025, 6, 1, 12, tzinfo=UTC)
        w_start = cycle_dt - timedelta(hours=8)
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="atms_v2_test_") as td:
            work = Path(td)
            buf: list[tuple[datetime, datetime, np.ndarray]] = []
            for sat in MONIKER:
                buf.extend(_fetch_day_points(work, sat, cycle_dt.replace(hour=0), args.workers, window_start=w_start, window_end=cycle_dt))
        arr = _grid_cycle(cycle_dt, buf)
        cov = float((arr[5] != 0).mean() * 100.0)
        el = time.monotonic() - t0
        with tempfile.NamedTemporaryFile(suffix=".npz") as tf:
            np.savez_compressed(tf.name, data=arr[None])
            sz_kb = os.path.getsize(tf.name) / 1024.0
        LOG.info(
            "TEST-ONE OK: %s in %.2fs | granules=%d | cov=%.1f%% | %.1f KB/cycle (4yr 6h est=%.1f MB)",
            cycle_dt.isoformat(), el, len(buf), cov, sz_kb, sz_kb * 5840 / 1024.0,
        )
        ok = arr[0] != 0
        if ok.any():
            bt18 = decode_bt_u8(arr[0][ok])
            LOG.info("  bt18 stats: min=%.1fK mean=%.1fK max=%.1fK", bt18.min(), bt18.mean(), bt18.max())
        return

    for y in args.years:
        build_year(y, args.out, args.stride_h, args.workers, args.work_dir, args.min_free_gib, day_workers=args.day_workers)


if __name__ == "__main__":
    main()
