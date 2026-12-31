#!/usr/bin/env python3
"""Build compact 100% observation-only GOES-East/West optical-flow wind archive.

Saves yearly compressed archives `data/plains/conus/goes_flow_v1/goes_flow_v1_{year}_{stride_h}h.npz`
with:
  - `hours`:     int64 UTC epoch hours
  - `bands`:     ("08", "09", "10", "13")
  - `uv_max_ms`: float32 (85.0)
  - `data`:      uint8 (N, 9, 240, 384) -> C08(u,v), C09(u,v), C10(u,v), C13(u,v), conf

Absolute boundary: ONLY raw GOES-16/17/18/19 `ABI-L2-CMIPF` brightness temperatures
(`CMI` in K) are ever touched. Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or
NOAA Level-2 DMW / retrievals.
"""

from __future__ import annotations

import argparse
import logging
import os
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

from pipeline.plains.archive import catalog
from pipeline.plains.goes_flow_v1 import (
    FLOW_BANDS,
    FLOW_CHANNELS,
    MISS_U8,
    UV_MAX_MS,
    compute_vorticity_divergence,
    decode_conf_u8,
    decode_cycle_flow_blobs,
    decode_uv_u8,
    download_cycle_flow_blobs,
    fetch_cycle_flow,
)
from pipeline.plains.neural_atmos_v2 import NY_V2, NX_V2, NeuralAtmosV2Grid
from pipeline.plains.observations import LEVELS, UPPER
from pipeline.plains.records import upper_history

LOG = logging.getLogger("build_goes_flow_v1_archive")
KT_TO_MS = 0.514444444


def build_year(year: int, out_dir: Path, stride_h: int, workers: int) -> Path:
    out_path = out_dir / f"goes_flow_v1_{year}_{stride_h}h.npz"
    if out_path.is_file():
        LOG.info("Skipping existing %s (%.1f MB)", out_path.name, out_path.stat().st_size / 1e6)
        return out_path
    out_dir.mkdir(parents=True, exist_ok=True)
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
    data = np.zeros((n, FLOW_CHANNELS, NY_V2, NX_V2), dtype=np.uint8)
    hours = np.array([int(c.timestamp() // 3600) for c in cycles], dtype=np.int64)
    t0 = time.monotonic()
    ok_cycles = 0
    LOG.info("Building %s: %d cycles (stride=%dh, workers=%d)", out_path.name, n, stride_h, workers)

    with ThreadPoolExecutor(max_workers=workers) as band_pool, ThreadPoolExecutor(max_workers=2) as pre:
        futs = [
            pre.submit(download_cycle_flow_blobs, dt, band_pool, timeout=(8.0, 30.0))
            for dt in cycles[:2]
        ]
        for i in range(n):
            blobs = futs.pop(0).result()
            if i + 2 < n:
                futs.append(
                    pre.submit(download_cycle_flow_blobs, cycles[i + 2], band_pool, timeout=(8.0, 30.0))
                )
            arr = decode_cycle_flow_blobs(blobs)
            data[i] = arr
            if (arr[6] != MISS_U8).any():
                ok_cycles += 1
            if (i + 1) == 5 or (i + 1) % 50 == 0 or (i + 1) == n:
                elapsed = time.monotonic() - t0
                rate = (i + 1) / max(elapsed, 1e-3)
                eta = (n - (i + 1)) / max(rate, 1e-4)
                cov = float((arr[6] != MISS_U8).mean() * 100.0)
                LOG.info(
                    "  %d %d/%d (ok=%d, last C13 cov=%.1f%%, %.2f cyc/s, elapsed=%.0fs, ETA=%.0fs)",
                    year, i + 1, n, ok_cycles, cov, rate, elapsed, eta,
                )

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        hours=hours,
        bands=np.array(FLOW_BANDS),
        uv_max_ms=np.float32(UV_MAX_MS),
        data=data,
    )
    tmp.replace(out_path)
    LOG.info(
        "Saved %s: %.1f MB (%d/%d valid cycles) in %.0fs",
        out_path.name, out_path.stat().st_size / 1e6, ok_cycles, n, time.monotonic() - t0,
    )
    return out_path


def run_test_one(workers: int) -> None:
    dt = datetime(2026, 4, 10, 0, tzinfo=UTC)
    t0 = time.monotonic()
    arr = fetch_cycle_flow(dt, workers=workers, timeout=(8.0, 30.0))
    el = time.monotonic() - t0
    with tempfile.NamedTemporaryFile(suffix=".npz") as tf:
        np.savez_compressed(tf.name, data=arr[None])
        sz_kb = os.path.getsize(tf.name) / 1024.0
    conf = decode_conf_u8(arr[8])
    cov_c13 = float((arr[6] != MISS_U8).mean() * 100.0)
    LOG.info(
        "TEST-ONE OK: %s in %.2fs | C13 cov=%.1f%% | conf mean=%.3f (p90=%.3f) | compressed=%.1f KB/cycle (8yr 12h est=%.2f GB)",
        dt.isoformat(), el, cov_c13, float(conf.mean()), float(np.percentile(conf, 90)),
        sz_kb, sz_kb * 5840 / 1e6,
    )
    for bi, b in enumerate(FLOW_BANDS):
        u = decode_uv_u8(arr[2 * bi])
        v = decode_uv_u8(arr[2 * bi + 1])
        ok = np.isfinite(u) & np.isfinite(v)
        cov = float(ok.mean() * 100.0)
        if ok.any():
            spd = np.hypot(u[ok], v[ok])
            vort, div = compute_vorticity_divergence(u, v)
            v_ok = np.isfinite(vort)
            peak_vort = float(np.nanpercentile(vort[v_ok], 99.5) * 1e4) if v_ok.any() else float("nan")
            mean_spd_hi = float(np.hypot(u, v)[ok & (conf >= 0.25)].mean()) if (ok & (conf >= 0.25)).any() else float("nan")
            LOG.info(
                "  C%s: cov=%.1f%% mean_spd=%.2f m/s (conf>=0.25: %.2f m/s) p95_spd=%.2f m/s peak_cyc_vort=%.2f e-4/s",
                b, cov, float(spd.mean()), mean_spd_hi, float(np.percentile(spd, 95)), peak_vort,
            )


def verify_raob(out_dir: Path, year: int, stride_h: int, conf_min: float = 0.25) -> None:
    path = out_dir / f"goes_flow_v1_{year}_{stride_h}h.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Archive not found: {path}")
    with np.load(path) as z:
        hours = np.asarray(z["hours"], dtype=np.int64)
        data = np.asarray(z["data"], dtype=np.uint8)

    grid = NeuralAtmosV2Grid()
    grid_lat, grid_lon = grid.latlon()
    sites = catalog()["balloons"]
    # Nearest grid index for each RAOB site within the grid domain
    s_rows, s_cols, s_keep = [], [], []
    for j, s in enumerate(sites):
        d2 = (grid_lat - float(s["lat"])) ** 2 + (grid_lon - float(s["lon"])) ** 2
        idx = int(np.argmin(d2))
        r, c = divmod(idx, NX_V2)
        if 1 <= r < NY_V2 - 1 and 1 <= c < NX_V2 - 1 and d2[r, c] <= 0.25:
            s_rows.append(r)
            s_cols.append(c)
            s_keep.append(j)
    rows = np.asarray(s_rows, dtype=np.int64)
    cols = np.asarray(s_cols, dtype=np.int64)
    keep = np.asarray(s_keep, dtype=np.int64)

    u_idx = UPPER.index("u")
    v_idx = UPPER.index("v")
    up = upper_history(int(hours.min()), int(hours.max()))
    up_start = int(hours.min()) // 12
    # Match each archive hour that falls on 00Z/12Z
    on_syn = (hours % 12) == 0
    sel_i = np.flatnonzero(on_syn)
    sel_h = hours[sel_i]
    up_i = sel_h // 12 - up_start
    ok_u = (up_i >= 0) & (up_i < len(up))
    sel_i, up_i = sel_i[ok_u], up_i[ok_u]

    conf_all = decode_conf_u8(data[sel_i, 8][:, rows, cols])
    LOG.info(
        "RAOB verification %d (%s): %d cycles x %d matched stations (conf>=%.2f)",
        year, path.name, len(sel_i), len(keep), conf_min,
    )
    for bi, b in enumerate(FLOW_BANDS):
        fu = decode_uv_u8(data[sel_i, 2 * bi][:, rows, cols])
        fv = decode_uv_u8(data[sel_i, 2 * bi + 1][:, rows, cols])
        for p_hpa in (300, 500, 700):
            li = LEVELS.index(p_hpa)
            bu = up[up_i][:, keep, li, u_idx] * KT_TO_MS
            bv = up[up_i][:, keep, li, v_idx] * KT_TO_MS
            m = (
                (conf_all >= conf_min)
                & np.isfinite(fu) & np.isfinite(fv)
                & np.isfinite(bu) & np.isfinite(bv)
            )
            n_m = int(m.sum())
            if n_m < 30:
                continue
            r_u = float(np.corrcoef(fu[m], bu[m])[0, 1])
            r_v = float(np.corrcoef(fv[m], bv[m])[0, 1])
            vrmse = float(np.sqrt(np.mean((fu[m] - bu[m]) ** 2 + (fv[m] - bv[m]) ** 2)))
            LOG.info(
                "  C%s vs %dhPa: n=%d  r_u=%.3f  r_v=%.3f  vec_RMSE=%.2f m/s",
                b, p_hpa, n_m, r_u, r_v, vrmse,
            )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/plains/conus/goes_flow_v1"))
    ap.add_argument("--years", type=int, nargs="+", default=[2025, 2026, 2024, 2023, 2022, 2021, 2020, 2019])
    ap.add_argument("--stride-h", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--test-one", action="store_true")
    ap.add_argument("--verify-raob", action="store_true")
    ap.add_argument("--year", type=int, default=2025)
    ap.add_argument("--conf-min", type=float, default=0.25)
    args = ap.parse_args()

    if args.test_one:
        run_test_one(args.workers)
        return
    if args.verify_raob:
        verify_raob(args.out, args.year, args.stride_h, conf_min=args.conf_min)
        return
    for y in args.years:
        build_year(y, args.out, args.stride_h, args.workers)


if __name__ == "__main__":
    main()
