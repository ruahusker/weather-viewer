#!/usr/bin/env python3
"""Build compact 100% observation-only NEXRAD F00 composite archive on 21 km (384x240) grid.

Downloads public IEM CONUS NEXRAD composite reflectivity (`n0q_YYYYMMDDHHMM.png`
+ worldfile, strictly causal `<= cycle_dt`, fallback `-5m` if `:00` missing).
Stores compressed yearly `.npz` files with `uint8` shape `(N, 2, 240, 384)`:
  - ch 0: reflectivity (`0` = clear/missing, `1..255` => `5.0..75.0 dBZ`)
  - ch 1: radar domain mask (`255` = inside valid CONUS n0q footprint, `0` = outside)

Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or satellite retrievals.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import requests
from PIL import Image

LOG = logging.getLogger("build_f00_refl_v2_archive")

NX_V2 = 384
NY_V2 = 240
DX_KM_V2 = 21.0
DY_KM_V2 = 21.0
LON0_V2 = -110.0
LAT0_V2 = 44.0

DBZ_MIN = 5.0
DBZ_MAX = 75.0
DBZ_STEP = (DBZ_MAX - DBZ_MIN) / 254.0

# Default IEM n0q worldfile (0.005 deg grid, upper-left center -126.0, 50.0)
DEFAULT_WLD = (0.005, -0.005, -126.0, 50.0)
_LOCAL = threading.local()
_SAMPLE_OFFSETS = np.array([-0.08, -0.04, 0.0, 0.04, 0.08], dtype=np.float64)


def grid_v2_latlon() -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(NX_V2, dtype=np.float64) - 0.5 * (NX_V2 - 1)) * DX_KM_V2
    ys = (np.arange(NY_V2, dtype=np.float64) - 0.5 * (NY_V2 - 1)) * DY_KM_V2
    xx, yy = np.meshgrid(xs, ys)
    lat = np.clip(LAT0_V2 + yy / 111.2, 12.0, 76.0)
    lon = LON0_V2 + xx / (111.2 * np.maximum(np.cos(np.radians(lat)), 0.22))
    return lat, lon


GRID_LAT, GRID_LON = grid_v2_latlon()
_OFF_Y, _OFF_X = np.meshgrid(_SAMPLE_OFFSETS, _SAMPLE_OFFSETS, indexing="ij")
_SAMPLE_LAT = GRID_LAT[..., None] + _OFF_Y.ravel()[None, None, :]
_SAMPLE_LON = GRID_LON[..., None] + _OFF_X.ravel()[None, None, :]


def _session() -> requests.Session:
    s = getattr(_LOCAL, "session", None)
    if s is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=12, pool_maxsize=12, max_retries=2)
        s.mount("https://", adapter)
        _LOCAL.session = s
    return s


def encode_dbz_u8(dbz: np.ndarray) -> np.ndarray:
    out = np.zeros(dbz.shape, dtype=np.uint8)
    ok = np.isfinite(dbz) & (dbz >= DBZ_MIN)
    if ok.any():
        q = np.rint((dbz[ok] - DBZ_MIN) / DBZ_STEP) + 1.0
        out[ok] = np.clip(q, 1.0, 255.0).astype(np.uint8)
    return out


def decode_dbz_u8(code: np.ndarray) -> np.ndarray:
    out = np.full(code.shape, np.nan, dtype=np.float32)
    ok = code != 0
    if ok.any():
        out[ok] = DBZ_MIN + (code[ok].astype(np.float32) - 1.0) * DBZ_STEP
    return out


def _iem_url(dt: datetime, ext: str = "png") -> str:
    return (
        f"https://mesonet.agron.iastate.edu/archive/data/"
        f"{dt.year:04d}/{dt.month:02d}/{dt.day:02d}/GIS/uscomp/"
        f"n0q_{dt.strftime('%Y%m%d%H%M')}.{ext}"
    )


def _fetch_n0q(cycle_dt: datetime) -> tuple[datetime, bytes, tuple[float, float, float, float]] | None:
    s = _session()
    for back_min in (0, 5):
        dt = cycle_dt - timedelta(minutes=back_min)
        try:
            r = s.get(_iem_url(dt, "png"), timeout=(6, 20))
            if r.status_code != 200 or len(r.content) < 1000:
                continue
            wld = DEFAULT_WLD
            rw = s.get(_iem_url(dt, "wld"), timeout=(5, 10))
            if rw.status_code == 200:
                vals = [float(x) for x in rw.text.strip().splitlines()[:6]]
                if len(vals) == 6 and vals[0] > 0 and vals[3] < 0:
                    wld = (vals[0], vals[3], vals[4], vals[5])
            return dt, r.content, wld
        except (requests.RequestException, ValueError):
            continue
    return None


def _project_n0q_to_v2(
    png_bytes: bytes,
    wld: tuple[float, float, float, float],
    *,
    inspect: bool = False,
) -> np.ndarray:
    """Decode indexed IEM n0q PNG and area-average onto 21 km (2, 240, 384) uint8."""
    with Image.open(io.BytesIO(png_bytes)) as im:
        mode = im.mode
        arr = np.asarray(im)
    if inspect:
        u_vals = np.unique(arr)
        LOG.info(
            "n0q PNG mode=%s shape=%s unique_count=%d min=%d max=%d sample_vals=%s",
            mode, arr.shape, len(u_vals), int(u_vals.min()), int(u_vals.max()),
            u_vals[:15].tolist(),
        )
    if arr.ndim == 3:
        arr = arr[..., 0]
    h_img, w_img = arr.shape
    dx, dy, lon_ul, lat_ul = wld  # dy is negative

    # Standard IEM n0q indexed mapping: 0 = missing/clear, idx -> (idx - 66) * 0.5 dBZ
    col = np.rint((_SAMPLE_LON - lon_ul) / dx).astype(np.int64)
    row = np.rint((_SAMPLE_LAT - lat_ul) / dy).astype(np.int64)
    in_bounds = (col >= 0) & (col < w_img) & (row >= 0) & (row < h_img)

    col_c = np.clip(col, 0, w_img - 1)
    row_c = np.clip(row, 0, h_img - 1)
    raw = np.where(in_bounds, arr[row_c, col_c], 0).astype(np.float32)

    # Convert valid echoes (idx >= 76 => >= 5 dBZ); 0 stays clear
    dbz_s = np.where((raw > 0.0) & (raw < 256.0), (raw - 66.0) * 0.5, 0.0)
    dbz_s = np.where(dbz_s >= DBZ_MIN, np.clip(dbz_s, DBZ_MIN, DBZ_MAX), 0.0)

    n_in = in_bounds.sum(axis=-1)
    domain_mask = n_in >= 13  # >50% of 5x5 sub-samples inside n0q footprint
    mean_dbz = np.where(
        n_in > 0,
        (dbz_s * in_bounds).sum(axis=-1) / np.maximum(n_in, 1),
        0.0,
    ).astype(np.float32)

    out = np.zeros((2, NY_V2, NX_V2), dtype=np.uint8)
    out[0] = encode_dbz_u8(np.where(domain_mask, mean_dbz, np.nan))
    out[1] = np.where(domain_mask, np.uint8(255), np.uint8(0))
    return out


def fetch_cycle(cycle_dt: datetime, *, inspect: bool = False) -> np.ndarray:
    res = _fetch_n0q(cycle_dt)
    if res is None:
        return np.zeros((2, NY_V2, NX_V2), dtype=np.uint8)
    _, png_bytes, wld = res
    return _project_n0q_to_v2(png_bytes, wld, inspect=inspect)


def build_year(year: int, out_dir: Path, stride_h: int, workers: int) -> None:
    out_path = out_dir / f"f00_refl_v2_{year}_{stride_h}h.npz"
    if out_path.is_file():
        LOG.info("Skipping existing %s (%.1f MB)", out_path.name, out_path.stat().st_size / 1e6)
        return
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
    data = np.zeros((n, 2, NY_V2, NX_V2), dtype=np.uint8)
    hours = np.array([int(c.timestamp() // 3600) for c in cycles], dtype=np.int64)
    ok_cycles = 0
    t0 = time.monotonic()
    LOG.info("Building %s: %d cycles (stride=%dh, workers=%d)", out_path.name, n, stride_h, workers)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fetch_cycle, dt): i for i, dt in enumerate(cycles)}
        done = 0
        for f in as_completed(futs):
            idx = futs[f]
            arr = f.result()
            data[idx] = arr
            if (arr[1] != 0).any():
                ok_cycles += 1
            done += 1
            if done == 10 or done % 100 == 0 or done == n:
                elapsed = time.monotonic() - t0
                rate = done / max(elapsed, 1e-3)
                eta = (n - done) / max(rate, 1e-4)
                echo_pct = float((arr[0] != 0).mean() * 100.0)
                LOG.info(
                    "  %d %d/%d (ok=%d, last echo=%.2f%%, %.2f cyc/s, elapsed=%.0fs, ETA=%.0fs)",
                    year, done, n, ok_cycles, echo_pct, rate, elapsed, eta,
                )

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        hours=hours,
        dbz_min=np.float32(DBZ_MIN),
        dbz_max=np.float32(DBZ_MAX),
        dbz_step=np.float32(DBZ_STEP),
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
    ap.add_argument("--out", type=Path, default=Path("data/plains/conus/f00_refl_v2"))
    ap.add_argument("--years", type=int, nargs="+", default=[2025, 2026, 2024, 2023, 2022, 2021, 2020])
    ap.add_argument("--stride-h", type=int, default=6)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--test-one", action="store_true")
    args = ap.parse_args()

    if args.test_one:
        dt = datetime(2025, 6, 1, 0, tzinfo=UTC)
        t0 = time.monotonic()
        arr = fetch_cycle(dt, inspect=True)
        el = time.monotonic() - t0
        mask_pct = float((arr[1] != 0).mean() * 100.0)
        echo_ok = arr[0] != 0
        echo_pct = float(echo_ok.mean() * 100.0)
        with tempfile.NamedTemporaryFile(suffix=".npz") as tf:
            np.savez_compressed(tf.name, data=arr[None])
            sz_kb = os.path.getsize(tf.name) / 1024.0
        LOG.info(
            "TEST-ONE OK: %s in %.2fs | mask=%.1f%% echo>=5dBZ=%.2f%% | %.1f KB/cycle (7yr 6h est=%.1f MB)",
            dt.isoformat(), el, mask_pct, echo_pct, sz_kb, sz_kb * 10220 / 1024.0,
        )
        if echo_ok.any():
            vals = decode_dbz_u8(arr[0][echo_ok])
            LOG.info("  dBZ stats: min=%.1f mean=%.1f p95=%.1f max=%.1f", vals.min(), vals.mean(), np.percentile(vals, 95), vals.max())
        return

    for y in args.years:
        build_year(y, args.out, args.stride_h, args.workers)


if __name__ == "__main__":
    main()
