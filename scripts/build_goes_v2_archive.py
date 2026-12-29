#!/usr/bin/env python3
"""Build compact 100% observation-only GOES-East/West raw ABI-L2-CMIPF archive for NeuralAtmos-v2.

Downloads ONLY raw measured brightness temperatures (`CMI` in Kelvin) for bands
C08 (6.2um), C09 (6.9um), C10 (7.3um), C12 (9.6um), C13 (10.3um), C15 (12.3um)
from public NOAA AWS S3 (`noaa-goes16/19`, `noaa-goes17/18`). Strictly NO
GFS-backed Level-2 retrievals (`TPW`, `DSI`, `CAPE`, etc.) are ever touched.

Each cycle is strictly causal: uses the latest scan with `end_time <= cycle_time`.
Projects directly onto the NeuralAtmos-v2 384x240 (~21 km) grid using analytical
geostationary projection indexing and saves compact yearly compressed `.npz`
files (`int16`, Kelvin * 100, `-32768` = missing).
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np
import requests

LOG = logging.getLogger("build_goes_v2_archive")

BANDS = ("08", "09", "10", "12", "13", "15")
# Compact lossless-enough uint8 quantization: 0 = missing, 1..255 => 190.55..330.25 K
MISS_U8 = np.uint8(0)
K_OFFSET = 190.0
K_STEP = 0.55


def encode_bt_u8(kelvin: np.ndarray) -> np.ndarray:
    ok = np.isfinite(kelvin)
    out = np.zeros(kelvin.shape, dtype=np.uint8)
    if ok.any():
        q = np.rint((kelvin[ok] - K_OFFSET) / K_STEP) + 1.0
        out[ok] = np.clip(q, 1.0, 255.0).astype(np.uint8)
    return out


def decode_bt_u8(code: np.ndarray) -> np.ndarray:
    out = np.full(code.shape, np.nan, dtype=np.float32)
    ok = code != 0
    if ok.any():
        out[ok] = K_OFFSET + (code[ok].astype(np.float32) - 1.0) * K_STEP
    return out

# NeuralAtmos-v2 grid geometry (exact 2x resolution of NeuralAtmos-v1)
NX_V2 = 384
NY_V2 = 240
DX_KM_V2 = 21.0
DY_KM_V2 = 21.0
LON0_V2 = -110.0
LAT0_V2 = 44.0

# Operational handoff dates (UTC)
EAST_SWITCH = datetime(2025, 4, 7, 15, 0, tzinfo=UTC)
WEST_SWITCH = datetime(2023, 1, 4, 16, 0, tzinfo=UTC)

_KEY_RE = re.compile(r"<Key>([^<]+\.nc)</Key>")
_TIME_RE = re.compile(r"_e(\d{13})\d_")
_LOCAL = threading.local()
_PROJ_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int]] = {}
_PROJ_LOCK = threading.Lock()


def grid_v2_latlon() -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(NX_V2, dtype=np.float64) - 0.5 * (NX_V2 - 1)) * DX_KM_V2
    ys = (np.arange(NY_V2, dtype=np.float64) - 0.5 * (NY_V2 - 1)) * DY_KM_V2
    xx, yy = np.meshgrid(xs, ys)
    lat = np.clip(LAT0_V2 + yy / 111.2, 12.0, 76.0)
    lon = LON0_V2 + xx / (111.2 * np.maximum(np.cos(np.radians(lat)), 0.22))
    return lat, lon


GRID_LAT, GRID_LON = grid_v2_latlon()
PREFER_WEST = GRID_LON < -106.0


def _session() -> requests.Session:
    s = getattr(_LOCAL, "session", None)
    if s is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2)
        s.mount("https://", adapter)
        _LOCAL.session = s
    return s


def _geo_to_abi_index(
    lat_deg: np.ndarray,
    lon_deg: np.ndarray,
    proj_attrs: tuple[float, float, float, float, str],
    x_arr: np.ndarray,
    y_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
    """Exact GOES-R ABI fixed-grid analytical projection (returns slab-local row/col + mask)."""
    key = (proj_attrs, len(x_arr), len(y_arr), float(x_arr[0]), float(x_arr[-1]), float(y_arr[0]), float(y_arr[-1]))
    with _PROJ_LOCK:
        cached = _PROJ_CACHE.get(key)
        if cached is not None:
            return cached

    lon0_deg, h_sat, r_eq, r_pol, sweep = proj_attrs
    H = h_sat + r_eq
    e2 = (r_eq * r_eq - r_pol * r_pol) / (r_eq * r_eq)
    ratio2 = (r_pol / r_eq) ** 2

    phi = np.radians(lat_deg)
    lam = np.radians(lon_deg)
    lam0 = np.radians(lon0_deg)

    phi_c = np.arctan(ratio2 * np.tan(phi))
    r_c = r_pol / np.sqrt(1.0 - e2 * np.cos(phi_c) ** 2)
    sx = H - r_c * np.cos(phi_c) * np.cos(lam - lam0)
    sy = -r_c * np.cos(phi_c) * np.sin(lam - lam0)
    sz = r_c * np.sin(phi_c)

    # Visibility check on Earth's front hemisphere
    vis = (H * (H - sx)) >= (sy * sy + (r_eq / r_pol) ** 2 * sz * sz)
    if sweep == "x":
        xr = np.arcsin(np.clip(-sy / np.sqrt(sx * sx + sy * sy + sz * sz), -1.0, 1.0))
        yr = np.arctan2(sz, sx)
    else:
        yr = np.arcsin(np.clip(sz / np.sqrt(sx * sx + sy * sy + sz * sz), -1.0, 1.0))
        xr = np.arctan2(-sy, sx)

    dx = float(x_arr[1] - x_arr[0])
    dy = float(y_arr[1] - y_arr[0])
    col = np.rint((xr - float(x_arr[0])) / dx).astype(np.int64)
    row = np.rint((yr - float(y_arr[0])) / dy).astype(np.int64)
    valid = vis & (col >= 0) & (col < len(x_arr)) & (row >= 0) & (row < len(y_arr))
    rmin = int(row[valid].min())
    rmax = int(row[valid].max()) + 1
    cmin = int(col[valid].min())
    cmax = int(col[valid].max()) + 1
    r_loc = np.clip(row - rmin, 0, rmax - rmin - 1)
    c_loc = np.clip(col - cmin, 0, cmax - cmin - 1)
    res = (r_loc, c_loc, valid, rmin, rmax, cmin, cmax)
    with _PROJ_LOCK:
        _PROJ_CACHE[key] = res
    return res


def _parse_end_time(key: str) -> datetime | None:
    m = _TIME_RE.search(key)
    if not m:
        return None
    s = m.group(1)
    return datetime.strptime(s, "%Y%j%H%M%S").replace(tzinfo=UTC)


def _find_causal_key(bucket: str, band: str, cycle_dt: datetime) -> str | None:
    """Return latest ABI-L2-CMIPF key for `band` with end_time <= cycle_dt (searches -1h)."""
    s = _session()
    probe = cycle_dt - timedelta(minutes=1)
    for back_h in (0, 1):
        t = probe - timedelta(hours=back_h)
        for mode in ("M6", "M3", "M4"):
            prefix = f"ABI-L2-CMIPF/{t.year}/{t.timetuple().tm_yday:03d}/{t.hour:02d}/OR_ABI-L2-CMIPF-{mode}C{band}"
            try:
                r = s.get(
                    f"https://{bucket}.s3.amazonaws.com",
                    params={"list-type": 2, "prefix": prefix, "max-keys": 20},
                    timeout=(8, 15),
                )
                if r.status_code != 200:
                    continue
                keys = _KEY_RE.findall(r.text)
                if not keys:
                    continue
                cands = []
                for k in keys:
                    et = _parse_end_time(k)
                    if et is not None and et <= cycle_dt:
                        cands.append((et, k))
                if cands:
                    cands.sort()
                    return cands[-1][1]
            except requests.RequestException:
                continue
    return None


def _download_band(bucket: str, band: str, cycle_dt: datetime) -> tuple[str, bytes] | None:
    key = _find_causal_key(bucket, band, cycle_dt)
    if key is None:
        return None
    s = _session()
    url = f"https://{bucket}.s3.amazonaws.com/{key}"
    try:
        r = s.get(url, timeout=(8, 30))
        if r.status_code != 200:
            return None
        return key, r.content
    except requests.RequestException:
        return None


def _decode_and_project(key: str, data: bytes) -> np.ndarray | None:
    try:
        with netCDF4.Dataset("inmem.nc", mode="r", memory=data) as ds:
            p = ds.variables["goes_imager_projection"]
            attrs = (
                float(p.longitude_of_projection_origin),
                float(p.perspective_point_height),
                float(p.semi_major_axis),
                float(p.semi_minor_axis),
                str(getattr(p, "sweep_angle_axis", "x")),
            )
            x_arr = np.asarray(ds.variables["x"][:], dtype=np.float64)
            y_arr = np.asarray(ds.variables["y"][:], dtype=np.float64)
            r_loc, c_loc, valid, rmin, rmax, cmin, cmax = _geo_to_abi_index(
                GRID_LAT, GRID_LON, attrs, x_arr, y_arr
            )
            cmi_var = ds.variables["CMI"]
            slab = np.asarray(cmi_var[rmin:rmax, cmin:cmax], dtype=np.float32)
            if np.ma.isMaskedArray(slab):
                slab = np.ma.filled(slab, np.nan)
            out = np.full((NY_V2, NX_V2), np.nan, dtype=np.float32)
            vals = slab[r_loc, c_loc]
            ok = valid & np.isfinite(vals) & (vals >= 140.0) & (vals <= 360.0)
            out[ok] = vals[ok]
            return out
    except Exception as exc:
        LOG.debug("Decode failed for %s: %s", key, exc)
        return None


def _download_cycle_blobs(cycle_dt: datetime, band_pool: ThreadPoolExecutor) -> dict[tuple[str, str], tuple[str, bytes] | None]:
    east_bucket = "noaa-goes19" if cycle_dt >= EAST_SWITCH else "noaa-goes16"
    west_bucket = "noaa-goes18" if cycle_dt >= WEST_SWITCH else "noaa-goes17"
    tasks = [(b, east_bucket, "E") for b in BANDS] + [(b, west_bucket, "W") for b in BANDS]
    futs = {band_pool.submit(_download_band, bk, b, cycle_dt): (b, side) for b, bk, side in tasks}
    raw_blobs: dict[tuple[str, str], tuple[str, bytes] | None] = {}
    for f in as_completed(futs):
        raw_blobs[futs[f]] = f.result()
    return raw_blobs


def _decode_cycle_blobs(raw_blobs: dict[tuple[str, str], tuple[str, bytes] | None]) -> np.ndarray:
    """Decode HDF5/netCDF4 serially (libhdf5 is not thread-safe) into uint8 (6, 240, 384)."""
    results: dict[tuple[str, str], np.ndarray | None] = {}
    for k, blob in raw_blobs.items():
        results[k] = None if blob is None else _decode_and_project(blob[0], blob[1])

    out = np.zeros((len(BANDS), NY_V2, NX_V2), dtype=np.uint8)
    for bi, b in enumerate(BANDS):
        e = results.get((b, "E"))
        w = results.get((b, "W"))
        if e is None and w is None:
            continue
        if e is None:
            comp = w
        elif w is None:
            comp = e
        else:
            e_ok = np.isfinite(e)
            w_ok = np.isfinite(w)
            comp = np.where(
                PREFER_WEST,
                np.where(w_ok, w, e),
                np.where(e_ok, e, w),
            )
        out[bi] = encode_bt_u8(comp)
    return out


def fetch_cycle(cycle_dt: datetime, band_pool: ThreadPoolExecutor | None = None) -> np.ndarray:
    """Return uint8 (6, 240, 384) composite (0=missing, 1..255 => 190..330.25K) for one UTC cycle."""
    if band_pool is not None:
        return _decode_cycle_blobs(_download_cycle_blobs(cycle_dt, band_pool))
    east_bucket = "noaa-goes19" if cycle_dt >= EAST_SWITCH else "noaa-goes16"
    west_bucket = "noaa-goes18" if cycle_dt >= WEST_SWITCH else "noaa-goes17"
    raw_blobs = {
        (b, side): _download_band(bk, b, cycle_dt)
        for b, bk, side in ([(b, east_bucket, "E") for b in BANDS] + [(b, west_bucket, "W") for b in BANDS])
    }
    return _decode_cycle_blobs(raw_blobs)


def build_year(year: int, out_dir: Path, stride_h: int, workers: int) -> None:
    out_path = out_dir / f"goes_v2_{year}_{stride_h}h.npz"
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
    data = np.zeros((n, len(BANDS), NY_V2, NX_V2), dtype=np.uint8)
    hours = np.array([int(c.timestamp() // 3600) for c in cycles], dtype=np.int64)
    t0 = time.monotonic()
    ok_cycles = 0
    LOG.info("Building %s: %d cycles (stride=%dh, workers=%d)", out_path.name, n, stride_h, workers)

    # Pipeline downloads: prefetch next cycle's blobs while decoding current cycle serially
    with ThreadPoolExecutor(max_workers=workers) as band_pool, ThreadPoolExecutor(max_workers=2) as pre:
        futs = [pre.submit(_download_cycle_blobs, dt, band_pool) for dt in cycles[:2]]
        for i in range(n):
            blobs = futs.pop(0).result()
            if i + 2 < n:
                futs.append(pre.submit(_download_cycle_blobs, cycles[i + 2], band_pool))
            arr = _decode_cycle_blobs(blobs)
            data[i] = arr
            if (arr != MISS_U8).any():
                ok_cycles += 1
            if (i + 1) == 10 or (i + 1) % 100 == 0 or (i + 1) == n:
                elapsed = time.monotonic() - t0
                rate = (i + 1) / max(elapsed, 1e-3)
                eta = (n - (i + 1)) / max(rate, 1e-4)
                cov = float((arr[4] != MISS_U8).mean() * 100.0)
                LOG.info(
                    "  %d %d/%d (ok=%d, last C13 cov=%.1f%%, %.2f cyc/s, elapsed=%.0fs, ETA=%.0fs)",
                    year, i + 1, n, ok_cycles, cov, rate, elapsed, eta,
                )

    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        hours=hours,
        bands=np.array(BANDS),
        k_offset=np.float32(K_OFFSET),
        k_step=np.float32(K_STEP),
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
    ap.add_argument("--out", type=Path, default=Path("data/plains/conus/goes_v2"))
    ap.add_argument("--years", type=int, nargs="+", default=[2025, 2026, 2024, 2023, 2022, 2021, 2020, 2019])
    ap.add_argument("--stride-h", type=int, default=6)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--test-one", action="store_true")
    args = ap.parse_args()

    if args.test_one:
        dt = datetime(2026, 4, 10, 0, tzinfo=UTC)
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            arr = fetch_cycle(dt, band_pool=pool)
        el = time.monotonic() - t0
        covs = [round(float((arr[i] != MISS_U8).mean() * 100.0), 1) for i in range(len(BANDS))]
        with tempfile.NamedTemporaryFile(suffix=".npz") as tf:
            np.savez_compressed(tf.name, data=arr[None])
            sz_kb = os.path.getsize(tf.name) / 1024.0
        LOG.info("TEST-ONE OK: %s in %.2fs | band cov%%=%s | compressed=%.1f KB/cycle (8yr 6h est=%.2f GB)",
                 dt.isoformat(), el, dict(zip(BANDS, covs)), sz_kb, sz_kb * 11680 / 1e6)
        for i, b in enumerate(BANDS):
            ok = arr[i] != MISS_U8
            if ok.any():
                vals = decode_bt_u8(arr[i][ok])
                LOG.info("  C%s: min=%.1fK mean=%.1fK max=%.1fK", b, vals.min(), vals.mean(), vals.max())
        return

    for y in args.years:
        build_year(y, args.out, args.stride_h, args.workers)


if __name__ == "__main__":
    main()
