"""Live causal 100% observation-only NOAA-20/21 ATMS 183 GHz reader for NeuralAtmos-v3.

Reuses `pipeline.atms` (`ATMS-SDR` + `ATMS-SDR-GEO`, channels 18-22 only, strict
quality flags, strictly causal `available <= cycle_dt` and `0 < age_h <= lookback_h`).
Projects onto the exact `21 km (384x240)` grid matching `scripts/build_atms_v2_archive.py`:
  - ch 0..4: bt18..bt22 quantized (`0` = missing, `1..255` => `150.0..310.0 K`)
  - ch 5:    pass age (`0` = missing, `1..255` => `0.0..8.0 h`)

Maintains a small rolling local cache (default `data/plains/conus/atms_live_cache`,
pruning files older than 24h) and always fails gracefully to `(None, meta)` on
timeout or upstream error.

Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from pipeline.atms import BANDS, FOLDER, Source, decode, download, file_string, in_region, inventory
from .archive import ROOT

LOG = logging.getLogger(__name__)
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

DEFAULT_CACHE_DIR = ROOT / "atms_live_cache"
SATELLITES = ("n20", "n21")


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


def _prune_cache(cache_dir: Path, max_age_s: float = 86400.0) -> None:
    now_ts = time.time()
    try:
        for p in cache_dir.iterdir():
            if not p.is_file():
                continue
            try:
                if (now_ts - p.stat().st_mtime) > max_age_s:
                    p.unlink(missing_ok=True)
            except OSError:
                continue
    except OSError:
        pass


def _fetch_safe(cache_dir: Path, item: Source) -> Path:
    import h5py

    dst = cache_dir / Path(item.path).name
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
    return dst


def grid_atms_granules(
    cycle_dt: datetime,
    granules: list[tuple[datetime, datetime, np.ndarray]],
    *,
    lookback_h: float = AGE_MAX_H,
) -> np.ndarray:
    """Grid strictly causal ATMS beams onto `(6, 240, 384)` uint8 matching archive builder."""
    best_age = np.full((NY_V2, NX_V2), np.inf, dtype=np.float32)
    bt_sum = np.zeros((len(BANDS), NY_V2, NX_V2), dtype=np.float64)
    age_sum = np.zeros((NY_V2, NX_V2), dtype=np.float64)
    cnt = np.zeros((NY_V2, NX_V2), dtype=np.int32)

    eligible: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    for start_dt, avail_dt, pts in granules:
        if avail_dt > cycle_dt:
            continue
        age_h = (cycle_dt - start_dt).total_seconds() / 3600.0
        if not (0.0 < age_h <= lookback_h):
            continue
        col, row = project_v2(pts[:, 3], pts[:, 2])
        ok = (col >= 0) & (col < NX_V2) & (row >= 0) & (row < NY_V2)
        if not ok.any():
            continue
        cc, rr, bt = col[ok], row[ok], pts[ok, 5:10]
        np.minimum.at(best_age, (rr, cc), np.float32(age_h))
        eligible.append((age_h, rr, cc, bt))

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


def fetch_live_atms_u8(
    cycle_dt: datetime,
    *,
    cache_dir: Path | None = None,
    lookback_h: float = 8.0,
    timeout_s: float = 25.0,
) -> tuple[np.ndarray | None, dict]:
    """Fetch strictly causal NOAA-20/21 ATMS Ch 18-22 mosaic (`<= cycle_dt`) for `NeuralAtmos-v3`."""
    import h5py

    t0 = time.monotonic()
    deadline = t0 + max(5.0, float(timeout_s))
    if cycle_dt.tzinfo is None:
        cycle_dt = cycle_dt.replace(tzinfo=UTC)
    else:
        cycle_dt = cycle_dt.astimezone(UTC)

    cdir = DEFAULT_CACHE_DIR if cache_dir is None else Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    _prune_cache(cdir)

    win_start = cycle_dt - timedelta(hours=float(lookback_h))
    days = sorted({win_start.date(), cycle_dt.date()})
    granules: list[tuple[datetime, datetime, np.ndarray]] = []
    used_sats: list[str] = []

    try:
        for sat in SATELLITES:
            if time.monotonic() >= deadline:
                break
            records: list[Source] = []
            for d in days:
                if time.monotonic() >= deadline:
                    break
                day_dt = datetime(d.year, d.month, d.day, tzinfo=UTC)
                for group in FOLDER.values():
                    if time.monotonic() >= deadline:
                        break
                    try:
                        records.extend(inventory(cdir, sat, day_dt, group))
                    except Exception as exc:
                        LOG.debug("Live ATMS inventory skip %s %s %s: %s", sat, d, group, exc)
            readings: dict[str, Source] = {}
            geos: dict[str, Source] = {}
            for item in sorted(records, key=lambda r: r.available, reverse=True):
                if item.available > cycle_dt:
                    continue
                if item.start < win_start or item.start >= cycle_dt:
                    continue
                if item.path.startswith("ATMS-SDR-GEO/"):
                    geos[Path(item.path).name] = item
                else:
                    readings[item.identity] = item

            candidates = sorted(
                {g.identity: g for g in geos.values() if g.identity in readings}.values(),
                key=lambda v: v.start,
                reverse=True,
            )
            sat_hits = 0
            for cand in candidates:
                if time.monotonic() >= deadline:
                    break
                try:
                    p_geo = _fetch_safe(cdir, cand)
                    with _H5_LOCK:
                        with h5py.File(p_geo, "r") as f:
                            g = f["All_Data/ATMS-SDR-GEO_All"]
                            near = bool(in_region(g["Latitude"][...], g["Longitude"][...], 0.0).any())
                    if not near:
                        continue
                    sensor = readings[cand.identity]
                    p_sdr = _fetch_safe(cdir, sensor)
                    with _H5_LOCK:
                        with h5py.File(p_sdr, "r") as f:
                            ref = geos.get(file_string(f, "N_GEO_Ref"))
                    if ref is None or ref.identity != sensor.identity:
                        continue
                    p_ref = _fetch_safe(cdir, ref)
                    with _H5_LOCK:
                        pts = decode(p_sdr, p_ref, sensor)
                    if len(pts) > 0:
                        granules.append((sensor.start, max(sensor.available, ref.available), pts))
                        sat_hits += 1
                except Exception as exc:
                    LOG.debug("Live ATMS granule skip %s: %s", cand.identity, exc)
                    continue
            if sat_hits:
                used_sats.append(f"{sat}:{sat_hits}")

        if not granules:
            return None, {
                "live": False,
                "reason": "no_causal_overpass",
                "elapsed_s": round(time.monotonic() - t0, 2),
            }

        arr = grid_atms_granules(cycle_dt, granules, lookback_h=float(lookback_h))
        cov_pct = float((arr[5] != 0).mean() * 100.0)
        if cov_pct <= 0.0:
            return None, {
                "live": False,
                "reason": "zero_domain_coverage",
                "granules": len(granules),
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
        ages = arr[5][arr[5] != 0].astype(np.float32) * AGE_STEP
        return arr, {
            "live": True,
            "source": "noaa_atms_183ghz",
            "granules": len(granules),
            "satellites": used_sats,
            "cov_pct": round(cov_pct, 2),
            "min_age_h": round(float(ages.min()), 2),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "timed_out": time.monotonic() >= deadline,
        }
    except Exception as exc:
        LOG.warning("Live ATMS unavailable: %s", exc)
        return None, {"live": False, "error": str(exc), "elapsed_s": round(time.monotonic() - t0, 2)}


__all__ = [
    "AGE_MAX_H",
    "AGE_STEP",
    "BT_MAX",
    "BT_MIN",
    "BT_STEP",
    "DEFAULT_CACHE_DIR",
    "NX_V2",
    "NY_V2",
    "decode_bt_u8",
    "encode_age_u8",
    "encode_bt_u8",
    "fetch_live_atms_u8",
    "grid_atms_granules",
    "project_v2",
]
