"""100% observation-only NOAA-20/21 ATMS 3D ocean temperature & WV sounding (`atms_temp_v1`).

Reads raw `ATMS-SDR` + `ATMS-SDR-GEO` channels `1, 2, 6, 7, 8, 9, 10`:
  - Ch 1  (23.8 GHz): column ocean water vapor (atmospheric rivers)
  - Ch 2  (31.4 GHz): ocean cloud liquid water / rainfall cores
  - Ch 6  (52.8 GHz): lower-troposphere oxygen temperature (~850 hPa)
  - Ch 7  (53.6 GHz): lower-mid troposphere oxygen temperature (~700 hPa)
  - Ch 8  (54.4 GHz): mid-troposphere oxygen temperature (~500 hPa)
  - Ch 9  (54.9 GHz): upper-troposphere oxygen temperature (~300 hPa)
  - Ch 10 (55.5 GHz): tropopause / lower-stratosphere temperature (~200 hPa)

Covers the FULL `384x240` (`21 km`) `NeuralAtmosV2Grid` (`lat 12..76`, `lon -180..-40`),
capturing far-Pacific and Western Atlantic storm genesis directly.

Reuses `pipeline.atms` read-only. Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN,
or satellite retrievals. Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from pipeline.atms import FOLDER, MONIKER, Source, download, file_string, inventory

from .coverage import ROOT
from .neural_atmos_v2 import DX_KM_V2, DY_KM_V2, LAT0_V2, LON0_V2, NX_V2, NY_V2

LOG = logging.getLogger(__name__)

TEMP_BANDS = (1, 2, 6, 7, 8, 9, 10)
TEMP_CH_IDX = (0, 1, 5, 6, 7, 8, 9)
ATMS_TEMP_CHANNELS = 8  # 7 BT channels + 1 pass-age channel

BT_MIN = 140.0
BT_MAX = 310.0
BT_STEP = (BT_MAX - BT_MIN) / 254.0
AGE_MAX_H = 8.0
AGE_STEP = AGE_MAX_H / 254.0
DEFAULT_CACHE_DIR = ROOT / "atms_temp_v1" / "live_cache"

_H5_LOCK = threading.Lock()


def in_v2_region(lat: np.ndarray, lon: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Full `NeuralAtmosV2Grid` bounding region covering far-Pacific and Western Atlantic."""
    return (
        (lat >= 12.0 - margin)
        & (lat <= 76.0 + margin)
        & (lon >= -180.0 - 2.0 * margin)
        & (lon <= -40.0 + 2.0 * margin)
    )


def project_v2(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project `(lon, lat)` onto exact `384x240` (`21 km`) `NeuralAtmosV2Grid` indices."""
    lat_c = np.clip(np.asarray(lat, dtype=np.float64), 12.0, 76.0)
    lon_a = np.asarray(lon, dtype=np.float64)
    y_km = (lat_c - LAT0_V2) * 111.2
    x_km = (lon_a - LON0_V2) * (111.2 * np.maximum(np.cos(np.radians(lat_c)), 0.22))
    col = np.rint(x_km / DX_KM_V2 + 0.5 * (NX_V2 - 1)).astype(np.int64)
    row = np.rint(y_km / DY_KM_V2 + 0.5 * (NY_V2 - 1)).astype(np.int64)
    return col, row


def encode_bt_u8(kelvin: np.ndarray) -> np.ndarray:
    """Quantize Kelvin brightness temperatures to uint8 (`0`=missing, `1..255` => `140..310 K`)."""
    arr = np.asarray(kelvin, dtype=np.float32)
    out = np.zeros(arr.shape, dtype=np.uint8)
    ok = np.isfinite(arr)
    if ok.any():
        q = np.rint((arr[ok] - BT_MIN) / BT_STEP) + 1.0
        out[ok] = np.clip(q, 1.0, 255.0).astype(np.uint8)
    return out


def decode_bt_u8(code: np.ndarray) -> np.ndarray:
    """Decode uint8 brightness temperatures back to float32 Kelvin (`0` => NaN)."""
    c = np.asarray(code)
    out = np.full(c.shape, np.nan, dtype=np.float32)
    ok = c != 0
    if ok.any():
        out[ok] = BT_MIN + (c[ok].astype(np.float32) - 1.0) * BT_STEP
    return out


def encode_age_u8(age_h: np.ndarray) -> np.ndarray:
    """Quantize overpass age in hours to uint8 (`0`=missing, `1..255` => `(0..8.0 h]`)."""
    arr = np.asarray(age_h, dtype=np.float32)
    out = np.zeros(arr.shape, dtype=np.uint8)
    ok = np.isfinite(arr) & (arr > 0.0) & (arr <= AGE_MAX_H)
    if ok.any():
        q = np.rint(arr[ok] / AGE_STEP)
        out[ok] = np.clip(q, 1.0, 255.0).astype(np.uint8)
    return out


def decode_age_u8(code: np.ndarray) -> np.ndarray:
    """Decode uint8 overpass age back to float32 hours (`0` => NaN)."""
    c = np.asarray(code)
    out = np.full(c.shape, np.nan, dtype=np.float32)
    ok = c != 0
    if ok.any():
        out[ok] = c[ok].astype(np.float32) * AGE_STEP
    return out


def decode_temp_granule(sdr: Path, geo: Path, source: Source) -> np.ndarray:
    """Decode paired ATMS SDR/GEO HDF5 into `(M, 12)` float32 rows.

    Columns: `[scan, beam, lat, lon, zenith, bt1, bt2, bt6, bt7, bt8, bt9, bt10]`.
    Enforces strict metadata matching, quality flags, and `in_v2_region`.
    """
    import h5py

    idx = list(TEMP_CH_IDX)
    with h5py.File(geo, "r") as g, h5py.File(sdr, "r") as s:
        a = g["All_Data/ATMS-SDR-GEO_All"]
        b = s["All_Data/ATMS-SDR_All"]
        expected = MONIKER[source.satellite].upper()
        if file_string(s, "N_GEO_Ref") != geo.name or any(
            file_string(f, "Platform_Short_Name") != expected for f in (s, g)
        ):
            raise ValueError("Wrong ATMS geolocation")
        si = s["Data_Products/ATMS-SDR/ATMS-SDR_Gran_0"]
        gi = g["Data_Products/ATMS-SDR-GEO/ATMS-SDR-GEO_Gran_0"]
        if file_string(si, "N_Granule_ID") != file_string(gi, "N_Granule_ID"):
            raise ValueError("Mismatched ATMS granule")

        lat, lon, angle = (a[k][...] for k in ("Latitude", "Longitude", "SatelliteZenithAngle"))
        ok = (a["QF1_ATMSSDRGEO"][...] == 0) & (b["QF19_SCAN_ATMSSDR"][...] == 0)
        for qf_num in (20, 21, 22):
            ok &= (b[f"QF{qf_num}_ATMSSDR"][:, idx] == 0).all(1)

        raw = b["BrightnessTemperature"][:, :, idx]
        mult, offset = b["BrightnessTemperatureFactors"][...]
        temperature = raw.astype(np.float32) * float(mult) + float(offset)
        if raw.shape != (12, 96, len(idx)) or lat.shape != (12, 96) or ok.shape != (12,):
            raise ValueError(f"Unexpected ATMS layout: raw={raw.shape}, lat={lat.shape}, ok={ok.shape}")

        valid = in_v2_region(lat, lon) & ok[:, None] & (angle >= 0.0) & (angle <= 55.0)
        valid &= ((raw < 65528) & (temperature > 130.0) & (temperature < 335.0)).all(2)
        js, ks = np.nonzero(valid)
        if len(js) == 0:
            return np.empty((0, 5 + len(idx)), dtype=np.float32)
        return np.column_stack(
            (js, ks, lat[valid], lon[valid], angle[valid], temperature[valid])
        ).astype(np.float32)


def rasterize_cycle_points(
    points_list: list[tuple[datetime, datetime, np.ndarray]],
    cycle_dt: datetime,
    *,
    lookback_h: float = AGE_MAX_H,
) -> np.ndarray:
    """Rasterize strictly causal ATMS granules onto uint8 `(8, 240, 384)` (newest overpass wins).

    Rejects any granule with `available > cycle_dt` or `not (0 < age_h <= lookback_h)`.
    """
    n_bt = len(TEMP_BANDS)
    bt_grid = np.full((n_bt, NY_V2, NX_V2), np.nan, dtype=np.float32)
    age_grid = np.full((NY_V2, NX_V2), np.nan, dtype=np.float32)

    eligible: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    for start_dt, avail_dt, pts in points_list:
        if avail_dt > cycle_dt or pts is None or len(pts) == 0:
            continue
        age_h = (cycle_dt - start_dt).total_seconds() / 3600.0
        if not (0.0 < age_h <= float(lookback_h)):
            continue
        col, row = project_v2(pts[:, 3], pts[:, 2])
        ok = (col >= 0) & (col < NX_V2) & (row >= 0) & (row < NY_V2)
        if not ok.any():
            continue
        eligible.append((age_h, row[ok], col[ok], pts[ok, 5 : 5 + n_bt]))

    # Paint oldest first so the newest valid overpass strictly wins on every cell
    eligible.sort(key=lambda item: item[0], reverse=True)
    for age_h, rr, cc, bt in eligible:
        for bi in range(n_bt):
            bt_grid[bi, rr, cc] = bt[:, bi]
        age_grid[rr, cc] = np.float32(age_h)

    out = np.zeros((ATMS_TEMP_CHANNELS, NY_V2, NX_V2), dtype=np.uint8)
    for bi in range(n_bt):
        out[bi] = encode_bt_u8(bt_grid[bi])
    out[n_bt] = encode_age_u8(age_grid)
    return out


def fetch_safe_granule(root: Path, item: Source) -> Path:
    """Download ATMS granule outside HDF5 lock; serialize `h5py.is_hdf5` checks."""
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


def fetch_day_temp_points(
    work_dir: Path,
    sat: str,
    day_dt: datetime,
    workers: int,
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
) -> list[tuple[datetime, datetime, np.ndarray]]:
    """Download, filter, decode one UTC day for `sat`; return `[(start, available, pts)]`."""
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
                LOG.warning("ATMS-temp inventory skipped %s %s %s: %s", sat, day_dt.strftime("%Y%m%d"), group, exc)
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
                p = fetch_safe_granule(day_dir, candidates[i])
                with _H5_LOCK:
                    with h5py.File(p, "r") as f:
                        g = f["All_Data/ATMS-SDR-GEO_All"]
                        return i, bool(in_v2_region(g["Latitude"][...], g["Longitude"][...], margin).any())
            except Exception:
                return i, False

        def extract(i: int) -> tuple[datetime, datetime, np.ndarray] | None:
            try:
                sensor = readings[candidates[i].identity]
                p = fetch_safe_granule(day_dir, sensor)
                with _H5_LOCK:
                    with h5py.File(p, "r") as f:
                        ref = geos.get(file_string(f, "N_GEO_Ref"))
                if ref is None or ref.identity != sensor.identity:
                    return None
                q = fetch_safe_granule(day_dir, ref)
                with _H5_LOCK:
                    pts = decode_temp_granule(p, q, sensor)
                if len(pts) == 0:
                    return None

                def _causal_avail(src: Source) -> datetime:
                    if (src.modified - src.created) <= timedelta(hours=6):
                        return src.available
                    return max(src.end, src.created) + timedelta(minutes=10)

                return sensor.start, max(_causal_avail(sensor), _causal_avail(ref)), pts
            except Exception as exc:
                LOG.debug("ATMS-temp extract skip %s: %s", candidates[i].identity, exc)
                return None

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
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


def _prune_cache(cache_dir: Path, keep_cycles: int) -> None:
    if keep_cycles <= 0:
        return
    files = sorted(cache_dir.glob("atms_temp_v1_live_*.npy"))
    for old in files[:-keep_cycles]:
        try:
            old.unlink()
        except OSError:
            pass


def fetch_live_atms_temp_u8(
    cycle_dt: datetime,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    timeout_s: float = 20.0,
    lookback_h: float = AGE_MAX_H,
    workers: int = 4,
    keep_cycles: int = 4,
    allow_network: bool = True,
) -> np.ndarray:
    """Cached live causal ATMS Ch 1,2,6-10 fetcher returning uint8 `(8, 240, 384)`."""
    del timeout_s  # pipeline.atms.download manages its own bounded request timeout
    dt_utc = cycle_dt.astimezone(UTC) if cycle_dt.tzinfo else cycle_dt.replace(tzinfo=UTC)
    stamp = dt_utc.strftime("%Y%m%d%H")
    cache_path = cache_dir / f"atms_temp_v1_live_{stamp}.npy"
    if cache_path.is_file():
        try:
            arr = np.load(cache_path)
            if arr.shape == (ATMS_TEMP_CHANNELS, NY_V2, NX_V2) and arr.dtype == np.uint8:
                return arr
        except Exception:
            pass

    if not allow_network:
        return np.zeros((ATMS_TEMP_CHANNELS, NY_V2, NX_V2), dtype=np.uint8)

    t0 = time.monotonic()
    w_start = dt_utc - timedelta(hours=float(lookback_h))
    days = sorted({w_start.replace(hour=0, minute=0, second=0, microsecond=0), dt_utc.replace(hour=0, minute=0, second=0, microsecond=0)})
    buf: list[tuple[datetime, datetime, np.ndarray]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="atms_temp_live_") as td:
            work = Path(td)
            for d in days:
                for sat in MONIKER:
                    buf.extend(fetch_day_temp_points(work, sat, d, workers, window_start=w_start, window_end=dt_utc))
        out = rasterize_cycle_points(buf, dt_utc, lookback_h=lookback_h)
    except Exception as exc:
        LOG.warning("ATMS-temp live %sZ failed: %s", stamp, exc)
        return np.zeros((ATMS_TEMP_CHANNELS, NY_V2, NX_V2), dtype=np.uint8)

    cov = float((out[7] != 0).mean() * 100.0)
    elapsed = time.monotonic() - t0
    if cov > 0.0:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp.npy")
            np.save(tmp, out)
            tmp.replace(cache_path)
            _prune_cache(cache_dir, keep_cycles)
        except OSError as exc:
            LOG.debug("ATMS-temp cache write skipped: %s", exc)
        LOG.info("ATMS-temp live %sZ loaded in %.2fs (cov=%.1f%%)", stamp, elapsed, cov)
    else:
        LOG.warning("ATMS-temp live %sZ empty after %.2fs", stamp, elapsed)
    return out
