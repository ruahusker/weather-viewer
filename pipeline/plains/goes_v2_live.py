"""Strictly causal, 100% observation-only live GOES-East/West raw ABI-L2-CMIPF reader.

Fetches ONLY raw measured brightness temperatures (`CMI` in Kelvin) for bands
C08 (6.2um), C09 (6.9um), C10 (7.3um), C12 (9.6um), C13 (10.3um), C15 (12.3um)
from public NOAA AWS S3 (`noaa-goes19`/`noaa-goes16` and `noaa-goes18`/`noaa-goes17`),
matching `scripts/build_goes_v2_archive.py` bit-for-bit on the 384x240 (~21 km)
`NeuralAtmosV2Grid`.

Absolute boundary: ZERO GFS-backed Level-2 satellite retrievals (`TPW`, `DSI`,
`CAPE`, etc.) are ever read or referenced. If NOAA S3 is slow or unreachable,
returns a zero uint8 array so `decode_goes_ctx` yields `sat_mask = 0` cleanly.
"""

from __future__ import annotations

import argparse
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np
import requests

from .coverage import ROOT
from .neural_atmos_v2 import (
    GOES_K_OFFSET,
    GOES_K_STEP,
    NX_V2,
    NY_V2,
    NeuralAtmosV2Grid,
    decode_goes_ctx,
)

LOG = logging.getLogger(__name__)

BANDS = ("08", "09", "10", "12", "13", "15")
MISS_U8 = np.uint8(0)
EAST_SWITCH = datetime(2025, 4, 7, 15, 0, tzinfo=UTC)
WEST_SWITCH = datetime(2023, 1, 4, 16, 0, tzinfo=UTC)
DEFAULT_CACHE_DIR = ROOT / "goes_v2" / "live_cache"

_KEY_RE = re.compile(r"<Key>([^<]+\.nc)</Key>")
_TIME_RE = re.compile(r"_e(\d{13})\d_")
_LOCAL = threading.local()
_PROJ_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int]] = {}
_PROJ_LOCK = threading.Lock()
_GRID_LAT, _GRID_LON = NeuralAtmosV2Grid().latlon()
_PREFER_WEST = _GRID_LON < -106.0


def encode_bt_u8(kelvin: np.ndarray) -> np.ndarray:
    """Quantize Kelvin brightness temperatures to uint8 (0=missing, 1..255 => 190.55..330.25 K)."""
    ok = np.isfinite(kelvin)
    out = np.zeros(kelvin.shape, dtype=np.uint8)
    if ok.any():
        q = np.rint((kelvin[ok] - GOES_K_OFFSET) / GOES_K_STEP) + 1.0
        out[ok] = np.clip(q, 1.0, 255.0).astype(np.uint8)
    return out


def _session() -> requests.Session:
    s = getattr(_LOCAL, "session", None)
    if s is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=12, pool_maxsize=12, max_retries=1)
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
    key = (proj_attrs, len(x_arr), len(y_arr), float(x_arr[0]), float(x_arr[-1]), float(y_arr[0]), float(y_arr[-1]))
    with _PROJ_LOCK:
        cached = _PROJ_CACHE.get(key)
        if cached is not None:
            return cached

    lon0_deg, h_sat, r_eq, r_pol, sweep = proj_attrs
    h_tot = h_sat + r_eq
    e2 = (r_eq * r_eq - r_pol * r_pol) / (r_eq * r_eq)
    ratio2 = (r_pol / r_eq) ** 2

    phi = np.radians(lat_deg.astype(np.float64))
    lam = np.radians(lon_deg.astype(np.float64))
    lam0 = np.radians(lon0_deg)

    phi_c = np.arctan(ratio2 * np.tan(phi))
    r_c = r_pol / np.sqrt(1.0 - e2 * np.cos(phi_c) ** 2)
    sx = h_tot - r_c * np.cos(phi_c) * np.cos(lam - lam0)
    sy = -r_c * np.cos(phi_c) * np.sin(lam - lam0)
    sz = r_c * np.sin(phi_c)

    vis = (h_tot * (h_tot - sx)) >= (sy * sy + (r_eq / r_pol) ** 2 * sz * sz)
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
    return datetime.strptime(m.group(1), "%Y%j%H%M%S").replace(tzinfo=UTC)


def _find_causal_key(bucket: str, band: str, cycle_dt: datetime, timeout: tuple[float, float]) -> str | None:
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
                    timeout=timeout,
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


def _download_band(bucket: str, band: str, cycle_dt: datetime, timeout: tuple[float, float]) -> tuple[str, bytes] | None:
    key = _find_causal_key(bucket, band, cycle_dt, timeout=timeout)
    if key is None:
        return None
    try:
        r = _session().get(f"https://{bucket}.s3.amazonaws.com/{key}", timeout=timeout)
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
                _GRID_LAT, _GRID_LON, attrs, x_arr, y_arr
            )
            slab = np.asarray(ds.variables["CMI"][rmin:rmax, cmin:cmax], dtype=np.float32)
            if np.ma.isMaskedArray(slab):
                slab = np.ma.filled(slab, np.nan)
            out = np.full((NY_V2, NX_V2), np.nan, dtype=np.float32)
            vals = slab[r_loc, c_loc]
            ok = valid & np.isfinite(vals) & (vals >= 140.0) & (vals <= 360.0)
            out[ok] = vals[ok]
            return out
    except Exception as exc:
        LOG.debug("GOES-v2 decode failed for %s: %s", key, exc)
        return None


def _prune_cache(cache_dir: Path, keep_cycles: int) -> None:
    if keep_cycles <= 0:
        return
    files = sorted(cache_dir.glob("goes_v2_live_*.npy"))
    for old in files[:-keep_cycles]:
        try:
            old.unlink()
        except OSError:
            pass


def fetch_live_goes_u8(
    cycle_dt: datetime,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    keep_cycles: int = 4,
    workers: int = 6,
    timeout: tuple[float, float] = (5.0, 20.0),
    allow_network: bool = True,
) -> np.ndarray:
    """Return strictly causal raw GOES uint8 (6, 240, 384) mosaic for `cycle_dt` (UTC).

    Uses parallel downloads followed by serial HDF5 decode (libhdf5 is not thread-safe).
    Never fails the publish loop: returns zeros on missing/unreachable data.
    """
    dt_utc = cycle_dt.astimezone(UTC) if cycle_dt.tzinfo else cycle_dt.replace(tzinfo=UTC)
    stamp = dt_utc.strftime("%Y%m%d%H")
    cache_path = cache_dir / f"goes_v2_live_{stamp}.npy"
    if cache_path.is_file():
        try:
            arr = np.load(cache_path)
            if arr.shape == (len(BANDS), NY_V2, NX_V2) and arr.dtype == np.uint8:
                return arr
        except Exception:
            pass

    if not allow_network:
        return np.zeros((len(BANDS), NY_V2, NX_V2), dtype=np.uint8)

    t0 = time.monotonic()
    east_bucket = "noaa-goes19" if dt_utc >= EAST_SWITCH else "noaa-goes16"
    west_bucket = "noaa-goes18" if dt_utc >= WEST_SWITCH else "noaa-goes17"
    tasks = [(b, east_bucket, "E") for b in BANDS] + [(b, west_bucket, "W") for b in BANDS]
    raw_blobs: dict[tuple[str, str], tuple[str, bytes] | None] = {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as pool:
        futs = {pool.submit(_download_band, bk, b, dt_utc, timeout): (b, side) for b, bk, side in tasks}
        for f in as_completed(futs):
            try:
                raw_blobs[futs[f]] = f.result()
            except Exception as exc:
                LOG.debug("GOES-v2 download error for %s: %s", futs[f], exc)
                raw_blobs[futs[f]] = None

    decoded: dict[tuple[str, str], np.ndarray | None] = {
        k: (None if blob is None else _decode_and_project(blob[0], blob[1]))
        for k, blob in raw_blobs.items()
    }

    out = np.zeros((len(BANDS), NY_V2, NX_V2), dtype=np.uint8)
    for bi, b in enumerate(BANDS):
        e = decoded.get((b, "E"))
        w = decoded.get((b, "W"))
        if e is None and w is None:
            continue
        if e is None:
            comp = w
        elif w is None:
            comp = e
        else:
            e_ok = np.isfinite(e)
            w_ok = np.isfinite(w)
            comp = np.where(_PREFER_WEST, np.where(w_ok, w, e), np.where(e_ok, e, w))
        out[bi] = encode_bt_u8(comp)

    cov_c13 = float((out[4] != MISS_U8).mean() * 100.0)
    elapsed = time.monotonic() - t0
    if cov_c13 > 0.0:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp.npy")
            np.save(tmp, out)
            tmp.replace(cache_path)
            _prune_cache(cache_dir, keep_cycles)
        except OSError as exc:
            LOG.debug("GOES-v2 cache write skipped: %s", exc)
        LOG.info("GOES-v2 live %sZ loaded in %.2fs (C13 cov=%.1f%%)", stamp, elapsed, cov_c13)
    else:
        LOG.warning("GOES-v2 live %sZ unavailable after %.2fs (falling back to sat_mask=0)", stamp, elapsed)
    return out


def fetch_live_goes_ctx(cycle_dt: datetime, **kwargs) -> np.ndarray:
    """Return normalized float32 (1, 7, 240, 384) context channels for `NeuralAtmosV2Core`."""
    return decode_goes_ctx(fetch_live_goes_u8(cycle_dt, **kwargs)[None])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-live", action="store_true")
    ap.add_argument("--hour-utc", type=str, default=None, help="ISO YYYYMMDDHH UTC hour")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = ap.parse_args()
    if args.hour_utc:
        dt = datetime.strptime(args.hour_utc, "%Y%m%d%H").replace(tzinfo=UTC)
    else:
        dt = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    arr = fetch_live_goes_u8(dt, cache_dir=args.cache_dir)
    ctx = decode_goes_ctx(arr[None])[0]
    covs = {b: round(float((arr[i] != MISS_U8).mean() * 100.0), 1) for i, b in enumerate(BANDS)}
    print(f"GOES-v2 {dt.strftime('%Y%m%d%H')}Z shape={arr.shape} ctx={ctx.shape} cov%={covs}")
    assert np.isfinite(ctx).all()


if __name__ == "__main__":
    main()
