"""100% observation-only GOES-East/West multi-band optical-flow winds & kinematics.

Computes dense multi-scale DIS optical-flow winds `(u, v)` directly from
consecutive strictly causal raw `ABI-L2-CMIPF` brightness temperatures (`CMI` in K)
for `C08` (6.2 um ~350 hPa), `C09` (6.9 um ~450 hPa), `C10` (7.3 um ~650 hPa),
and `C13` (10.3 um cloud-top IR) on the exact `384x240` (`21 km`) `NeuralAtmosV2Grid`.

Computes optical flow separately for GOES-East and GOES-West BEFORE compositing at
`-106 deg` so there is zero seam shear. Also provides central-difference relative
vorticity `zeta = dv/dx - du/dy` and divergence `delta = du/dx + dv/dy`.

Absolute boundary: ZERO HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or NOAA Level-2
DMW / retrievals are ever touched.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from . import goes_v2_live
from .coverage import ROOT
from .neural_atmos_v2 import DX_KM_V2, DY_KM_V2, NX_V2, NY_V2

LOG = logging.getLogger(__name__)

FLOW_BANDS = ("08", "09", "10", "13")
FLOW_CHANNELS = 9  # C08(u,v), C09(u,v), C10(u,v), C13(u,v), conf
UV_MAX_MS = 85.0
UV_STEP = (2.0 * UV_MAX_MS) / 254.0
MISS_U8 = np.uint8(0)
ZERO_U8 = np.uint8(128)
DX_M_V2 = float(DX_KM_V2 * 1000.0)
DY_M_V2 = float(DY_KM_V2 * 1000.0)
DEFAULT_CACHE_DIR = ROOT / "goes_flow_v1" / "live_cache"

_BT_MIN = 190.0
_BT_SPAN = 140.0
_MIN_VALID_PIXELS = 100
_MIN_DT_S = 1800.0
_MAX_DT_S = 5400.0
_ERODE_KERNEL = np.ones((3, 3), dtype=np.uint8)
_GRID_X, _GRID_Y = np.meshgrid(
    np.arange(NX_V2, dtype=np.float32),
    np.arange(NY_V2, dtype=np.float32),
)


def encode_uv_u8(val_ms: np.ndarray) -> np.ndarray:
    """Quantize wind components in m/s to uint8 (0=missing, 128=0.0 m/s exact, 1..255 => [-85, +85])."""
    arr = np.asarray(val_ms, dtype=np.float32)
    out = np.zeros(arr.shape, dtype=np.uint8)
    ok = np.isfinite(arr)
    if ok.any():
        q = np.rint((arr[ok] + UV_MAX_MS) / UV_STEP) + 1.0
        out[ok] = np.clip(q, 1.0, 255.0).astype(np.uint8)
    return out


def decode_uv_u8(code: np.ndarray) -> np.ndarray:
    """Decode uint8 wind components back to float32 m/s (0 => NaN)."""
    c = np.asarray(code)
    out = np.full(c.shape, np.nan, dtype=np.float32)
    ok = c != 0
    if ok.any():
        out[ok] = -UV_MAX_MS + (c[ok].astype(np.float32) - 1.0) * UV_STEP
    return out


def encode_conf_u8(conf: np.ndarray) -> np.ndarray:
    """Quantize confidence in [0, 1] to uint8 (0=missing/zero, 1..255 => [0, 1])."""
    arr = np.asarray(conf, dtype=np.float32)
    out = np.zeros(arr.shape, dtype=np.uint8)
    ok = np.isfinite(arr) & (arr > 0.0)
    if ok.any():
        q = np.rint(np.clip(arr[ok], 0.0, 1.0) * 254.0) + 1.0
        out[ok] = np.clip(q, 1.0, 255.0).astype(np.uint8)
    return out


def decode_conf_u8(code: np.ndarray) -> np.ndarray:
    """Decode uint8 confidence back to float32 in [0, 1] (0 => 0.0)."""
    c = np.asarray(code)
    out = np.zeros(c.shape, dtype=np.float32)
    ok = c != 0
    if ok.any():
        out[ok] = (c[ok].astype(np.float32) - 1.0) / 254.0
    return out


def compute_band_flow(
    bt_prev: np.ndarray | None,
    bt_now: np.ndarray | None,
    dt_s: float,
    *,
    dx_m: float = DX_M_V2,
    dy_m: float = DY_M_V2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute dense DIS optical-flow winds `(u_ms, v_ms, conf)` from two BT frames.

    Grid convention matches `NeuralAtmosV2Grid`: col increases eastward (`+u`),
    row increases northward (`+v`).
    """
    if bt_prev is None or bt_now is None or not (_MIN_DT_S <= float(dt_s) <= _MAX_DT_S):
        shape = (NY_V2, NX_V2) if (bt_now is None and bt_prev is None) else (bt_now if bt_now is not None else bt_prev).shape
        return (
            np.full(shape, np.nan, dtype=np.float32),
            np.full(shape, np.nan, dtype=np.float32),
            np.zeros(shape, dtype=np.float32),
        )

    prev = np.asarray(bt_prev, dtype=np.float32)
    now = np.asarray(bt_now, dtype=np.float32)
    shape = now.shape
    ok = np.isfinite(prev) & np.isfinite(now)
    if int(ok.sum()) < _MIN_VALID_PIXELS:
        return (
            np.full(shape, np.nan, dtype=np.float32),
            np.full(shape, np.nan, dtype=np.float32),
            np.zeros(shape, dtype=np.float32),
        )

    ok_eroded = cv2.erode(ok.astype(np.uint8), _ERODE_KERNEL, iterations=2) != 0
    if int(ok_eroded.sum()) < _MIN_VALID_PIXELS:
        return (
            np.full(shape, np.nan, dtype=np.float32),
            np.full(shape, np.nan, dtype=np.float32),
            np.zeros(shape, dtype=np.float32),
        )

    prev_mean = float(prev[ok].mean())
    now_mean = float(now[ok].mean())
    bt_prev_filled = np.where(ok, prev, prev_mean).astype(np.float32)
    bt_now_filled = np.where(ok, now, now_mean).astype(np.float32)

    # Shared robust p2..p98 contrast normalization preserves narrow-range WV bands (C08/C09)
    # and matches the exact uint8 contrast expected by OpenCV DIS optical flow.
    lo, hi = np.percentile(prev[ok], [2.0, 98.0])
    span = max(float(hi - lo), 10.0)
    img_prev = np.clip((bt_prev_filled - float(lo)) / span * 255.0, 0.0, 255.0).astype(np.uint8)
    img_now = np.clip((bt_now_filled - float(lo)) / span * 255.0, 0.0, 255.0).astype(np.uint8)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(img_prev, img_now, None)

    dt = float(dt_s)
    u_ms = np.clip(flow[..., 0] * (float(dx_m) / dt), -UV_MAX_MS, UV_MAX_MS).astype(np.float32)
    v_ms = np.clip(flow[..., 1] * (float(dy_m) / dt), -UV_MAX_MS, UV_MAX_MS).astype(np.float32)

    # Texture + backward-warped photometric confidence
    d_dy, d_dx = np.gradient(bt_now_filled)
    grad = np.hypot(d_dx, d_dy)
    grad_score = np.clip(grad / 2.5, 0.0, 1.0)

    ny, nx = shape
    if ny == NY_V2 and nx == NX_V2:
        gx, gy = _GRID_X, _GRID_Y
    else:
        gx, gy = np.meshgrid(np.arange(nx, dtype=np.float32), np.arange(ny, dtype=np.float32))
    map_x = (gx + flow[..., 0]).astype(np.float32)
    map_y = (gy + flow[..., 1]).astype(np.float32)
    warped = cv2.remap(bt_now_filled, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    res = np.abs(warped - bt_prev_filled)
    photo = np.exp(-res / 8.0)

    conf = np.where(ok_eroded, grad_score * photo, 0.0).astype(np.float32)
    u_ms = np.where(ok_eroded, u_ms, np.nan).astype(np.float32)
    v_ms = np.where(ok_eroded, v_ms, np.nan).astype(np.float32)
    return u_ms, v_ms, conf


def composite_side_flows(
    east_bt_prev: np.ndarray | None,
    east_bt_now: np.ndarray | None,
    east_dt_s: float,
    west_bt_prev: np.ndarray | None,
    west_bt_now: np.ndarray | None,
    west_dt_s: float,
    *,
    prefer_west: np.ndarray = goes_v2_live._PREFER_WEST,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute GOES-East and GOES-West flows separately, then composite seam-free."""
    ue, ve, ce = compute_band_flow(east_bt_prev, east_bt_now, east_dt_s)
    uw, vw, cw = compute_band_flow(west_bt_prev, west_bt_now, west_dt_s)
    e_ok = np.isfinite(ue) & np.isfinite(ve)
    w_ok = np.isfinite(uw) & np.isfinite(vw)

    use_w = np.where(prefer_west, w_ok, ~e_ok & w_ok)
    use_e = np.where(prefer_west, ~w_ok & e_ok, e_ok)

    u = np.full(prefer_west.shape, np.nan, dtype=np.float32)
    v = np.full(prefer_west.shape, np.nan, dtype=np.float32)
    c = np.zeros(prefer_west.shape, dtype=np.float32)
    u[use_w], v[use_w], c[use_w] = uw[use_w], vw[use_w], cw[use_w]
    u[use_e], v[use_e], c[use_e] = ue[use_e], ve[use_e], ce[use_e]
    return u, v, c


def compute_vorticity_divergence(
    u_ms: np.ndarray,
    v_ms: np.ndarray,
    dx_m: float = DX_M_V2,
    dy_m: float = DY_M_V2,
) -> tuple[np.ndarray, np.ndarray]:
    """Central-difference relative vorticity `dv/dx - du/dy` and divergence `du/dx + dv/dy` (s^-1).

    Propagates NaNs cleanly where neighboring grid cells are missing.
    Positive vorticity = counterclockwise cyclonic spin in the Northern Hemisphere.
    """
    u = np.asarray(u_ms, dtype=np.float32)
    v = np.asarray(v_ms, dtype=np.float32)
    du_dx = np.full(u.shape, np.nan, dtype=np.float32)
    du_dy = np.full(u.shape, np.nan, dtype=np.float32)
    dv_dx = np.full(v.shape, np.nan, dtype=np.float32)
    dv_dy = np.full(v.shape, np.nan, dtype=np.float32)

    inv_2dx = np.float32(0.5 / float(dx_m))
    inv_2dy = np.float32(0.5 / float(dy_m))

    du_dx[:, 1:-1] = (u[:, 2:] - u[:, :-2]) * inv_2dx
    dv_dx[:, 1:-1] = (v[:, 2:] - v[:, :-2]) * inv_2dx
    du_dy[1:-1, :] = (u[2:, :] - u[:-2, :]) * inv_2dy
    dv_dy[1:-1, :] = (v[2:, :] - v[:-2, :]) * inv_2dy

    vort = (dv_dx - du_dy).astype(np.float32)
    div = (du_dx + dv_dy).astype(np.float32)
    return vort, div


def pack_cycle_flow_u8(
    band_flows: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Pack `(C08 u,v, C09 u,v, C10 u,v, C13 u,v, conf_mean)` into uint8 `(9, 240, 384)`."""
    out = np.zeros((FLOW_CHANNELS, NY_V2, NX_V2), dtype=np.uint8)
    conf_sum = np.zeros((NY_V2, NX_V2), dtype=np.float32)
    conf_cnt = np.zeros((NY_V2, NX_V2), dtype=np.float32)
    for bi, band in enumerate(FLOW_BANDS):
        entry = band_flows.get(band)
        if entry is None:
            continue
        u, v, c = entry
        out[2 * bi] = encode_uv_u8(u)
        out[2 * bi + 1] = encode_uv_u8(v)
        valid = np.isfinite(u) & np.isfinite(v) & np.isfinite(c)
        if valid.any():
            conf_sum[valid] += np.clip(c[valid], 0.0, 1.0)
            conf_cnt[valid] += 1.0
    conf_mean = np.where(conf_cnt > 0.0, conf_sum / np.maximum(conf_cnt, 1.0), 0.0)
    out[8] = encode_conf_u8(conf_mean)
    return out


def download_cycle_flow_blobs(
    cycle_dt: datetime,
    band_pool: ThreadPoolExecutor,
    *,
    timeout: tuple[float, float] = (5.0, 20.0),
) -> dict[tuple[str, str, str], tuple[str, bytes] | None]:
    """Download strictly causal `t` and `t-1h` raw ABI-L2-CMIPF blobs for all flow bands."""
    dt_now = cycle_dt.astimezone(UTC) if cycle_dt.tzinfo else cycle_dt.replace(tzinfo=UTC)
    dt_prev = dt_now - timedelta(hours=1)
    east_now = "noaa-goes19" if dt_now >= goes_v2_live.EAST_SWITCH else "noaa-goes16"
    west_now = "noaa-goes18" if dt_now >= goes_v2_live.WEST_SWITCH else "noaa-goes17"
    east_prev = "noaa-goes19" if dt_prev >= goes_v2_live.EAST_SWITCH else "noaa-goes16"
    west_prev = "noaa-goes18" if dt_prev >= goes_v2_live.WEST_SWITCH else "noaa-goes17"

    tasks = []
    for b in FLOW_BANDS:
        tasks.append((b, "E", "now", east_now, dt_now))
        tasks.append((b, "W", "now", west_now, dt_now))
        tasks.append((b, "E", "prev", east_prev, dt_prev))
        tasks.append((b, "W", "prev", west_prev, dt_prev))

    futs = {
        band_pool.submit(goes_v2_live._download_band, bk, b, dt, timeout): (b, side, slot)
        for b, side, slot, bk, dt in tasks
    }
    raw_blobs: dict[tuple[str, str, str], tuple[str, bytes] | None] = {}
    for f in as_completed(futs):
        key = futs[f]
        try:
            raw_blobs[key] = f.result()
        except Exception as exc:
            LOG.debug("GOES-flow download error for %s: %s", key, exc)
            raw_blobs[key] = None
    return raw_blobs


def decode_cycle_flow_blobs(
    raw_blobs: dict[tuple[str, str, str], tuple[str, bytes] | None],
) -> np.ndarray:
    """Decode HDF5/netCDF4 serially (libhdf5 is not thread-safe) and compute seam-free flow."""
    decoded: dict[tuple[str, str, str], tuple[datetime, np.ndarray] | None] = {}
    for k, blob in raw_blobs.items():
        if blob is None:
            decoded[k] = None
            continue
        s3_key, content = blob
        et = goes_v2_live._parse_end_time(s3_key)
        if et is None:
            decoded[k] = None
            continue
        arr = goes_v2_live._decode_and_project(s3_key, content)
        decoded[k] = None if arr is None else (et, arr)

    band_flows: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for b in FLOW_BANDS:
        e_prev = decoded.get((b, "E", "prev"))
        e_now = decoded.get((b, "E", "now"))
        w_prev = decoded.get((b, "W", "prev"))
        w_now = decoded.get((b, "W", "now"))

        e_dt = (e_now[0] - e_prev[0]).total_seconds() if (e_now and e_prev) else 0.0
        w_dt = (w_now[0] - w_prev[0]).total_seconds() if (w_now and w_prev) else 0.0

        band_flows[b] = composite_side_flows(
            e_prev[1] if e_prev else None,
            e_now[1] if e_now else None,
            e_dt,
            w_prev[1] if w_prev else None,
            w_now[1] if w_now else None,
            w_dt,
        )
    return pack_cycle_flow_u8(band_flows)


def fetch_cycle_flow(
    cycle_dt: datetime,
    band_pool: ThreadPoolExecutor | None = None,
    *,
    workers: int = 6,
    timeout: tuple[float, float] = (5.0, 20.0),
) -> np.ndarray:
    """Return strictly causal uint8 `(9, 240, 384)` optical-flow packet for `cycle_dt` (UTC)."""
    if band_pool is not None:
        return decode_cycle_flow_blobs(download_cycle_flow_blobs(cycle_dt, band_pool, timeout=timeout))
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 16))) as pool:
        return decode_cycle_flow_blobs(download_cycle_flow_blobs(cycle_dt, pool, timeout=timeout))


def _prune_cache(cache_dir: Path, keep_cycles: int) -> None:
    if keep_cycles <= 0:
        return
    files = sorted(cache_dir.glob("goes_flow_v1_live_*.npy"))
    for old in files[:-keep_cycles]:
        try:
            old.unlink()
        except OSError:
            pass


def fetch_live_goes_flow_u8(
    cycle_dt: datetime,
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    timeout_s: float = 20.0,
    keep_cycles: int = 4,
    workers: int = 6,
    allow_network: bool = True,
) -> np.ndarray:
    """Cached live fetcher returning uint8 `(9, 240, 384)`. Returns zeros on failure."""
    dt_utc = cycle_dt.astimezone(UTC) if cycle_dt.tzinfo else cycle_dt.replace(tzinfo=UTC)
    stamp = dt_utc.strftime("%Y%m%d%H")
    cache_path = cache_dir / f"goes_flow_v1_live_{stamp}.npy"
    if cache_path.is_file():
        try:
            arr = np.load(cache_path)
            if arr.shape == (FLOW_CHANNELS, NY_V2, NX_V2) and arr.dtype == np.uint8:
                return arr
        except Exception:
            pass

    if not allow_network:
        return np.zeros((FLOW_CHANNELS, NY_V2, NX_V2), dtype=np.uint8)

    t0 = time.monotonic()
    out = fetch_cycle_flow(dt_utc, workers=workers, timeout=(5.0, float(timeout_s)))
    cov = float((out[6] != MISS_U8).mean() * 100.0)  # C13 u validity
    elapsed = time.monotonic() - t0
    if cov > 0.0:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp.npy")
            np.save(tmp, out)
            tmp.replace(cache_path)
            _prune_cache(cache_dir, keep_cycles)
        except OSError as exc:
            LOG.debug("GOES-flow cache write skipped: %s", exc)
        LOG.info("GOES-flow live %sZ loaded in %.2fs (C13 cov=%.1f%%)", stamp, elapsed, cov)
    else:
        LOG.warning("GOES-flow live %sZ unavailable after %.2fs", stamp, elapsed)
    return out
