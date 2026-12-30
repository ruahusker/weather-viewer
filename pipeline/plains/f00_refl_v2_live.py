"""Live causal 100% observation-only NEXRAD F00 composite reader for NeuralAtmos-v3.

Fetches the latest Iowa Environmental Mesonet (IEM) CONUS NEXRAD `n0q` composite
(`n0q_YYYYMMDDHHMM.png` + `.wld`, strictly causal `<= cycle_dt`, trying 0, 5, 10 min
back) and projects it onto the exact `21 km (384x240)` grid matching
`scripts/build_f00_refl_v2_archive.py`:
  - ch 0: reflectivity (`0` = clear/missing, `1..255` => `5.0..75.0 dBZ`)
  - ch 1: radar domain mask (`255` = inside valid CONUS n0q footprint, `0` = outside)

Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import io
import logging
import time
from datetime import UTC, datetime, timedelta

import numpy as np
import requests
from PIL import Image

LOG = logging.getLogger(__name__)

NX_V2 = 384
NY_V2 = 240
DX_KM_V2 = 21.0
DY_KM_V2 = 21.0
LON0_V2 = -110.0
LAT0_V2 = 44.0

DBZ_MIN = 5.0
DBZ_MAX = 75.0
DBZ_STEP = (DBZ_MAX - DBZ_MIN) / 254.0

DEFAULT_WLD = (0.005, -0.005, -126.0, 50.0)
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


def project_n0q_to_v2(png_bytes: bytes, wld: tuple[float, float, float, float]) -> np.ndarray:
    """Decode indexed IEM n0q PNG and area-average onto 21 km `(2, 240, 384)` uint8."""
    with Image.open(io.BytesIO(png_bytes)) as im:
        arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[..., 0]
    h_img, w_img = arr.shape
    dx, dy, lon_ul, lat_ul = wld

    col = np.rint((_SAMPLE_LON - lon_ul) / dx).astype(np.int64)
    row = np.rint((_SAMPLE_LAT - lat_ul) / dy).astype(np.int64)
    in_bounds = (col >= 0) & (col < w_img) & (row >= 0) & (row < h_img)

    col_c = np.clip(col, 0, w_img - 1)
    row_c = np.clip(row, 0, h_img - 1)
    raw = np.where(in_bounds, arr[row_c, col_c], 0).astype(np.float32)

    dbz_s = np.where((raw > 0.0) & (raw < 256.0), (raw - 66.0) * 0.5, 0.0)
    dbz_s = np.where(dbz_s >= DBZ_MIN, np.clip(dbz_s, DBZ_MIN, DBZ_MAX), 0.0)

    n_in = in_bounds.sum(axis=-1)
    domain_mask = n_in >= 13
    mean_dbz = np.where(
        n_in > 0,
        (dbz_s * in_bounds).sum(axis=-1) / np.maximum(n_in, 1),
        0.0,
    ).astype(np.float32)

    out = np.zeros((2, NY_V2, NX_V2), dtype=np.uint8)
    out[0] = encode_dbz_u8(np.where(domain_mask, mean_dbz, np.nan))
    out[1] = np.where(domain_mask, np.uint8(255), np.uint8(0))
    return out


def fetch_live_f00_refl_u8(
    cycle_dt: datetime,
    timeout_s: float = 12.0,
) -> tuple[np.ndarray | None, dict]:
    """Fetch strictly causal IEM NEXRAD F00 composite (`<= cycle_dt`) for `NeuralAtmos-v3`."""
    t0 = time.monotonic()
    deadline = t0 + max(2.0, float(timeout_s))
    if cycle_dt.tzinfo is None:
        cycle_dt = cycle_dt.replace(tzinfo=UTC)
    else:
        cycle_dt = cycle_dt.astimezone(UTC)
    base_dt = cycle_dt.replace(second=0, microsecond=0)
    # Round down to nearest 5-minute composite mark
    base_dt = base_dt - timedelta(minutes=base_dt.minute % 5)

    try:
        with requests.Session() as session:
            for back_min in (0, 5, 10):
                rem = deadline - time.monotonic()
                if rem <= 0.5:
                    break
                dt = base_dt - timedelta(minutes=back_min)
                conn_t = min(4.0, rem * 0.4)
                read_t = min(10.0, rem)
                try:
                    r = session.get(_iem_url(dt, "png"), timeout=(conn_t, read_t))
                    if r.status_code != 200 or len(r.content) < 1000:
                        continue
                    wld = DEFAULT_WLD
                    rem_w = deadline - time.monotonic()
                    if rem_w > 1.0:
                        try:
                            rw = session.get(_iem_url(dt, "wld"), timeout=(min(2.5, rem_w * 0.5), min(4.0, rem_w)))
                            if rw.status_code == 200:
                                vals = [float(x) for x in rw.text.strip().splitlines()[:6]]
                                if len(vals) == 6 and vals[0] > 0 and vals[3] < 0:
                                    wld = (vals[0], vals[3], vals[4], vals[5])
                        except (requests.RequestException, ValueError):
                            pass
                    arr = project_n0q_to_v2(r.content, wld)
                    dom_pct = float((arr[1] != 0).mean() * 100.0)
                    echo_pct = float((arr[0] != 0).mean() * 100.0)
                    if dom_pct < 5.0:
                        continue
                    return arr, {
                        "live": True,
                        "source": "iem_n0q",
                        "obs_time": dt.isoformat(),
                        "age_min": round((cycle_dt - dt).total_seconds() / 60.0, 1),
                        "domain_pct": round(dom_pct, 2),
                        "echo_pct": round(echo_pct, 2),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    }
                except (requests.RequestException, ValueError, OSError) as exc:
                    LOG.debug("Live n0q %s skipped: %s", dt.isoformat(), exc)
                    continue
    except Exception as exc:
        LOG.warning("Live F00 NEXRAD unavailable: %s", exc)
        return None, {"live": False, "error": str(exc), "elapsed_s": round(time.monotonic() - t0, 2)}

    return None, {"live": False, "error": "no_causal_n0q_found", "elapsed_s": round(time.monotonic() - t0, 2)}


__all__ = [
    "DBZ_MAX",
    "DBZ_MIN",
    "DBZ_STEP",
    "NX_V2",
    "NY_V2",
    "decode_dbz_u8",
    "encode_dbz_u8",
    "fetch_live_f00_refl_u8",
    "grid_v2_latlon",
    "project_n0q_to_v2",
]
