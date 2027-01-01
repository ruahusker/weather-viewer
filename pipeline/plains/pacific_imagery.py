"""Issue-time GOES West thermal measurements on the FART 3 km Albers grid.

The upstream halo is private. Only the instrument's geolocation, channel
brightness temperature and detector quality flags are used. Both end and
production timestamp must precede the launch. No retrieved precipitation,
motion products, atmospheric profiles, composite analyses or basemap data.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import requests
from pyproj import Proj, Transformer

LOG = logging.getLogger(__name__)
NORTH, WEST = -192, -416
HEIGHT, WIDTH = 1152, 896
X0, Y0, STEP = -2820000.0, 3336000.0, 3000.0
SENSOR_ORDER = (13, 10, 8, 15, 13, 10)
OFFSETS = (0, 0, 0, 0, 30, 30)
SWITCH = datetime(2023, 1, 4, 16, tzinfo=UTC)
STAMP = re.compile(r"_e([0-9]{14})_c([0-9]{14})\.nc$")
LOCAL = threading.local()
CODES = (190.0, 0.55)


@lru_cache(maxsize=1)
def coordinates() -> tuple[np.ndarray, np.ndarray]:
    """Preserve the exact national cell centers, including the upstream halo."""
    x = X0 + STEP * (np.arange(WIDTH) + 0.5 + WEST)
    y = Y0 - STEP * (np.arange(HEIGHT) + 0.5 + NORTH)
    return Transformer.from_crs(5070, 4326, always_xy=True).transform(
        *np.meshgrid(x, y)
    )


@lru_cache(maxsize=4)
def projection(
    h: float,
    lon0: float,
    a: float,
    b: float,
    sweep: str,
    x0: float,
    y0: float,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, np.ndarray]:
    pj = Proj(proj="geos", lon_0=lon0, h=h, a=a, b=b, sweep=sweep)
    x, y = pj(*coordinates())
    return ((x / h - x0) / dx).astype(np.float32), ((y / h - y0) / dy).astype(
        np.float32
    )


def times(key: str) -> tuple[datetime, datetime]:
    match = STAMP.search(key)
    if not match:
        raise ValueError("Missing measured scan times")
    return tuple(
        datetime.strptime(s, "%Y%j%H%M%S%f").replace(tzinfo=UTC) for s in match.groups()
    )


def causal_key(keys: list[str], issue: datetime, band: int, lag: int) -> str:
    """Take the newest complete, produced scan, no more than 12 minutes old."""
    cutoff = issue - timedelta(minutes=lag)
    valid = []
    for k in keys:
        if f"C{band:02}_G" not in k or not k.startswith("ABI-L2-CMIPC/"):
            continue
        end, produced = times(k)
        if cutoff - timedelta(minutes=12) <= end <= cutoff and end <= produced <= issue:
            valid.append((end, k))
    if not valid:
        raise ValueError(f"No causal C{band} lag {lag}")
    return max(valid)[1]


def decode(content: bytes, band: int) -> np.ndarray:
    """Serial netCDF reads. Remap quality-weighted temperatures onto 3 km cells."""
    import netCDF4

    with netCDF4.Dataset("scan.nc", mode="r", memory=content) as ds:
        p = ds.variables["goes_imager_projection"]
        x, y = [ds.variables[k][:].astype(float) for k in ("x", "y")]
        if int(ds.variables["band_id"][0]) != band or ds.variables["CMI"].units != "K":
            raise ValueError("Unexpected channel or units")
        if not -139 < float(p.longitude_of_projection_origin) < -135:
            raise ValueError("Not GOES West")
        mx, my = projection(
            float(p.perspective_point_height),
            float(p.longitude_of_projection_origin),
            float(p.semi_major_axis),
            float(p.semi_minor_axis),
            str(p.sweep_angle_axis),
            float(x[0]),
            float(y[0]),
            float((x[-1] - x[0]) / (len(x) - 1)),
            float((y[-1] - y[0]) / (len(y) - 1)),
        )
        area = np.s_[
            max(0, int(my.min()) - 1) : int(my.max()) + 3,
            max(0, int(mx.min()) - 1) : int(mx.max()) + 3,
        ]
        k = np.ma.filled(ds.variables["CMI"][area], np.nan).astype(np.float32)
        q = np.ma.filled(ds.variables["DQF"][area], 255)
    valid = np.isfinite(k) & (k > 160) & (k < 350) & (q <= 1)

    def project(field: np.ndarray) -> np.ndarray:
        return cv2.remap(
            field,
            mx - area[1].start,
            my - area[0].start,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

    weight = project(valid.astype(np.float32))
    degrees = project(np.where(valid, k, 0.0)) / np.maximum(weight, 0.01)
    quantized = np.rint((degrees - CODES[0]) / CODES[1]) + 1
    return np.where(weight > 0.75, quantized.clip(1, 255), 0).astype(np.uint8)


def request(url: str, params: dict | None = None, timeout: float = 22.0) -> bytes:
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    r = LOCAL.session.get(url, params=params, timeout=(5, timeout))
    r.raise_for_status()
    return r.content


def channels(
    issue: datetime,
    bands: tuple[int, ...],
    lags: tuple[int, ...],
    pool: ThreadPoolExecutor,
    *,
    retries: int = 1,
) -> dict:
    """One complete, past sensor packet, selected entirely by receipt clock."""
    if issue.tzinfo != UTC or issue.minute or issue.second or issue.microsecond:
        raise ValueError("Expected whole UTC hour")
    dt = issue - timedelta(hours=1)
    sat = 17 if dt < SWITCH else 18
    url = f"https://noaa-goes{sat}.s3.amazonaws.com/"
    prefix = f"ABI-L2-CMIPC/{dt.year}/{dt.timetuple().tm_yday:03d}/{dt.hour:02d}/"
    root = ElementTree.fromstring(request(url, {"list-type": 2, "prefix": prefix}))
    if root.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete GOES inventory")
    keys = [
        entry.text
        for entry in root.findall(".//{*}Key")
        if entry.text and entry.text.startswith(prefix)
    ]
    picked = [causal_key(keys, issue, b, l) for b, l in zip(bands, lags, strict=True)]

    def grab(key: str) -> bytes:
        for n in range(retries + 1):
            try:
                return request(url + key)
            except requests.RequestException:
                if n >= retries:
                    raise
                time.sleep(1 + n)
        raise AssertionError

    data = np.stack(
        [decode(raw, b) for raw, b in zip(pool.map(grab, picked), bands, strict=True)]
    )
    # A failed band should not silently masquerade as a cold cyclone.
    if (data[:, 220:1010, 410:735] > 0).mean((1, 2)).min() < 0.8:
        raise ValueError("Insufficient direct brightness coverage")
    stamps = np.array([[t.timestamp() for t in times(key)] for key in picked])
    return {
        "hours": int(issue.timestamp() // 3600),
        "data": data,
        "keys": picked,
        "clocks": stamps,
    }


def fetch(issue: datetime, pool: ThreadPoolExecutor, *, retries: int = 1) -> dict:
    return channels(issue, SENSOR_ORDER, OFFSETS, pool, retries=retries)


def archive(folder: Path, issue: datetime, pool: ThreadPoolExecutor) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{issue:%Y%m%d%H}.npz"
    if not dest.is_file():
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **fetch(issue, pool))
        tmp.replace(dest)
    return dest
