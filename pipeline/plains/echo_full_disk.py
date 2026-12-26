"""Fill gaps in the ABI CONUS sector with measurements from the same satellite.

Only infrared brightness temperatures pass to the forecast. Require two paired
scans completed before the issue, including the file creation time. A short
download budget keeps the additional observations optional.
"""

from __future__ import annotations

import logging
import re
import time
from datetime import UTC, datetime, timedelta
from xml.etree import ElementTree

import cv2
import numpy as np
import requests

from .archive import AGENT
from .domain import grid, mask
from .sensors import PAD, brightness

LOG = logging.getLogger(__name__)
HOST = "https://noaa-goes19.s3.amazonaws.com/"
BANDS = ("13", "09")
KEY = re.compile(
    r"ABI-L2-CMIPF/\d{4}/\d{3}/\d{2}/OR_ABI-L2-CMIPF-M6C(13|09)_G19_"
    r"s(\d{14})_e(\d{14})_c(\d{14})\.nc"
)


def instant(value: str) -> datetime:
    return datetime.strptime(value, "%Y%j%H%M%S%f").replace(tzinfo=UTC)


def select(keys: list[str], now: datetime) -> list[tuple[str, str]]:
    """Choose both channels from one scan, twice, twenty minutes apart."""
    paired = {}
    for key in keys:
        match = KEY.fullmatch(key)
        if not match:
            continue
        channel, a, b, c = match.groups()
        start, end, creation = map(instant, (a, b, c))
        if not start < end <= creation <= now or (now - end).total_seconds() >= 2400:
            continue
        paired.setdefault(start, {})[channel] = (key, end)
    ready = [t for t in sorted(paired) if set(paired[t]) == set(BANDS)]
    for latest in reversed(ready):
        for previous in reversed(ready):
            if abs((latest - previous).total_seconds() - 1200) > 15:
                continue
            if all(
                0 <= (now - timedelta(seconds=lag) - paired[t][k][1]).total_seconds() < 1200
                for t, lag in ((latest, 0), (previous, 1200))
                for k in BANDS
            ):
                return [tuple(paired[t][k][0] for k in BANDS) for t in (previous, latest)]
    return []


def fetch(session: requests.Session, deadline: float, key: str = "", **params: object) -> bytes:
    if time.monotonic() >= deadline:
        raise TimeoutError("Full disk observation budget reached")
    data = bytearray()
    with session.get(
        HOST + key, params=params, headers=AGENT, timeout=(4, 7), stream=True
    ) as response:
        response.raise_for_status()
        for part in response.iter_content(262144):
            if time.monotonic() >= deadline or len(data) + len(part) > 64 * 1024**2:
                raise TimeoutError("Full disk observation budget reached")
            data.extend(part)
    return bytes(data)


def collect(
    now: datetime, budget: float = 24.0, *, include_pacific: bool = False
) -> tuple[np.ndarray, dict] | None:
    """Retrieve four quality-checked channels from NOAA or leave the sector unchanged."""
    from netCDF4 import Dataset

    if (
        now.tzinfo is None
        or now.utcoffset() != timedelta(0)
        or any((now.minute, now.second, now.microsecond))
    ):
        raise ValueError("A whole UTC issue hour is required")
    deadline = time.monotonic() + budget
    t = now - timedelta(hours=1)
    try:
        with requests.Session() as session:
            prefix = f"ABI-L2-CMIPF/{t:%Y/%j/%H}/OR_ABI-L2-CMIPF-M6C"
            listing = ElementTree.fromstring(
                fetch(session, deadline, **{"list-type": 2, "prefix": prefix})
            )
            keys = select([s.text for s in listing.findall(".//{*}Key") if s.text], now)
            if not keys:
                LOG.warning("No eligible full disk scan pair at %s", now)
                return None
            coords = grid(PAD)
            west = 0
            if include_pacific:
                from .echo_pacific import strip_coordinates

                strip = strip_coordinates()
                west = strip[0].shape[1]
                # Project the existing four files once. Preserve the original
                # coordinates and use the same scan, time checks and ABI QC.
                coords = tuple(np.hstack(pair) for pair in zip(strip, coords, strict=True))
                del strip
            frames, ends = [], []
            for pair, cutoff in zip(keys, (now - timedelta(minutes=20), now), strict=True):
                for key, band in zip(pair, BANDS, strict=True):
                    body = fetch(session, deadline, key)
                    with Dataset("full.nc", "r", memory=body) as ds:
                        end = datetime.fromisoformat(ds.time_coverage_end)
                        header = instant(KEY.fullmatch(key)[3])
                        if (
                            ds.platform_ID != "G19"
                            or not 0 <= (cutoff - end).total_seconds() < 1200
                            or abs((end - header).total_seconds()) > 1
                        ):
                            raise ValueError("Incorrect full disk channel or timestamp")
                        frames.append(brightness(ds, *coords, (band,))[0])
                        ends.append(end)
                    del body
            scans = np.stack(frames).reshape(2, 2, *coords[0].shape)
            del frames
            measured = np.isfinite(scans).all(axis=(0, 1))
            cover = measured[:, west:][np.pad(mask(), PAD)].mean()
            if cover < 0.95 or abs((ends[2] - ends[0]).total_seconds() - 1200) > 15:
                raise ValueError("Incomplete full disk pair")
            metadata = {
                "files": [key.split("/")[-1] for pair in keys for key in pair],
                "ends": [e.isoformat() for e in ends],
                "coverage": round(float(cover), 5),
            }
            if west:
                metadata["pacific_columns"] = west
                metadata["pacific_coverage"] = round(float(measured[:, :west].mean()), 5)
            return scans, metadata
    except (
        requests.RequestException,
        ElementTree.ParseError,
        OSError,
        RuntimeError,
        ValueError,
        AttributeError,
        KeyError,
        TypeError,
    ) as exc:
        LOG.warning("Optional full disk observations unavailable: %.160s", exc)
        return None


def merge(local: np.ndarray, wide: np.ndarray) -> np.ndarray:
    """Retain local measurements in the interior. Blend within 90 km of a sector edge."""
    if local.shape != wide.shape or local.ndim != 4 or local.shape[:2] != (2, 2):
        raise ValueError("Inconsistent satellite pair")
    valid = np.isfinite(local).all((0, 1))
    width = cv2.distanceTransform(valid.astype("u1"), cv2.DIST_L2, 5)
    weight = (width / 30).clip(0, 1)
    weight = weight * weight * (3 - 2 * weight)
    return np.where(
        np.isfinite(wide),
        np.where(np.isfinite(local), local * weight + wide * (1 - weight), wide),
        local,
    )
