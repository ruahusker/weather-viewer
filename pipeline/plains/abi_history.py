"""Stratified archive of GOES-East window-channel brightness temperatures.

Retain one measured channel only. The scene is a training input or label at
the first whole hour following the end of the scan. Never substitute a scene
from the other side of the time boundary.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests

from .archive import AGENT, ROOT
from .coverage import NATIONAL
from .domain import grid, mask
from .sensors import PAD, brightness

LOG = logging.getLogger(__name__)
FILES = ROOT / "ir_archive"
DAY0 = date(2020, 4, 1)
SWITCH = datetime(2025, 4, 7, 15, tzinfo=UTC)


def times(start: date, end: date) -> list[datetime]:
    """Choose two national or four regional issue hours per day without conditioning on any weather."""
    result = []
    for i in range((end - start).days):
        day = start + timedelta(days=i)
        h = np.random.default_rng(day.toordinal()).integers(0, 6)
        result += [
            datetime(day.year, day.month, day.day, j, tzinfo=UTC)
            for j in (range(h + 6 * (day.toordinal() % 2), 24, 12) if NATIONAL else range(h, 24, 6))
        ]
    np.random.default_rng(6481).shuffle(result)
    return result


def fetch(session: requests.Session, url: str, params: dict | None = None) -> bytes:
    r = session.get(url, params=params, headers=AGENT, timeout=(10, 45))
    r.raise_for_status()
    return r.content


def image(
    session: requests.Session, when: datetime, coords: tuple, band: str = "13",
    *, minimum_coverage: float = 0.95,
) -> tuple[str, datetime, np.ndarray] | None:
    """Return the latest channel with complete scan coverage at or before the requested time."""
    from netCDF4 import Dataset

    if band not in ("09", "13"):
        raise ValueError("Only measured ABI IR channels allowed")
    if not 0 < minimum_coverage <= 1:
        raise ValueError("Invalid ABI coverage requirement")

    t = when - timedelta(minutes=1)
    number = 19 if t >= SWITCH else 16
    url = f"https://noaa-goes{number}.s3.amazonaws.com/"
    prefix = f"ABI-L2-CMIPC/{t:%Y/%j/%H}/OR_ABI-L2-CMIPC-M6C{band}_"
    listing = ElementTree.fromstring(fetch(session, url, {"list-type": 2, "prefix": prefix}))
    keys = [i.text for i in listing.findall(".//{*}Key") if i.text.startswith(prefix)]
    for key in sorted(keys, reverse=True):
        match = re.search(r"_e(\d{13})", key)
        if not match:
            continue
        end = datetime.strptime(match[1], "%Y%j%H%M%S").replace(tzinfo=UTC)
        if not 0 <= (when - end).total_seconds() < 1200:
            continue
        with Dataset("abi.nc", mode="r", memory=fetch(session, url + key)) as ds:
            stamp = datetime.fromisoformat(ds.time_coverage_end)
            if (
                ds.platform_ID != f"G{number}"
                or not 0 <= (when - stamp).total_seconds() < 1200
                or ds["CMI"].units != "K"
            ):
                raise ValueError("Invalid sensor, timestamp, or units")
            field = brightness(ds, *coords, (band,))[0]
        # The padded Albers rectangle reaches outside the fixed ABI sector.
        # Require a complete scan over the forecast area, leaving gaps missing.
        check = field
        if NATIONAL and field.ndim == 2:
            target = np.pad(mask(), PAD)
            if target.shape != field.shape:
                target = target[::2, ::2]
            if target.shape != field.shape:
                raise ValueError("Unexpected ABI sampling geometry")
            check = field[target]
        if np.isfinite(check).mean() < minimum_coverage:
            continue
        return key, stamp, field
    return None


def sample(session: requests.Session, when: datetime, coords: tuple, path: Path) -> bool:
    result = image(session, when, coords)
    if result is not None:
        key, stamp, field = result
        # Half resolution (approximately 6 km). Reserve -128 for missing.
        ir = np.where(np.isfinite(field), np.rint(field).clip(-127, 90), -128).astype(np.int8)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.savez_compressed(out, key=key, nominal=int(when.timestamp()), end=stamp.isoformat(), ir=ir)
        tmp.replace(path)
        LOG.info("Stored %s %s", path.name, key)
        return True
    LOG.info("Missing scene %s", when)
    return False


def collect(start: date, end: date, interval: float) -> None:
    FILES.mkdir(parents=True, exist_ok=True)
    coords = tuple(field[::2, ::2] for field in grid(PAD))
    with requests.Session() as session:
        errors = 0
        for when in times(start, end):
            path = FILES / when.strftime("%Y%m%d%H.npz")
            if path.exists():
                continue
            began = time.monotonic()
            try:
                sample(session, when, coords, path)
                errors = 0
            except (
                requests.RequestException,
                KeyError,
                ValueError,
                OSError,
                RuntimeError,
                ElementTree.ParseError,
            ) as exc:
                LOG.warning("%s: %.200s", when, exc)
                errors += 1
                if errors >= 5:
                    raise
                time.sleep(5 * 2**errors)
            time.sleep(max(0.0, interval - (time.monotonic() - began)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=date.fromisoformat, default=DAY0)
    ap.add_argument("--end", type=date.fromisoformat, default=datetime.now(UTC).date())
    ap.add_argument("--interval", type=float, default=3.25)
    args = ap.parse_args()
    collect(args.start, args.end, args.interval)
