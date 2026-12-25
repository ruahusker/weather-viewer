"""Collect launch-time ABI scans for forecasts independent of local radar.

Use the same date and lead schedule as the frozen radar cases. Only the
infrared window and midlevel water vapor channels at and before each issue
enter this archive. Keep missing parts of the expanded domain explicit.
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from functools import lru_cache, partial
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests

from . import abi_history
from .coverage import EXTENDED, ROOT
from .domain import grid
from .sensors import PAD
from .storm_dates import schedule

LOG = logging.getLogger(__name__)
STORE = ROOT / "storm_growth" / "abi-v1"
BANDS = ("13", "09")
OFFSETS = (0, 20)
MISSING = -128
# The GOES-East CONUS sector covers 92.9% of the expanded FART mask.
MIN_COVERAGE = 0.90


@lru_cache(maxsize=1)
def connection() -> requests.Session:
    return requests.Session()


def pack(values: np.ndarray) -> np.ndarray:
    """Use one-degree Celsius resolution and a separate missing code."""
    return np.where(np.isfinite(values), np.rint(values).clip(-127, 90), MISSING).astype(np.int8)


def check_times(issue: int, stamps: np.ndarray, keys: np.ndarray) -> None:
    """Disallow a post-issue scan or file, stale scans and channel swaps."""
    if stamps.shape != (4,) or keys.shape != (4,) or not np.isfinite(stamps).all():
        raise ValueError("Missing ABI channel times")
    for i, stamp in enumerate(stamps):
        cutoff = issue * 3600 - OFFSETS[i // 2] * 60
        match = re.search(
            r"-M6C(13|09)_G(16|19)_s\d+_e(\d{13})\d_c(\d{13})(\d)\.nc$",
            str(keys[i]),
        )
        if not match or match[1] != BANDS[i % 2] or not 0 <= cutoff - stamp < 1200:
            raise ValueError("Invalid ABI channel or timing")
        end = datetime.strptime(match[3], "%Y%j%H%M%S").replace(tzinfo=UTC)
        created = datetime.strptime(match[4], "%Y%j%H%M%S").replace(tzinfo=UTC)
        if (
            not 0 <= stamp - end.timestamp() < 1.1
            or created.timestamp() + int(match[5]) / 10 > issue * 3600
        ):
            raise ValueError("ABI file unavailable at issue")
    if np.max(np.abs(stamps[::2] - stamps[1::2])) > 60:
        raise ValueError("Unpaired IR channels")
    if not 600 <= stamps[0] - stamps[2] <= 1920:
        raise ValueError("Invalid ABI motion interval")


def fetch(job: tuple[int, int, int], *, folder: Path = STORE) -> tuple[int, str]:
    """Fetch one four-channel case in an isolated netCDF reader process."""
    day, issue, lead = job
    path = folder / f"{day}.npz"
    if path.exists():
        return day, "exists"
    if shutil.disk_usage(folder).free < 25 * 2**30:
        raise RuntimeError("Insufficient space for the satellite archive")
    nominal = datetime.fromtimestamp(issue * 3600, UTC)
    keys, ends, fields = [], [], []
    for minutes in OFFSETS:
        when = nominal - timedelta(minutes=minutes)
        for band in BANDS:
            for attempt in range(3):
                try:
                    result = abi_history.image(
                        connection(),
                        when,
                        grid(PAD),
                        band,
                        minimum_coverage=MIN_COVERAGE,
                    )
                    break
                except (
                    requests.RequestException,
                    ElementTree.ParseError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    KeyError,
                    AttributeError,
                ) as exc:
                    if attempt == 2:
                        return day, f"error {str(exc)[:180]}"
                    time.sleep(2 ** (attempt + 1))
            if result is None:
                return day, "missing"
            key, end, value = result
            keys.append(key)
            ends.append(end.timestamp())
            fields.append(pack(value))
            del result, value
    stamps = np.array(ends)
    names = np.array(keys)
    try:
        check_times(issue, stamps, names)
    except ValueError as exc:
        return day, str(exc)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(
            stream,
            day=day,
            issue=issue,
            lead=lead,
            stamps=stamps,
            keys=names,
            data=np.stack(fields),
        )
    tmp.replace(path)
    return day, "saved"


def run(workers: int, limit: int | None) -> None:
    collect(STORE, [tuple(map(int, row)) for row in schedule()[:limit]], workers)


def collect(folder: Path, jobs: list[tuple[int, int, int]], workers: int) -> None:
    """Fetch the exact given forecast calendar into a dedicated archive."""
    if not EXTENDED or not 1 <= workers <= 6:
        raise ValueError("Use the extended grid and one to six readers")
    folder.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    good = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (day, state) in enumerate(pool.map(partial(fetch, folder=folder), jobs), 1):
            available = state in ("saved", "exists")
            good += int(available)
            if not available:
                LOG.warning("%s %s", day, state)
            if i <= workers or i % 20 == 0 or i == len(jobs):
                LOG.info(
                    "%d/%d checked, %d usable, %.1fs", i, len(jobs), good, time.monotonic() - start
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.workers, args.limit)
