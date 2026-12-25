"""Two real ABI observation times followed by three independent verifying scans."""

from __future__ import annotations

import argparse
import logging
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests

from .abi_history import image
from .archive import ROOT
from .domain import grid
from .sensors import PAD

DIRECTORY = ROOT / "cloud_motion"
LOG = logging.getLogger(__name__)
MOMENTS = ((-20, "13"), (-20, "09"), (0, "13"), (0, "09"), (60, "13"), (120, "13"), (180, "13"))


def times(first: date, end: date) -> list[datetime]:
    """Every third day at an independently chosen hour, regardless of weather."""
    result = []
    for n in range((end - first).days):
        day = first + timedelta(days=n)
        if day.toordinal() % 3 != 0:
            continue
        h = int(np.random.default_rng(832 + day.toordinal()).integers(0, 21))
        result.append(datetime(day.year, day.month, day.day, h, tzinfo=UTC))
    return result


def collect(session: requests.Session, when: datetime, points: tuple, path: Path) -> bool:
    fields, keys, stamps = [], [], []
    for offset, channel in MOMENTS:
        valid = when + timedelta(minutes=offset)
        start = time.monotonic()
        result = image(session, valid, points, channel)
        time.sleep(max(0.0, 3.0 - (time.monotonic() - start)))
        if result is None:
            return False
        key, stamp, data = result
        keys.append(key)
        stamps.append(stamp.timestamp())
        fields.append(data.astype(np.float16))
    if (
        abs(stamps[0] - stamps[1]) > 5
        or abs(stamps[2] - stamps[3]) > 5
        or not 600 <= stamps[2] - stamps[0] <= 1920
    ):
        return False
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as output:
        np.savez_compressed(
            output, nominal=int(when.timestamp()), stamps=stamps, keys=keys, data=np.stack(fields)
        )
    tmp.replace(path)
    return True


def archive(first: date, end: date) -> None:
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    coords = grid(PAD)
    with requests.Session() as session:
        failures = 0
        for when in times(first, end):
            path = DIRECTORY / when.strftime("%Y%m%d%H.npz")
            if path.exists():
                continue
            try:
                ok = collect(session, when, coords, path)
                LOG.info("%s %s", "Stored" if ok else "Incomplete", when)
                failures = 0
            except (
                requests.RequestException,
                KeyError,
                ValueError,
                OSError,
                RuntimeError,
                ElementTree.ParseError,
            ) as exc:
                LOG.warning("%s: %.160s", when, exc)
                failures += 1
                if failures >= 5:
                    raise
                time.sleep(10 * 2**failures)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--first", type=date.fromisoformat, default=date(2025, 1, 1))
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 20))
    args = ap.parse_args()
    archive(args.first, args.end)
