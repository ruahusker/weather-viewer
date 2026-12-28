"""Collect contemporaneous, low-elevation NEXRAD scans. No verifying scans here."""

from __future__ import annotations

import argparse
import logging
import shutil
import struct
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests

from pipeline.plains import radar_history as radar
from pipeline.plains.observations import instant
from pipeline.plains.storm_spatial import ANTENNAS
from scripts.fart_unified.calendar import launch_path, proposals
from scripts.fart_unified.satellite import launches

LOG = logging.getLogger(__name__)


def check(
    z: np.lib.npyio.NpzFile, t: int, site: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check nominal and actual clocks separately. Read only the two launch sweeps."""
    timestamps = z["times"]
    if str(z["site"]) != site or timestamps.ndim != 2 or timestamps.shape[1] != 3:
        raise ValueError("Radar identity")
    coords = z["coords"]
    if coords.shape != (2,) or not np.allclose(
        coords, ANTENNAS[site], atol=0.06, rtol=0
    ):
        raise ValueError("Radar location")
    idx = []
    for valid in (3600 * t - 1200, 3600 * t):
        ids = np.flatnonzero(timestamps[:, 0] == valid)
        if len(ids) != 1:
            raise ValueError("Radar clock")
        i = int(ids[0])
        _, start, end = timestamps[i]
        if not valid - 900 <= start <= end <= valid:
            raise ValueError("Late or stale radar")
        key = str(z["keys"][i])
        if not key.startswith((site + "_N0B_", site + "_N0Q_")):
            raise ValueError("Wrong product")
        idx.append(i)
    images = z["dbz"][idx]
    if images.dtype != np.int8 or images.shape != (2, 144, 144):
        raise ValueError("Unexpected radar geometry")
    return images, coords, timestamps[idx]


@lru_cache(maxsize=1)
def runtime() -> tuple:
    from metpy.io import Level3File

    if Level3File is None:
        raise RuntimeError("NEXRAD decoder unavailable")
    return requests.Session(), radar.geometry()


def pairs(
    session: requests.Session, geom: tuple, site: str, issue: datetime
) -> dict | None:
    """Both scans lie in the hour just prior to the launch clock."""
    if issue.minute or issue.second or issue.microsecond or site not in ANTENNAS:
        raise ValueError("Whole UTC hours only")
    hour = issue - timedelta(hours=1)
    code = "N0Q" if hour.date() < date(2022, 4, 1) else "N0B"
    prefix = f"{site}_{code}_{hour:%Y_%m_%d_%H}_"
    listing = ElementTree.fromstring(radar.fetch(session, prefix=prefix))
    if listing.findtext("{*}IsTruncated") == "true":
        raise ValueError("Incomplete inventory")
    available = []
    for item in listing.findall(".//{*}Key"):
        name = item.text or ""
        if name.startswith(prefix) and len(name) == len(prefix) + 5:
            stamp = hour.replace(minute=int(name[-5:-3]), second=int(name[-2:]))
            available.append((int(stamp.timestamp()), name))
    data, stamps, keys = [], [], []
    origin = None
    for when in [issue - timedelta(minutes=20), issue]:
        t = int(when.timestamp())
        opts = [
            k for start, k in sorted(available, reverse=True) if 20 <= t - start <= 900
        ]
        for name in opts[:3]:
            try:
                array, xy, start, end = radar.decode(
                    radar.fetch(session, name=name), when, *geom
                )
            except (
                ValueError,
                IndexError,
                KeyError,
                OSError,
                EOFError,
                AssertionError,
                struct.error,
                AttributeError,
            ):
                continue
            if not t - 900 <= start <= end <= t or not np.allclose(
                xy, ANTENNAS[site], atol=0.06, rtol=0
            ):
                raise ValueError("NEXRAD location or clock")
            if origin is not None and not np.allclose(xy, origin, atol=0.02, rtol=0):
                raise ValueError("Moved station")
            origin = xy
            data.append(array)
            stamps.append((t, start, end))
            keys.append(name)
            break
        else:
            return None
    return {
        "site": site,
        "coords": origin,
        "dbz": np.stack(data),
        "times": stamps,
        "keys": keys,
    }


def job(record: tuple[Path, int, str]) -> str:
    root, t, site = record
    dest = launch_path(root, t, site)
    if dest.exists():
        with np.load(dest, allow_pickle=False) as z:
            check(z, t, site)
        return "already"
    if shutil.disk_usage(root).free < 24 * 2**30:
        raise RuntimeError("Low free space")
    reader = root / "unified/level3"
    if reader.is_dir() and str(reader) not in sys.path:
        sys.path.append(str(reader))
    try:
        fetched = pairs(*runtime(), site, instant(t))
    except (requests.RequestException, ElementTree.ParseError):
        return "retry"
    if not fetched:
        return "no_pair"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **fetched)
    with np.load(dest.with_suffix(".part"), allow_pickle=False) as z:
        check(z, t, site)
    dest.with_suffix(".part").replace(dest)
    return "new"


def run(root: Path, section: str, limit: int, workers: int) -> None:
    if section == "replay":
        todo = [
            (root, t, site) for t, names in launches(root).items() for site in names
        ]
    else:
        todo = sorted(
            {
                (root, t, c.radar)
                for t, rows in proposals().items()
                for c in rows
                if c.t != c.source_t and c.split == section
            }
        )
    np.random.default_rng(281261).shuffle(todo)
    if limit:
        todo = todo[:limit]
    LOG.info("%s %d launch pairs", section, len(todo))
    counts = Counter()
    before = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, status in enumerate(pool.map(job, todo, chunksize=3), 1):
            counts[status] += 1
            if i in (1, 10, 30, len(todo)) or i % 150 == 0:
                LOG.info(
                    "%d/%d %s %.1fs",
                    i,
                    len(todo),
                    dict(counts),
                    time.monotonic() - before,
                )
            if i >= 30 and counts["new"] + counts["already"] < i * 0.5:
                raise RuntimeError("Check radar availability")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("section", choices=["replay", "train", "development"])
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.section, a.limit, a.workers)
