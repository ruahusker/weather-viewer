"""Collect independent radar footprints at preselected FART issue times.

Sites are fixed without consulting reflectivity. Initialisation uses only
products whose acquisition and publication precede the cut. Targets are
observations made after launch. No other weather model is read.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import time
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import radar_history as radar
from .coverage import EXTENDED, NATIONAL, ROOT
from .storm_dates import design

LOG = logging.getLogger(__name__)
LOCATIONS = json.loads(Path(__file__).with_name("nexrad_locations.json").read_bytes())
# Preserve the selection catalog above. Two station markers differ from the
# actual antenna positions in earlier Level III volume headers. Use the
# headers for geometry and sweep QA independently of the frozen sample.
ANTENNAS = {**LOCATIONS, "MSX": [-113.986, 47.041], "ATX": [-122.496, 48.195]}
BASE = ROOT / "storm_growth" / "spatial-v1"
SEPARATION = 480
# Appending sites keeps the earlier selections unchanged. Slots 0 and 1
# also provide the initial detail check. Slot 2 is reserved for the wider
# neural fit. Slots 3 to 5 are the separate test for motion anchoring.
MEMBERS = 6


def separation(a: str, b: str) -> float:
    """Great-circle kilometres between site locations in the WX Viewer catalog."""
    x1, y1 = map(math.radians, LOCATIONS[a])
    x2, y2 = map(math.radians, LOCATIONS[b])
    hav = (
        math.sin((y2 - y1) / 2) ** 2
        + math.cos(y1) * math.cos(y2) * math.sin((x2 - x1) / 2) ** 2
    )
    return 12742 * math.asin(math.sqrt(hav))


@lru_cache(maxsize=3200)
def sites(day: date) -> tuple[str, ...]:
    """Exclude the original sample's footprint, including nearby launch dates."""
    original = [
        radar.chosen_site(day + timedelta(days=k))
        for k in (-1, 0, 1)
        if day + timedelta(days=k) >= radar.DAY0
    ]
    order = np.random.default_rng(7328 + day.toordinal()).permutation(sorted(LOCATIONS))
    selected: list[str] = []
    for name in order:
        if (
            min(separation(str(name), other) for other in original + selected)
            >= SEPARATION
        ):
            selected.append(str(name))
            if len(selected) == MEMBERS:
                return tuple(selected)
    raise ValueError("Insufficient separated radar sites")


def calendar(split: str) -> list[tuple[date, int, int]]:
    def section(day: date) -> str:
        return (
            "train"
            if day.year <= 2024
            else "development"
            if day.year == 2025
            else "check"
        )

    if not NATIONAL or set(LOCATIONS) != set(radar.SITES):
        raise ValueError("Expected the national radar site list")
    return [(d, launch, h) for d, launch, h in design() if section(d) == split]


def directory(split: str, rank: int) -> Path:
    if not 0 <= rank < MEMBERS or split not in ("train", "development", "check"):
        raise ValueError("Invalid radar sample")
    return BASE / split / f"site-{rank + 1}"


def base_observations(
    session: requests.Session, site: str, issue: datetime, h: int, filename: Path
) -> bool:
    """Read two observed low sweeps and one later validation sweep."""
    if filename.exists():
        return True
    geom = radar.geometry()
    inventory: dict[str, list[tuple[int, str]]] = {}
    samples, stamps, names = [], [], []
    coords = None
    for cutoff in (issue - timedelta(minutes=20), issue, issue + timedelta(hours=h)):
        stamp = cutoff - timedelta(seconds=1)
        product = "N0Q" if stamp.date() < date(2022, 4, 1) else "N0B"
        prefix = f"{site}_{product}_{stamp:%Y_%m_%d_%H}_"
        if prefix not in inventory:
            listing = ElementTree.fromstring(radar.fetch(session, prefix=prefix))
            if listing.findtext("{*}IsTruncated") == "true":
                raise ValueError("Incomplete low sweep inventory")
            scans = []
            for record in listing.findall(".//{*}Key"):
                key = record.text or ""
                if key.startswith(prefix) and len(key) == len(prefix) + 5:
                    start = stamp.replace(
                        minute=int(key[-5:-3]), second=int(key[-2:]), microsecond=0
                    )
                    scans.append((int(start.timestamp()), key))
            inventory[prefix] = sorted(scans, reverse=True)
        t = int(cutoff.timestamp())
        candidates = [key for start, key in inventory[prefix] if 20 <= t - start <= 900]
        for key in candidates[:2]:
            try:
                pixels, origin, start, end = radar.decode(
                    radar.fetch(session, name=key), cutoff, *geom
                )
            except (
                ValueError,
                KeyError,
                AssertionError,
                IndexError,
                EOFError,
                OSError,
            ):
                continue
            if not t - 900 <= start <= end <= t or not np.allclose(
                origin, ANTENNAS[site], atol=0.06
            ):
                raise ValueError(f"Unexpected location or timing at {site} {key}")
            if coords is not None and not np.allclose(coords, origin, atol=0.02):
                raise ValueError("Radar location changed")
            coords = origin
            samples.append(pixels)
            stamps.append((t, start, end))
            names.append(key)
            break
        if not stamps or stamps[-1][0] != t:
            return False
    if len(samples) != 3 or stamps[-1][1] <= int(issue.timestamp()):
        raise ValueError("Unexpected validation time")
    with filename.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f, site=site, coords=coords, dbz=np.stack(samples), times=stamps, keys=names
        )
    filename.with_suffix(".part").replace(filename)
    return True


def collect(split: str, rank: int, start: int, stop: int) -> None:
    """Bound each archive request and never replace a missing case with a different site."""
    plan = [(day, launch, h, sites(day)[rank]) for day, launch, h in calendar(split)]
    collect_plan(directory(split, rank), plan, start, stop)


def collect_plan(
    dest: Path, plan: list[tuple[date, int, int, str]], start: int, stop: int
) -> None:
    """Keep a separate, immutable site list with each set of observations."""
    from .storm_archive import build

    if not EXTENDED or start < 0 or stop <= start:
        raise ValueError("Source volumes need the continental observation geometry")
    tiles, scans = dest / "base", dest / "volume"
    for folder in (tiles, scans):
        folder.mkdir(parents=True, exist_ok=True)
    spec = [[str(d), launch, h, name] for d, launch, h, name in plan]
    frozen = dest / "calendar.json"
    if frozen.exists() and json.loads(frozen.read_bytes()) != spec:
        raise ValueError("Archive selection changed")
    if not frozen.exists():
        frozen.write_text(json.dumps(spec, separators=(",", ":")))
    summary: Counter[str] = Counter()
    errors = 0
    with requests.Session() as session:
        session.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=2,
                    backoff_factor=1.5,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
        for i in range(start, min(stop, len(plan))):
            if i % 25 == 0 and shutil.disk_usage(dest).free < 16 * 1024**3:
                raise OSError("Insufficient space for radar cases")
            day, launch, h, site = plan[i]
            issue = datetime.combine(day, datetime.min.time(), UTC) + timedelta(
                hours=launch
            )
            path = tiles / f"{day:%Y%m%d}_{site}.npz"
            try:
                result = "missing low scan"
                if base_observations(session, site, issue, h, path):
                    result = build(
                        session, day, launch, h, site=site, tiles=tiles, archive=scans
                    )
                errors = 0
            except (requests.RequestException, ElementTree.ParseError) as exc:
                errors += 1
                if errors >= 4:
                    raise
                LOG.warning("%s %s %s", day, site, exc)
                result = "request error"
                time.sleep(4 * errors)
            summary[result] += 1
            if i % 10 == 0 or i < start + 4:
                LOG.info(
                    "%d/%d %s %s +%dh %s %s",
                    i + 1,
                    len(plan),
                    day,
                    site,
                    h,
                    result,
                    dict(summary),
                )
    LOG.info("Archive retrieval finished %s", dict(summary))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("train", "development", "check"))
    parser.add_argument("rank", type=int, choices=range(MEMBERS))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=3000)
    collect(**vars(parser.parse_args()))
