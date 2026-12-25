"""A second evaluation at different issue times and radar locations.

The first evaluation ruled out a uniform replacement of the radar forecast.
Reserve new launches and new radar footprints for evaluating an alternative.
Dates share the weather of 2026. These are paired tests of different forecasts
and locations in the same year, not a second independent year of weather.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import echo_satellite, radar_history, storm_spatial
from .coverage import EXTENDED, NATIONAL, ROOT

LOG = logging.getLogger(__name__)
PAIRED = ("v2a", "v2b")
SAMPLE = os.getenv("WX_PLAINS_ECHO_AUDIT", "v1")


def folder(sample: str = SAMPLE) -> Path:
    if sample not in ("v1", *PAIRED):
        raise ValueError("Unknown verification cohort")
    return ROOT / "storm_growth" / ("echo-audit-" + sample)


HERE = folder()
MEMBERS = 6 if SAMPLE == "v1" else 4
ROSTER = HERE / "roster.json"
Schedule = tuple[tuple[date, int, int, tuple[str, ...]], ...]


@lru_cache(maxsize=1)
def first() -> Schedule:
    """Choose times, lead and sites deterministically, without reading weather data."""
    if not NATIONAL:
        raise ValueError("Use the national station archive")
    rng = np.random.default_rng(693808)
    old = sorted(storm_spatial.calendar("check"))
    leads = np.concatenate([rng.permutation(12) + 1 for _ in range(len(old) // 12 + 1)])
    jobs = []
    for n, (day, prior, _) in enumerate(old):
        launch = prior + 11 if prior <= 12 else prior - 11
        blocked = [radar_history.chosen_site(day), *storm_spatial.sites(day)]
        chosen = []
        for value in rng.permutation(sorted(storm_spatial.LOCATIONS)):
            name = str(value)
            if min(storm_spatial.separation(name, a) for a in blocked + chosen) >= 480:
                chosen.append(name)
                if len(chosen) == 6:
                    break
        if len(chosen) < 6:
            raise ValueError(f"Insufficient independent footprints for {day}")
        jobs.append((day, launch, int(leads[n]), tuple(chosen)))
    rng.shuffle(jobs)
    return tuple(jobs)


@lru_cache(maxsize=1)
def additional() -> tuple[Schedule, Schedule]:
    """Reserve two launches a day jointly, with new times and verifying radar tiles.

    Each target tile has radius at most 143.9 km. Separate the eight new
    positions by 480 km. Keep at least 320 km to either earlier test at
    that date and to any site verifying at the same UTC hour on other dates.
    Sample times, locations and leads without opening any weather files.
    """
    old = sorted(storm_spatial.calendar("check"))
    rng = np.random.default_rng(551467)
    leads = [
        np.concatenate([rng.permutation(12) + 1 for _ in range(len(old) // 12 + 1)])
        for _ in PAIRED
    ]
    others = {d: (t, h, names) for d, t, h, names in first()}
    checks: dict[int, list[str]] = {}
    for day, t, h in old:
        when = day.toordinal() * 24
        sites = [radar_history.chosen_site(day), *storm_spatial.sites(day)]
        checks.setdefault(when + t + h, []).extend(sites)
        second, k, names = others[day]
        checks.setdefault(when + second + k, []).extend(names)
    groups = ([], [])
    for n, (day, t, _) in enumerate(old):
        blocked = [radar_history.chosen_site(day), *storm_spatial.sites(day), *others[day][2]]
        chosen = []
        for i, launch in enumerate(sorted(((t + 6) % 24, (t - 6) % 24))):
            h = int(leads[i][n])
            near = checks.setdefault(day.toordinal() * 24 + launch + h, [])
            for value in rng.permutation(sorted(storm_spatial.LOCATIONS)):
                name = str(value)
                if any(storm_spatial.separation(name, a) < 320 for a in blocked + near):
                    continue
                if any(storm_spatial.separation(name, a) < 480 for a in chosen):
                    continue
                chosen.append(name)
                if len(chosen) == 4 * (i + 1):
                    break
            if len(chosen) != 4 * (i + 1):
                raise ValueError(f"Insufficient verification sites for {day}")
            near.extend(chosen[-4:])
            groups[i].append((day, launch, h, tuple(chosen[-4:])))
    for jobs in groups:
        rng.shuffle(jobs)
    return tuple(groups[0]), tuple(groups[1])


def calendar(sample: str = SAMPLE) -> Schedule:
    return first() if sample == "v1" else additional()[PAIRED.index(sample)]


def schedule(sample: str = SAMPLE) -> np.ndarray:
    """Use UTC hours for the same issue-time checks as the first archive."""
    return np.array(
        [
            (
                int(d.strftime("%Y%m%d")),
                int(datetime.combine(d, datetime.min.time(), UTC).timestamp()) // 3600 + t,
                h,
            )
            for d, t, h, _ in calendar(sample)
        ],
        dtype=np.int64,
    )


def directory(rank: int, sample: str = SAMPLE) -> Path:
    if not 0 <= rank < (6 if sample == "v1" else 4):
        raise ValueError("Unknown holdout site")
    return folder(sample) / f"site-{rank + 1}"


def roster(sample: str = SAMPLE) -> str:
    """Fingerprint the actual site choices separately from the issue dates."""
    return json.dumps(
        [(str(d), launch, lead, group) for d, launch, lead, group in calendar(sample)],
        separators=(",", ":"),
    )


def verify_calendar(sample: str = SAMPLE) -> str:
    path = folder(sample) / "roster.json"
    if path.read_text() != roster(sample):
        raise ValueError("Unexpected verification design")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("design", "clouds", "radar"))
    parser.add_argument("--slot", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    if not EXTENDED:
        raise ValueError("The continental grid is required")
    if args.action == "design":
        HERE.mkdir(parents=True, exist_ok=True)
        if not ROSTER.exists():
            with ROSTER.open("x") as f:
                f.write(roster())
    LOG.info("Choices %s over %d launches", verify_calendar(), len(calendar()))
    if args.action == "radar":
        folder = directory(args.slot)
        plan = [(d, t, h, sites[args.slot]) for d, t, h, sites in calendar()]
        storm_spatial.collect_plan(folder, plan, args.start, len(plan))
    if args.action == "clouds":
        jobs = [tuple(map(int, row)) for row in schedule()]
        echo_satellite.collect(HERE / "abi", jobs, args.workers)


if __name__ == "__main__":
    main()
