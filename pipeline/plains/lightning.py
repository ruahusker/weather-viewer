"""Direct NOAA GOES-East Geostationary Lightning Mapper (GLM) observations.

Read flash centroids and quality bits from consecutive LCFA packets.
No gridded lightning product or forecast-derived storm tracks.
Require a complete ten-minute window, and keep the exact source keys.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree
from zipfile import BadZipFile

import numpy as np
import requests
from scipy.spatial import cKDTree

from .abi_history import SWITCH
from .archive import AGENT, ROOT
from .coverage import NATIONAL

LOG = logging.getLogger(__name__)
FLASHES = ROOT / "flash_archive"
LIVE = ROOT / "flash_live"
DAY0 = date(2020, 4, 1)
PERIOD = 600
PACKETS = PERIOD // 20
EARLY_LAG = 30
RADIUS_KM = 40.0
REGION = (-131, 20, -61, 55) if NATIONAL else (-111, 30, -82, 49)
EARTH_RADIUS = 6371.0088
WIDTH = 12
PATTERN = re.compile(r"OR_GLM-L2-LCFA_G(16|19)_s([0-9]{14})_e([0-9]{14})_c([0-9]{14})\.nc")


def starts(first: date, end: date) -> list[datetime]:
    """Rotate observation windows independently of storm activity and instrument outages."""
    cases = []
    for offset in range((end - first).days):
        day = first + timedelta(days=offset)
        if (day - DAY0).days % 3:
            continue
        hour = int(np.random.default_rng(552 + day.toordinal()).integers(0, 24))
        t = datetime(day.year, day.month, day.day, hour, tzinfo=UTC)
        cases.extend(t + timedelta(hours=h) for h in (0, 1, 3) if (t + timedelta(hours=h)).date() < end)
    np.random.default_rng(8721).shuffle(cases)
    return cases


def key_time(text: str) -> datetime:
    return datetime.strptime(text, "%Y%j%H%M%S%f").replace(tzinfo=UTC)


def packets(
    listing: bytes, prefix: str, number: int, cutoff: datetime, *, early: bool = False
) -> list[str]:
    """Require a complete sequence of fully elapsed packets.

    Some 2020–21 GOES-16 packets overlap by a fraction of a second. The
    nominal final packet ends after the hour, so use 31 earlier packets
    around a 600-second window ending at :59:30. Do this only in the archive.
    """
    if early and (number != 16 or cutoff.year not in (2020, 2021)):
        return []
    xml = ElementTree.fromstring(listing)
    if xml.findtext("{*}IsTruncated") == "true":
        raise ValueError("Unexpected incomplete GLM listing")
    found = {}
    overlapping = False
    for key in sorted(k.text for k in xml.findall(".//{*}Key") if k.text):
        if not key.startswith(prefix):
            continue
        match = PATTERN.fullmatch(key[len(prefix) :])
        if not match or int(match[1]) != number:
            continue
        start, end = key_time(match[2]), key_time(match[3])
        delay = (cutoff - start).total_seconds()
        if (
            (40 <= delay <= PERIOD + 40 if early else 0 < delay <= PERIOD)
            and delay % 20 == 0
            and end <= cutoff
            and 19.9 <= (end - start).total_seconds() <= (20.6 if early else 20)
            and start not in found
        ):
            found[start] = key
            overlapping |= (end - start).total_seconds() > 20
    if early and not overlapping:
        return []
    return list(found.values()) if len(found) == PACKETS + int(early) else []


def decode(blob: bytes, key: str, number: int, cutoff: datetime, *, early: bool = False) -> np.ndarray:
    """Good quality flashes only. Times refer to events, not file creation."""
    from netCDF4 import Dataset

    match = PATTERN.fullmatch(key.split("/")[-1])
    if not match or int(match[1]) != number:
        raise ValueError("Unexpected GLM packet")
    with Dataset("glm.nc", mode="r", memory=blob) as raw:
        begin = datetime.fromisoformat(raw.time_coverage_start)
        last = datetime.fromisoformat(raw.time_coverage_end)
        if (
            raw.platform_ID != f"G{number}"
            or begin != key_time(match[2])
            or not 19.89 <= (last - begin).total_seconds() <= (20.6 if early else 20)
            or last > cutoff
            or begin < cutoff - timedelta(seconds=PERIOD + (40 if early else 0))
            or (early and (number != 16 or cutoff.year not in (2020, 2021)))
        ):
            raise ValueError("Wrong GLM platform or coverage")
        quality = raw["flash_quality_flag"]
        if not str(quality.flag_meanings).startswith("good_quality") or int(quality.flag_values[0]) != 0:
            raise ValueError("Unknown GLM quality bits")
        x, y = (np.ma.filled(raw["flash_" + name][:], np.nan) for name in ("lon", "lat"))
        off = raw["flash_time_offset_of_last_event"]
        if not off.units.startswith("seconds since "):
            raise ValueError("Unknown GLM time")
        base = datetime.fromisoformat(off.units[14:]).replace(tzinfo=UTC)
        end = cutoff - timedelta(seconds=EARLY_LAG if early else 0)
        seconds = np.ma.filled(off[:], np.nan) + (base - end).total_seconds()
        valid = (
            (np.ma.filled(quality[:], 255) == 0)
            & (seconds > -PERIOD)
            & (seconds <= 0)
            & (x > REGION[0])
            & (x < REGION[2])
            & (y > REGION[1])
            & (y < REGION[3])
        )
        return np.column_stack((x[valid], y[valid], seconds[valid])).astype(np.float32)


def fetch(session: requests.Session, cutoff: datetime, destination: Path, live: bool = False) -> bool:
    if cutoff.minute or cutoff.second or cutoff.microsecond or cutoff.tzinfo != UTC:
        raise ValueError("Expected UTC hourly GLM cutoff")
    prior = cutoff - timedelta(minutes=1)
    number = 19 if prior >= SWITCH else 16
    root = f"https://noaa-goes{number}.s3.amazonaws.com/"
    prefix = f"GLM-L2-LCFA/{prior:%Y/%j/%H}/"
    deadline = time.monotonic() + 32 if live else None

    def get(key: str = "", params: dict | None = None) -> bytes:
        for attempt in range(2 if live else 4):
            t0 = time.monotonic()
            if deadline and t0 >= deadline:
                raise TimeoutError("GLM request budget exhausted")
            try:
                with session.get(
                    root + key, params=params, headers=AGENT, timeout=(4, 7) if live else (10, 30)
                ) as r:
                    r.raise_for_status()
                    data = r.content
                time.sleep(max(0.0, (0.12 if live else 0.35) - (time.monotonic() - t0)))
                return data
            except requests.RequestException:
                if (live and attempt) or attempt == 3:
                    raise
                time.sleep(1.5 * 2**attempt)
        raise AssertionError

    listing = get(params={"list-type": 2, "prefix": prefix})
    keys = packets(listing, prefix, number, cutoff)
    early = not keys and not live and number == 16 and cutoff.year in (2020, 2021)
    if early:
        keys = packets(listing, prefix, number, cutoff, early=True)
    if not keys:
        return False
    coords = np.concatenate([decode(get(key), key, number, cutoff, early=early) for key in keys])
    destination.parent.mkdir(exist_ok=True, parents=True)
    draft = destination.with_suffix(".partial")
    with draft.open("wb") as output:
        np.savez_compressed(
            output, keys=keys, points=coords, valid=int(cutoff.timestamp()), lag=EARLY_LAG if early else 0
        )
    draft.replace(destination)
    return True


def load(path: Path, cutoff: datetime) -> tuple[np.ndarray, list[str]]:
    """Check provenance again when reading a cached live or archived measurement."""
    with path.open("rb") as file, np.load(file, allow_pickle=False) as src:
        points, keys = src["points"], src["keys"].tolist()
        lag = int(src["lag"]) if "lag" in src else 0
        early = lag == EARLY_LAG
        if (
            int(src["valid"]) != int(cutoff.timestamp())
            or points.shape[1:] != (3,)
            or not np.isfinite(points).all()
            or np.any(points[:, 2] > 0)
            or np.any(points[:, 2] <= -PERIOD)
            or lag not in (0, EARLY_LAG)
            or (early and cutoff.year not in (2020, 2021))
            or len(keys) != PACKETS + int(early)
        ):
            raise ValueError("Invalid GLM archive")
        before = cutoff - timedelta(minutes=1)
        sat = 19 if before >= SWITCH else 16
        for i, key in enumerate(keys):
            m = PATTERN.fullmatch(key.split("/")[-1])
            if (
                not m
                or int(m[1]) != sat
                or not key.startswith(f"GLM-L2-LCFA/{before:%Y/%j/%H}/")
                or key_time(m[2]) != cutoff - timedelta(seconds=PERIOD + (40 if early else 0) - i * 20)
                or key_time(m[3]) > cutoff
                or not 19.9 <= (key_time(m[3]) - key_time(m[2])).total_seconds() <= (20.6 if early else 20)
            ):
                raise ValueError("Ineligible cached GLM timestamp")
    return points, keys


def sphere(lon_lat: np.ndarray) -> np.ndarray:
    """Cartesian points on a sphere in km, for great-circle neighborhood tests."""
    x, y = np.radians(lon_lat[:, :2].astype(np.float64)).T
    return EARTH_RADIUS * np.column_stack((np.cos(x) * np.cos(y), np.sin(x) * np.cos(y), np.sin(y)))


def chord(km: float) -> float:
    return float(2 * EARTH_RADIUS * np.sin(km / (2 * EARTH_RADIUS)))


def nearby(points: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Observed outcome. A quality-checked centroid inside a 40 km radius."""
    distance = cKDTree(sphere(points)).query(sphere(sites))[0]
    return (distance <= chord(RADIUS_KM)).astype(np.float32)


def features(points: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Use only cutoff-time flash positions, counts and within-window tendencies."""
    targets = sphere(sites)
    clouds = sphere(points)
    tree = cKDTree(clouds)
    distance, nearest = tree.query(targets, distance_upper_bound=chord(300))
    east, north = np.zeros((2, len(sites)), np.float32)
    good = np.isfinite(distance)
    diff = points[nearest[good], :2] - sites[good, :2]
    east[good] = diff[:, 0] * np.cos(np.radians(sites[good, 1])) * 111.2
    north[good] = diff[:, 1] * 111.2
    fields = [distance.clip(0, 300), east, north]
    for radius in (20, 40, 80, 160, 275):
        counts = tree.query_ball_point(targets, chord(radius), return_length=True)
        fields.append(np.log1p(counts))
    for choose in (points[:, 2] <= -300, points[:, 2] > -300):
        subset = cKDTree(clouds[choose])
        for radius in (40, 125):
            counts = subset.query_ball_point(targets, chord(radius), return_length=True)
            fields.append(np.log1p(counts))
    return np.column_stack(fields).astype(np.float32)


def current(cutoff: datetime) -> tuple[np.ndarray | None, dict]:
    """Optional short-range input. Never replace a missing observation with zero."""
    from .grids import centers

    path = LIVE / cutoff.strftime("%Y%m%d%H.npz")
    try:
        if not path.exists():
            with requests.Session() as session:
                if not fetch(session, cutoff, path, live=True):
                    LOG.warning("Incomplete GLM coverage at %s", cutoff)
                    return None, {}
        points, keys = load(path, cutoff)
        return features(points, np.column_stack(centers())), {
            "end": cutoff.isoformat(),
            "seconds": PERIOD,
            "keys": keys,
            "region": list(REGION),
            "flashes": len(points),
        }
    except (
        ValueError,
        TypeError,
        OSError,
        RuntimeError,
        KeyError,
        AttributeError,
        BadZipFile,
        EOFError,
        ElementTree.ParseError,
    ) as exc:
        LOG.warning("No eligible GLM observations: %.160s", exc)
        return None, {}


def archive(first: date, end: date) -> None:
    tasks = starts(first, end)
    with requests.Session() as session:
        failures = 0
        for i, valid in enumerate(tasks):
            path = FLASHES / valid.strftime("%Y%m%d%H.npz")
            if path.is_file():
                continue
            try:
                stored = fetch(session, valid, path)
                LOG.info("%d/%d %s %s", i + 1, len(tasks), valid, "stored" if stored else "incomplete")
                failures = 0
            except (
                OSError,
                ValueError,
                RuntimeError,
                KeyError,
                AttributeError,
                ElementTree.ParseError,
            ) as exc:
                failures += 1
                LOG.warning("%s: %.180s", valid, exc)
                if failures >= 5:
                    raise
                time.sleep(4 * 2**failures)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=date.fromisoformat, default=DAY0)
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 20))
    args = parser.parse_args()
    archive(args.first, args.end)
