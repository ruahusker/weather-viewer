"""Build independent 24-hour volunteer gauge and snowfall targets.

GHCN-Daily by-year files, source flag N (CoCoRaHS) only. Require a direct
report at both boundaries with no intervening reading. The station clock is
local civil time. Consecutive dates include a UTC duration check for DST.
Never infer a rain or snow amount from an omitted field.
"""

from __future__ import annotations

import argparse
import gzip
import logging
import time
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import requests

from .archive import AGENT, ROOT, STATES
from .coverage import NATIONAL
from .domain import mask, pixel
from .observations import hour

LOG = logging.getLogger(__name__)
DIRECTORY = ROOT / "snow_archive"
HOST = "https://noaa-ghcn-pds.s3.amazonaws.com/"
PREFIXES = tuple(f"US1{state}".encode() for state in STATES)
QUALITY_VALUES = (b"", b"T")
FIELDS = np.dtype(
    [("valid", "<i8"), ("id", "S11"), ("y", "i2"), ("x", "i2"), ("water", "<f4"), ("snow", "<f4")]
)


def retrieve(key: str) -> Path:
    """Serial atomic downloads of NOAA gauge observations and station metadata."""
    dest = DIRECTORY / Path(key).name
    if dest.is_file():
        return dest
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".part")
    for attempt in range(4):
        try:
            with requests.get(HOST + key, stream=True, headers=AGENT, timeout=(10, 90)) as response:
                response.raise_for_status()
                with tmp.open("wb") as out:
                    for part in response.iter_content(1 << 20):
                        out.write(part)
                expected = int(response.headers.get("Content-Length", "0"))
                if (expected and tmp.stat().st_size != expected) or tmp.stat().st_size < 100000:
                    raise ValueError("Incomplete GHCN-Daily payload")
                if dest.suffix == ".gz":
                    with gzip.open(tmp, "rb") as raw:
                        if len(raw.readline().split(b",")) != 8:
                            raise ValueError("Unknown GHCN-Daily schema")
            tmp.replace(dest)
            return dest
        except (OSError, ValueError, requests.RequestException) as exc:
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            LOG.warning("%s download failed: %.150s", key, exc)
            time.sleep(12 * (attempt + 1))
    raise RuntimeError("Incomplete transfer")


def stations() -> dict[bytes, tuple[int, int, str]]:
    """Assign each volunteer observation to an in-state grid cell and timezone."""
    import tzfpy

    sites = {}
    with retrieve("ghcnd-stations.txt").open("rb") as f:
        for line in f:
            if not line.startswith(PREFIXES) or line[38:40].decode() not in STATES:
                continue
            lat, lon = float(line[12:20]), float(line[21:30])
            cell = pixel(lat, lon)
            if cell is None or not mask()[cell]:
                continue
            zone = tzfpy.get_tz(lon, lat)
            if not zone or (not NATIONAL and zone not in ("America/Chicago", "America/Denver")):
                continue
            sites[line[:11]] = (*cell, zone)
    return sites


@lru_cache(maxsize=24000)
def utc_hour(day: bytes, hhmm: bytes, zone: str) -> int:
    local = datetime.strptime((day + hhmm).decode(), "%Y%m%d%H%M")
    return hour(local.replace(tzinfo=ZoneInfo(zone)).astimezone(UTC))


def parse(line: bytes) -> tuple[bytes, bytes, bytes, float, bytes] | None:
    """Decode explicit observations to the original 0.01 in water or 0.1 in snow."""
    if not line.startswith(PREFIXES):
        return None
    key, day, element, raw, measure, qc, flag, clock = line.rstrip(b"\r\n").split(b",")
    if (
        element not in (b"PRCP", b"SNOW")
        or qc
        or measure not in QUALITY_VALUES
        or flag != b"N"
        or len(clock) != 4
        or not clock.isdigit()
    ):
        return None
    if not b"0500" <= clock <= b"0900" or int(clock[2:]) >= 60:
        return None
    # PRCP is in tenths of mm, SNOW in mm. Both are rounded in the archive.
    value = int(raw)
    if value < 0 or value > (7500 if element == b"PRCP" else 1500):
        return None
    inches = 0.0 if measure == b"T" else round(value / 2.54) / (100 if element == b"PRCP" else 10)
    return key, day, element, inches, clock


def pack(year: int, sites: dict[bytes, tuple[int, int, str]]) -> None:
    """One file per calendar year. Discard New Year's Day if no prior record."""
    output = DIRECTORY / f"daily-{year}.npy"
    if output.exists():
        return
    src = retrieve(f"csv.gz/by_year/{year}.csv.gz")
    totals: list[tuple] = []
    pending: dict[bytes, dict] = {}
    prior: dict[bytes, int] = {}
    last_day = b""

    def flush(day: bytes) -> None:
        for key, values in pending.items():
            water = values.get(b"PRCP")
            if not water:
                continue
            y, x, zone = sites[key]
            amount, end = water
            t = utc_hour(day, end, zone)
            if t - prior.get(key, 0) == 24 and end[2:] == b"00":
                snow, clock = values.get(b"SNOW") or (np.nan, end)
                totals.append((t, key, y, x, amount, snow if clock == end else np.nan))
            if end[2:] == b"00":
                prior[key] = t
            else:
                prior.pop(key, None)
        pending.clear()

    with gzip.open(src, "rb") as file:
        # A few annual files append revisions outside calendar order.
        # Keep only the two requested fields from the requested state networks.
        selected = [
            line
            for line in file
            if line[:3] == b"US1" and line[21:25] in (b"PRCP", b"SNOW") and line[:11] in sites
        ]
        selected.sort(key=lambda row: row[12:20])
        for line in selected:
            report = parse(line)
            if not report:
                continue
            key, day, element, value, when = report
            if key not in sites:
                continue
            if last_day and day < last_day:
                raise ValueError("Archive requires sorting by observation day")
            if day != last_day:
                flush(last_day)
            last_day = day
            entry = pending.setdefault(key, {})
            if element in entry and entry[element] != (value, when):
                entry[element] = None  # Conflicting revisions cannot define an interval.
            else:
                entry[element] = (value, when)
    flush(last_day)
    del selected
    rows = np.array(totals, dtype=FIELDS)
    totals.clear()
    rows.sort(order=["valid", "id"])
    if len(rows) < 1000 or np.unique(rows[["valid", "id"]]).size != len(rows):
        raise ValueError("Incomplete daily observations")
    tmp = output.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, rows, allow_pickle=False)
    tmp.replace(output)
    LOG.info(
        "Packed %s volunteer reports, %d stations, %d water and %d snow amounts",
        year,
        len(np.unique(rows["id"])),
        len(rows),
        np.isfinite(rows["snow"]).sum(),
    )


def reports(start: int, end: int, cooperative: bool = False) -> np.ndarray:
    """Half-open interval by end-of-measurement UTC hour."""
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    result = []
    prefix = "cooperative" if cooperative else "daily"
    for year in range(
        (epoch + timedelta(hours=int(start))).year, (epoch + timedelta(hours=int(end - 1))).year + 1
    ):
        data = np.load(DIRECTORY / f"{prefix}-{year}.npy", mmap_mode="r", allow_pickle=False)
        if data.dtype != FIELDS:
            raise ValueError("Wrong daily report schema")
        lo, hi = np.searchsorted(data["valid"], (start, end))
        result.append(data[lo:hi])
    return np.concatenate(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--first", type=int, default=2020)
    ap.add_argument("--last", type=int, default=2026)
    args = ap.parse_args()
    registry = stations()
    LOG.info("Found %d in-state volunteer sites", len(registry))
    for y in range(args.first, args.last + 1):
        pack(y, registry)
