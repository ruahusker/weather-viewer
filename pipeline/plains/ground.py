"""Local snow cover and recent rainfall from directly reported COOP measurements.

A snapshot covers the latest 24 hours of reports with a four-hour delay.
Use only explicit snow depths and precipitation over a single daily interval.
Earlier rainfall is a memory of measured events, not a soil moisture analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import UTC, date, datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import requests
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from . import extended_grid
from .archive import AGENT, BASE, ROOT, STATES
from .cooperative import stations
from .coverage import EXTENDED, NATIONAL
from .daily_reports import DIRECTORY
from .domain import grid
from .interpolation import xy
from .observations import hour, instant

LOG = logging.getLogger(__name__)
STEP = 6
DELAY = 4
WINDOW = 21
COLUMNS = ("nwsli", "date", "time", "high_F", "low_F", "precip", "snow_inch", "snowd_inch")
FORMAT = np.dtype([("time", "<i4"), ("site", "<i4"), ("depth", "<f4"), ("water", "<f4")])
VERSION = 2
LIVE = ROOT / "live" / "coop"
SPARSE_DEPTHS = 210


@lru_cache(maxsize=1)
def inventory() -> tuple[list[tuple], np.ndarray, str]:
    # The ground response and history identify stations by their positions
    # inside the original grid. Padding is a translation, including at coasts.
    rows = [
        (state, name, *values)
        for state in STATES
        for name, values in sorted(stations(state, national_cells=EXTENDED).items())
    ]
    signature = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    if EXTENDED:
        rows = [
            (state, name, y + extended_grid.Y0, x + extended_grid.X0, zone)
            for state, name, y, x, zone in rows
        ]
    index = tuple(np.array([row[2:4] for row in rows]).T)
    points = np.column_stack([a[index] for a in grid()])
    return rows, points, signature


def parse(body: bytes, state: str) -> np.ndarray:
    """Decode field measurements with the actual station clock, discarding blanks."""
    table = pd.read_csv(BytesIO(body), dtype=str, keep_default_na=False)
    if tuple(table.columns) != COLUMNS:
        raise ValueError("Unexpected COOP schema")
    reg = inventory()[0]
    lookup = {site[1]: j for j, site in enumerate(reg) if site[0] == state}
    table["site"] = table["nwsli"].map(lookup)
    keep = table["site"].notna() & table["time"].ne("")
    table = table.loc[keep].copy().reset_index(drop=True)
    if not len(table):
        return np.empty(0, FORMAT)
    local = pd.to_datetime(table["date"] + " " + table["time"], format="%Y-%m-%d %I %p", errors="coerce")
    times = np.full(len(table), -1, np.int64)
    zones = table["site"].map(lambda j: reg[int(j)][4])
    for zone in zones.unique():
        rows = zones == zone
        utc = local[rows].dt.tz_localize(zone, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        times[rows] = utc.to_numpy(dtype="datetime64[s]").astype(np.int64) // 3600
    table["stamp"] = times
    table = table[(times > 0) & ~table.duplicated(["site", "stamp"], keep=False)].copy()
    result = np.empty(len(table), dtype=FORMAT)
    result["time"] = table["stamp"].to_numpy()
    result["site"] = table["site"].to_numpy()

    def clean(name: str, limit: float) -> np.ndarray:
        values = pd.to_numeric(table[name], errors="coerce").to_numpy(np.float32)
        return np.where(
            (values < 0) | (values > limit), np.nan, np.where(values == np.float32(0.0001), 0, values)
        )

    result["water"] = clean("precip", 30)
    result["depth"] = clean("snowd_inch", 80)
    return result


def snapshots(raw: np.ndarray, times: np.ndarray, count: int) -> np.ndarray:
    """Derive depth, fractional cover and rain per reporting day over 1, 7, and 21 days."""
    if not len(times) or np.any(times % STEP) or not np.all(np.diff(times) == STEP):
        raise ValueError("Expected consecutive UTC snapshots")
    data = raw[(raw["time"] <= times[-1] - DELAY) & (raw["time"] > times[0] - DELAY - 24 * (WINDOW + 1))]
    data = np.sort(data, order=["site", "time"])
    if len(data):
        valid_day = (np.diff(data["site"]) == 0) & (np.diff(data["time"]) == 24)
        data["water"][~np.r_[False, valid_day]] = np.nan
    # Use the last report per station. Sorting by station then time handles
    # daylight-saving changes without counting a daily total twice.
    per_day = 24 // STEP
    start = times[0] - 24 * (WINDOW - 1)
    length = len(times) + (WINDOW - 1) * per_day
    rows = np.full((length, count), -1, np.int32)
    slot = (data["time"] + DELAY + STEP - 1 - start) // STEP
    index = np.arange(len(data), dtype=np.int32)
    for offset in range(per_day):
        take = (slot + offset >= 0) & (slot + offset < length)
        np.maximum.at(rows, (slot[take] + offset, data["site"][take]), index[take])
    water = np.full((length, count), np.nan, np.float32)
    have = rows >= 0
    water[have] = data["water"][rows[have]]
    rows = rows[-len(times) :]
    depth = np.full(rows.shape, np.nan, np.float32)
    observed = rows >= 0
    depth[observed] = data["depth"][rows[observed]]
    result = np.empty((*rows.shape, 6), np.float32)
    result[..., 0] = np.log1p(np.minimum(depth, 48))
    result[..., 1] = np.where(np.isfinite(depth), depth >= 0.5, np.nan)
    result[..., 2] = water[-len(times) :]
    result[..., 5] = np.nan
    have = np.isfinite(depth)
    result[..., 5][have] = np.broadcast_to(times[:, None], rows.shape)[have] - data["time"][rows[have]]

    for days, channel in ((7, 3), (WINDOW, 4)):
        # Accumulate only reports that were already available at the cutoff.
        totals = np.zeros_like(depth)
        valid = np.zeros_like(depth)
        for day in range(days):
            stop = length - day * per_day
            part = water[stop - len(times) : stop]
            totals += np.nan_to_num(part)
            valid += np.isfinite(part)
        result[..., channel] = np.where(valid >= days * 2 / 3, totals / np.maximum(valid, 1), np.nan)
    return result


def archive(year: int) -> Path:
    signature = inventory()[2]
    path = DIRECTORY / f"ground-v{VERSION}-{year}.npz"
    if path.is_file():
        return path
    pieces = []
    for state in STATES:
        for y in (year - 1, year):
            source = DIRECTORY / f"{state}_{y}.csv"
            if not source.exists() and y < 2020:
                continue
            pieces.append(parse(source.read_bytes(), state))
    start = hour(datetime(year, 1, 1, tzinfo=UTC))
    stop = hour(datetime(year + 1, 1, 1, tzinfo=UTC))
    times = np.arange(start, stop, STEP)
    values = snapshots(np.concatenate(pieces), times, len(inventory()[0]))
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez(file, start=start, signature=signature, observations=values)
    temp.replace(path)
    LOG.info("%d coverage %s", year, np.median(np.isfinite(values).sum(1), 0))
    return path


@lru_cache(maxsize=2)
def historical(year: int) -> np.ndarray:
    with np.load(archive(year), allow_pickle=False) as f:
        if str(f["signature"]) != inventory()[2]:
            raise ValueError("Changed volunteer network")
        return f["observations"]


def fetch_hours(times: np.ndarray) -> np.ndarray:
    if not len(times):
        raise ValueError("Invalid observation interval")
    result = np.full((len(times), len(inventory()[0]), 6), np.nan, np.float32)
    for year in range(instant(times.min()).year, instant(times.max()).year + 1):
        start = hour(datetime(year, 1, 1, tzinfo=UTC))
        stop = hour(datetime(year + 1, 1, 1, tzinfo=UTC))
        take = (times >= start) & (times < stop)
        result[take] = historical(year)[(times[take] - start) // STEP]
    return result


def thin(seed: np.ndarray, now: int, mode: str) -> np.ndarray:
    if mode == "full":
        return seed
    if mode not in ("train", "sparse"):
        raise ValueError("Unexpected ground network mode")
    rng = np.random.default_rng(9137 + int(now) // STEP)
    count = np.isfinite(seed[:, 0]).sum()
    exposure = min(1, SPARSE_DEPTHS / max(1, count))
    fraction = rng.uniform(0.75 * exposure, 1.0) if mode == "train" else exposure
    selected = seed.copy()
    selected[rng.random(len(selected)) > fraction] = np.nan
    return selected


def kernel(points: np.ndarray, radius: float, k: int) -> csr_matrix:
    sites = inventory()[1]
    dist, q = cKDTree(xy(sites)).query(xy(points), k=k)
    weight = np.exp(-0.5 * (dist / radius) ** 2)
    weight *= (1 - (dist / dist[:, -1:].clip(1)) ** 2) ** 2
    return csr_matrix(
        (weight.ravel().astype(np.float32), q.ravel(), np.arange(0, q.size + 1, k)),
        shape=(len(points), len(sites)),
    )


def average(matrix: csr_matrix, data: np.ndarray, support: float) -> tuple[np.ndarray, np.ndarray]:
    """A missing report contributes neither a zero depth nor a rain-free day."""
    n, sites, channels = data.shape
    packed = data.transpose(1, 0, 2).reshape(sites, -1)
    mass = matrix @ np.isfinite(packed).astype(np.float32)
    values = (matrix @ np.nan_to_num(packed)) / np.maximum(mass, 0.01)
    confidence = (mass / support).clip(0, 1)
    shape = (-1, n, channels)
    return values.reshape(shape).transpose(1, 0, 2), confidence.reshape(shape).transpose(1, 0, 2)


def live_part(session: requests.Session, state: str, start: date, end: date) -> np.ndarray:
    """Fetch the raw IEM COOP fields, respecting the calendar-year request limit."""
    segments = []
    for year in range(start.year, end.year + 1):
        params = {
            "network": f"{state}_COOP",
            "stations": "_ALL",
            "what": "download",
            "delim": "comma",
            "sts": max(start, date(year, 1, 1)).isoformat(),
            "ets": min(end, date(year, 12, 31)).isoformat(),
        }
        with session.get(
            BASE + "/cgi-bin/request/coopobs.py", params=params, headers=AGENT, timeout=(4, 10)
        ) as response:
            response.raise_for_status()
            segments.append(parse(response.content, state))
        time.sleep(0.6)
    return np.concatenate(segments)


def sufficient(stations: dict[str, int]) -> bool:
    """Require a distributed network at least as dense as the sparse replay.

    The original four-state floor would require 22 explicit snow depths in
    DC or Delaware alone. Keep that rule only on the original regional grid.
    """
    depth = sum(stations.values())
    if not NATIONAL:
        return depth >= 180 and min(stations.values()) >= 22
    return depth >= SPARSE_DEPTHS and sum(n > 0 for n in stations.values()) >= 24


def current(now: int, refresh: bool = True) -> tuple[np.ndarray | None, dict]:
    """The whole six-hour cycle uses the same observation cutoff; outages are explicit."""
    slot = now // STEP * STEP
    if slot > hour(datetime.now(UTC)):
        raise ValueError("Future ground observations")
    stamp = instant(slot)
    reg, _, signature = inventory()
    file = LIVE / stamp.strftime("%Y%m%d%H.npz")
    report = {"cycle": stamp.isoformat(), "through": instant(slot - DELAY).isoformat()}
    if file.exists():
        try:
            with np.load(file, allow_pickle=False) as saved:
                if (
                    str(saved["signature"]) != signature
                    or int(saved["slot"]) != slot
                    or int(saved["version"]) != VERSION
                ):
                    raise ValueError("Incompatible ground cache")
                obs = saved["data"]
                if obs.shape != (len(reg), 6) or obs.dtype != np.float32 or np.isinf(obs).any():
                    raise ValueError("Invalid ground cache")
                times = obs[np.isfinite(obs[:, 0]), 5]
                if not np.all((times >= DELAY) & (times < DELAY + 24)):
                    raise ValueError("Invalid ground report age")
                return obs, dict(report, **json.loads(str(saved["counts"])))
        except (ValueError, OSError, KeyError, EOFError, BadZipFile) as exc:
            LOG.warning("Discarding invalid ground cache: %.160s", exc)
    if not refresh:
        return None, report
    start = instant(slot - (WINDOW + 2) * 24 - DELAY).date()
    end = instant(slot - DELAY).date()
    pieces = []
    with requests.Session() as api:
        for state in STATES:
            try:
                pieces.append(live_part(api, state, start, end))
            except (ValueError, OSError, KeyError, TypeError, requests.RequestException) as exc:
                LOG.warning("COOP %s unavailable: %.180s", state, exc)
    if not pieces:
        return None, report
    values = snapshots(np.concatenate(pieces), np.array([slot]), len(reg))[0]
    by_state = np.array([s[0] for s in reg])
    counts = {
        "depth": int(np.isfinite(values[:, 0]).sum()),
        "gauges": int(np.isfinite(values[:, 2]).sum()),
        "stations": {s: int(np.isfinite(values[by_state == s, 0]).sum()) for s in STATES},
    }
    report.update(counts)
    if not sufficient(counts["stations"]):
        LOG.warning("Insufficient ground coverage %s", report)
        return None, report
    LIVE.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(".partial")
    with tmp.open("wb") as out:
        np.savez(
            out, signature=signature, version=VERSION, slot=slot, counts=json.dumps(counts), data=values
        )
    tmp.replace(file)
    return values, report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=2020)
    parser.add_argument("--last", type=int, default=2025)
    args = parser.parse_args()
    for y in range(args.first, args.last + 1):
        archive(y)
