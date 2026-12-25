"""Acquire recent instrument observations and build a time-safe forecast window."""

from __future__ import annotations

import io
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import requests

from .archive import AGENT, BASE, ROOT, asos_request, catalog
from .aviation import supplement as supplement_surface
from .canada import supplement
from .coverage import NATIONAL, REGIONAL_STATES, REGIONS
from .observations import (
    BALLOON_LAG,
    LEVELS,
    PROCESSED,
    SURFACE,
    UPPER,
    balloon_json,
    hour,
    instant,
    surface_rows,
)
from .records import LAGS, UPPER_LAGS, Window, target_ids

LOG = logging.getLogger(__name__)
LIVE = ROOT / "live"


def obs_path(key: str, timestamp: int) -> Path:
    return LIVE / key / instant(timestamp).strftime("%Y%m%d%H.npy")


def cached(key: str, timestamp: int, shape: tuple[int, ...]) -> np.ndarray:
    """Treat a truncated or incompatible cache entry as absent for refetch."""
    path = obs_path(key, timestamp)
    if path.is_file():
        try:
            with path.open("rb") as source:
                result = np.load(source, allow_pickle=False)
            if not isinstance(result, np.ndarray):
                result.close()
                raise TypeError("Expected a single array")
            if result.shape != shape or result.dtype.kind != "f" or np.isinf(result).any():
                raise ValueError("Incompatible observation file")
            return result
        except (ValueError, TypeError, EOFError, OSError, BadZipFile) as exc:
            LOG.warning("Ignoring unreadable observation %s: %s", path, exc)
    return np.full(shape, np.nan, dtype=np.float32)


def merge(key: str, timestamp: int, values: np.ndarray) -> None:
    """Keep the latest reported values without erasing earlier complete reports."""
    path = obs_path(key, timestamp)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        old = cached(key, timestamp, values.shape)
        values = np.where(np.isfinite(values), values, old)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, values.astype(np.float32))
    tmp.replace(path)


def _seed_archive(now: int) -> None:
    """Fill cold-start gaps with the same station reports already on disk."""
    for year in {instant(now - 48).year, instant(now).year}:
        path = PROCESSED / f"surface-{year}.npy"
        if not path.is_file():
            continue
        try:
            annual = np.load(path, mmap_mode="r", allow_pickle=False)
            if annual.ndim != 3 or annual.shape[1:] != (len(catalog()["surface"]), len(SURFACE)):
                raise ValueError("Incompatible archive")
        except (ValueError, EOFError, AttributeError, OSError, BadZipFile) as exc:
            LOG.warning("Skipping unreadable archive %s: %s", path, exc)
            continue
        start = hour(datetime(year, 1, 1, tzinfo=UTC))
        for h in range(max(start, now - 48), min(now + 1, start + len(annual))):
            row = annual[h - start]
            if np.isfinite(row[:, 0]).sum() > len(row) * 0.62:
                dest = obs_path("surface", h)
                if dest.exists():
                    row = np.where(np.isfinite(cached("surface", h, row.shape)), np.nan, row)
                if np.isfinite(row).any():
                    merge("surface", h, row)


def fetch_surface(session: requests.Session, now: int, sites: list[dict]) -> None:
    """One short hourly request. The all-station service permits up to 24 h."""

    def absent(stamp: int) -> bool:
        row = cached("surface", stamp, (len(sites), len(SURFACE)))
        return np.isfinite(row[:, 0]).sum() < 0.62 * len(sites)

    if any(absent(now - i) for i in LAGS[1:]):
        _seed_archive(now)
    missing = [i for i in range(49) if absent(now - i)]
    oldest = max([2, *missing])
    # Fetch only required windows. Spread cold-start requests across time.
    for latest in range(0, oldest + 1, 24):
        if latest and not any(latest <= i < latest + 24 for i in missing):
            continue
        if latest:
            time.sleep(6)
        end = instant(now - latest) + timedelta(minutes=1)
        start = instant(now - min(latest + 24, oldest + 1)) + timedelta(minutes=1)
        try:
            with session.get(
                f"{BASE}/cgi-bin/request/asos.py",
                params=asos_request([], start, end),
                headers=AGENT,
                timeout=(8, 90),
            ) as response:
                response.raise_for_status()
                if not response.content.startswith(b"station,valid,"):
                    raise ValueError("Unexpected ASOS payload")
                stamps, index, values = surface_rows(io.BytesIO(response.content), sites)
                for h in np.unique(stamps):
                    if not now - oldest <= h <= now:
                        continue
                    match = stamps == h
                    reports = np.full((len(sites), len(SURFACE)), np.nan, np.float32)
                    reports[index[match]] = values[match]
                    if np.isfinite(reports[:, 0]).sum() > 0.62 * len(sites):
                        merge("surface", int(h), reports)
        except (requests.RequestException, ValueError, KeyError) as exc:
            LOG.warning("ASOS ending %s unavailable: %.180s", end, exc)
            break


def fetch_balloons(session: requests.Session, now: int, sites: list[dict]) -> None:
    """Use the latest eligible release plus two prior cycles."""
    issue = (now - BALLOON_LAG) // 12 * 12
    for idx in UPPER_LAGS:
        stamp = int(issue - 12 * idx)
        path = obs_path("balloons", stamp)
        if path.exists():
            prior = cached("balloons", stamp, (len(sites), len(LEVELS), len(UPPER)))
            enough = np.isfinite(prior[:, LEVELS.index(500), 0]).sum() >= (55 if NATIONAL else 33)
            received_canada = (
                np.isfinite(prior[[s["country"] == "CA" for s in sites], LEVELS.index(500), 0]).sum() >= 3
            )
            if enough and (idx > 0 or received_canada or now - issue >= 6):
                continue
        try:
            with session.get(
                f"{BASE}/json/raob.py",
                params={"ts": instant(stamp).strftime("%Y-%m-%dT%H:%M:%SZ")},
                headers=AGENT,
                timeout=(8, 25),
            ) as response:
                response.raise_for_status()
                obs = balloon_json(response.json(), sites, stamp)
                if idx == 0:
                    added = supplement(session, sites, instant(stamp), obs)
                    LOG.info("Added %d Canadian balloon profiles", added)
                if np.isfinite(obs).any():
                    merge("balloons", stamp, obs)
        except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
            LOG.warning("RAOB %s unavailable: %.180s", instant(stamp), exc)
        time.sleep(0.6)


def check_coverage(window: Window, sites: list[dict]) -> dict:
    """Refuse to replace a good forecast with old or geographically sparse inputs."""
    s, a = window.surface[0], window.upper[0]
    ids = target_ids(sites, in_state=True)
    good = np.isfinite(s[..., 0]) & np.isfinite(s[..., 1])
    upper = np.isfinite(a[:, :, LEVELS.index(500), 0])
    if (
        good[0].sum() < len(sites) * 0.62
        or good[0, ids].sum() < len(ids) * 0.70
        or good[1:, ids].mean() < 0.55
        or upper[0].sum() < (40 if NATIONAL else 15)
        or upper[0, :12].sum() < 5
    ):
        raise ValueError(
            f"Sparse observations: {good[0].sum()} surface, "
            f"{good[0, ids].sum()} in states, {upper[0].sum()} balloons"
        )
    # Small states and DC have too few nearby airport reports to check alone.
    areas = REGIONS if NATIONAL else REGIONAL_STATES
    for state in areas:
        region = [i for i in ids if sites[i]["state"] in state.split()]
        if good[0, region].mean() < 0.5:
            raise ValueError(f"Insufficient reports for {state}")
    return {
        "surface": int(good[0].sum()),
        "regional": int(good[0, ids].sum()),
        "gauges": int(np.isfinite(s[0, ids, 8]).sum()),
        "balloons": int(upper[0].sum()),
        "balloon_cycle": instant(window.hours[0] - window.age[0]).isoformat(),
        "updated": datetime.now(UTC).isoformat(),
    }


def collect(now: int, refresh: bool = True) -> tuple[Window, dict]:
    """Get the data, then reopen only arrays at eligible observation times."""
    if now > hour(datetime.now(UTC)):
        raise ValueError("Future initialization time")
    s = catalog()
    added = 0
    if refresh:
        with requests.Session() as session:
            fetch_surface(session, now, s["surface"])
            existing = cached("surface", now, (len(s["surface"]), len(SURFACE)))
            try:
                extra = supplement_surface(session, now, s["surface"], existing)
                added = int(np.isfinite(extra[:, 0]).sum())
                if added:
                    merge("surface", now, extra)
                    LOG.info("Added %d routine METARs from NOAA AWC", added)
            except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
                LOG.warning("AWC supplement unavailable: %.180s", exc)
            fetch_balloons(session, now, s["balloons"])

    station = np.stack([cached("surface", now - lag, (len(s["surface"]), len(SURFACE))) for lag in LAGS])
    cycle = (now - BALLOON_LAG) // 12 * 12
    radio = np.stack(
        [
            cached("balloons", cycle - 12 * i, (len(s["balloons"]), len(LEVELS), len(UPPER)))
            for i in UPPER_LAGS
        ]
    )
    window = Window(np.array([now]), station[None], radio[None])
    return window, dict(check_coverage(window, s["surface"]), awc_added=added)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _, stats = collect(hour(datetime.now(UTC)))
    LOG.info("%s", json.dumps(stats))
