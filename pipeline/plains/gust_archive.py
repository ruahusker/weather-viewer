"""Hourly maxima from NOAA ASOS Page 1 one-minute wind observations.

NCEI DSI-6405 stores a local **standard** date, both local and UTC clock,
two-minute wind and the strongest short-period wind speed each minute.
Use (H-1,H] in UTC. Require 60 distinct readings. A missing, conflicting
or suspect minute makes the hour unavailable, including across file edges.
Only training and verification targets come from this delayed archive.
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import io
import logging
import random
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests

from .archive import AGENT, BASE, ROOT, STATES, catalog
from .coverage import NATIONAL, REGIONAL_STATES
from .observations import KT_MPH, hour

LOG = logging.getLogger(__name__)
ARCHIVE = "https://www.ncei.noaa.gov/data/automated-surface-observing-system-one-minute-pg1/access"
DIRECT = ROOT / "minute_wind" / "v2"
FOLDER = ROOT / "minute_wind" / "iem-v1"
MISSING = -1


def decode(raw: bytes, station: str, year: int, month: int) -> tuple[np.ndarray, np.ndarray]:
    """Resolve midnight rollovers and duplicates before aggregating the strongest measured wind."""
    if not re.fullmatch(r"K[A-Z0-9]{3}", station):
        raise ValueError("Unexpected station identifier")
    key = station.encode("ascii")
    period = f"{year:04d}{month:02d}".encode("ascii")
    days = calendar.monthrange(year, month)[1]
    first = hour(datetime(year, month, 1, tzinfo=UTC))
    minutes = np.full((days * 24 + 8) * 60, MISSING, np.int16)
    # Zero is calm. Reject implausible values, malformed times, and mismatched records.
    for row in raw.splitlines():
        if len(row) < 89 or row[5:9] != key or row[13:19] != period:
            continue
        stamp = row[19:29]
        if not stamp.isdigit():
            continue
        day, local, minute, utc = int(stamp[:2]), int(stamp[2:4]), int(stamp[4:6]), int(stamp[6:8])
        if day < 1 or day > days or max(local, utc) > 23 or minute > 59 or int(stamp[8:]) != minute:
            continue
        # Page 1 uses local standard time all year.
        offset = (utc - local) % 24
        if offset not in ((5, 6, 7, 8) if NATIONAL else (6, 7)):
            continue
        # Some Page 1 records have an over-width bracketed sensor value
        # (e.g. KAAO on 2022-03-21 at 03:51 UTC). Shift all four wind
        # fields together or two digits of wind direction can become a gust.
        end = row.rfind(b"]", 29, 60)
        shift = 0 if end == -1 else end - 41
        if not 0 <= shift <= 6 or len(row) < 89 + shift:
            continue
        words = row[69 + shift : 89 + shift]
        if not words[9:10].isdigit() or not words[19:20].isdigit():
            continue
        mean, gust = words[5:10].strip(), words[15:20].strip()
        if not mean.isdigit() or not gust.isdigit():
            continue
        a, peak = int(mean), int(gust)
        if a > 110 or peak > 145 or a > peak + 5:
            continue
        i = ((day - 1) * 24 + local + offset) * 60 + minute - 1
        if minutes[i] == MISSING:
            minutes[i] = peak
        elif minutes[i] != peak:
            minutes[i] = -2
    slots = minutes.reshape(-1, 60)
    keep = np.nonzero(slots.min(axis=1) >= 0)[0]
    return (first + keep + 1).astype(np.int32), slots[keep].max(axis=1).astype(np.int16)


def fetch(session: requests.Session, url: str, pace: float = 1.6) -> bytes:
    """Use a single connection with pacing, exponential backoff and bounded file sizes."""
    for attempt in range(4):
        start = time.monotonic()
        try:
            with session.get(url, headers=AGENT, timeout=(12, 60), stream=True) as response:
                if response.status_code == 429:
                    retry = response.headers.get("Retry-After", "")
                    time.sleep(int(retry) if retry.isdigit() else 120)
                response.raise_for_status()
                chunks = bytearray()
                for block in response.iter_content(chunk_size=65536):
                    chunks.extend(block)
                    if len(chunks) > 25 * 2**20:
                        raise ValueError("Unexpected ASOS file size")
                return bytes(chunks)
        except requests.RequestException as exc:
            if attempt == 3 or (exc.response is not None and exc.response.status_code in (403, 404)):
                raise
            LOG.warning("ASOS retry %s after %s", url, exc)
            time.sleep(4 * 2**attempt)
        finally:
            time.sleep(max(0.0, pace - (time.monotonic() - start)))
    raise RuntimeError("ASOS download failed")


def gather(first: int, last: int) -> None:
    """Store reduced labels and raw source digests, keeping archived years separate."""
    sites = {"K" + x["id"] for x in catalog()["surface"] if x["state"] in STATES}
    rng = random.Random(89251)
    months = [
        (year, m)
        for year in range(first, last + 1)
        for m in range(1, 13)
        if (year, m) >= (2020, 4) and (year, m) <= (datetime.now(UTC).year, datetime.now(UTC).month)
    ]
    rng.shuffle(months)
    pending = []
    with requests.Session() as session:
        for year, month in months:
            stamp = f"{year:04d}{month:02d}"
            root = DIRECT / stamp
            root.mkdir(parents=True, exist_ok=True)
            listing = root / "index.html"
            url = f"{ARCHIVE}/{year}/{month:02d}/"
            if not listing.is_file():
                body = fetch(session, url)
                if b"asos-1min-pg1-K" not in body:
                    raise ValueError(f"No Page 1 data at {url}")
                tmp = listing.with_suffix(".tmp")
                tmp.write_bytes(body)
                tmp.replace(listing)
            stations = set(
                re.findall(r"asos-1min-pg1-(K[A-Z0-9]{3})-" + stamp + r"\.dat", listing.read_text())
            )
            for site in sorted(sites & stations):
                path = root / (site + ".npz")
                if not path.is_file():
                    pending.append((path, site, year, month, f"{url}asos-1min-pg1-{site}-{stamp}.dat"))
        rng.shuffle(pending)
        LOG.info("Reading %d station months from NCEI", len(pending))
        errors = 0
        for i, (path, site, year, month, url) in enumerate(pending, 1):
            try:
                raw = fetch(session, url)
                if b"<html" in raw[:256].lower() or len(raw) > 1000 and site.encode() not in raw[:1000]:
                    raise ValueError("Invalid Page 1 file")
                stamps, peaks = decode(raw, site, year, month)
                tmp = path.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        source=url,
                        sha256=hashlib.sha256(raw).hexdigest(),
                        hours=stamps,
                        knots=peaks,
                    )
                tmp.replace(path)
                if i <= 3 or i % 25 == 0 or i == len(pending):
                    LOG.info(
                        "%d/%d %s %s %d complete hours",
                        i,
                        len(pending),
                        path.parent.name,
                        site,
                        len(stamps),
                    )
            except (requests.RequestException, ValueError) as exc:
                LOG.warning("Unavailable %s (%s)", url, exc)
                errors += 1
                if errors >= 10 and errors > i // 12:
                    raise RuntimeError("Repeated ASOS errors. Check archive availability.") from exc
        LOG.info("Finished %d station months with %d skips", len(pending), errors)


def minute_labels(raw: bytes, site: str, start: int, end: int) -> tuple[np.ndarray, np.ndarray]:
    """Decode NCEI Page 1 via the IEM UTC CSV mirror. Never resample or fill missing minutes."""
    frame = pd.read_csv(
        io.BytesIO(raw),
        usecols=["station", "valid(UTC)", "sknt", "gust_sknt"],
        na_values=["M"],
        dtype={"station": str},
    )
    stamp = pd.to_datetime(frame["valid(UTC)"], format="%Y-%m-%d %H:%M", utc=True, errors="raise")
    minute = stamp.to_numpy(dtype="datetime64[m]").astype(np.int64) - 60 * start + 59
    wind, peak = frame["sknt"].to_numpy(), frame["gust_sknt"].to_numpy()
    if not (frame["station"].to_numpy() == site).all():
        raise ValueError("Mismatched ASOS station")
    size = (end - start) * 60
    good = (
        (minute >= 0)
        & (minute < size)
        & (wind >= 0)
        & (wind <= 110)
        & (peak >= 0)
        & (peak <= 145)
        & (peak == np.rint(peak))
        & (wind <= peak + 5)
    )
    times, values = minute[good], peak[good].astype(np.int16)
    lo, hi = np.full(size, 999, np.int16), np.full(size, MISSING, np.int16)
    np.minimum.at(lo, times, values)
    np.maximum.at(hi, times, values)
    slots = np.where(lo == hi, hi, MISSING).reshape(-1, 60)
    keep = np.where(slots.min(1) >= 0)[0]
    return (start + keep).astype(np.int32), slots[keep].max(1)


def sample_network(sites: list[dict], limit: int) -> list[str]:
    """Cover states first, then fill the largest gaps independent of wind data."""
    from .interpolation import xy
    from .records import coordinates

    if not limit or len(sites) <= limit:
        return [s["id"] for s in sites]
    points = xy(coordinates(sites))
    states = np.array([s["state"] for s in sites])
    chosen = set(np.flatnonzero(np.isin(states, REGIONAL_STATES)))
    for state in sorted(set(states) - set(REGIONAL_STATES)):
        indices = np.flatnonzero(states == state)
        loc = points[indices]
        chosen.add(indices[np.argmin(np.square(loc - loc.mean(0)).sum(1))])
    if len(chosen) > limit:
        raise ValueError("Not enough sites for the requested geographic coverage")
    gap = np.full(len(points), np.inf)
    for i in sorted(chosen):
        gap = np.minimum(gap, np.square(points - points[i]).sum(1))
    while len(chosen) < limit:
        far = np.argmax(gap)
        if not gap[far] > 0:
            raise ValueError("Not enough distinct sites")
        chosen.add(far)
        gap = np.minimum(gap, np.square(points - points[far]).sum(1))
    return [sites[i]["id"] for i in sorted(chosen)]


def mirror(first: int, last: int, limit: int = 0) -> None:
    """Use station half-years to keep request counts low. This archive is for offline labels only."""
    stations = sample_network(
        [s for s in catalog()["surface"] if s["state"] in STATES and s["asos"]], limit
    )
    pending = []
    for year in range(first, last + 1):
        for month in (1, 7):
            start = datetime(year, 4 if (year, month) == (2020, 1) else month, 1, tzinfo=UTC)
            end = datetime(year + int(month == 7), 1 if month == 7 else 7, 1, tzinfo=UTC)
            end = min(end, datetime(2026, 12, 20, tzinfo=UTC))
            if start >= end:
                continue
            for site in stations:
                dest = FOLDER / start.strftime("%Y%m") / f"K{site}.npz"
                if not dest.exists():
                    pending.append((start, end, site, dest))
    random.Random(9874).shuffle(pending)
    LOG.info("Reading %d half-year sets of ASOS minutes at %d airports", len(pending), len(stations))
    failures = 0
    with requests.Session() as session:
        for i, (start, end, site, dest) in enumerate(pending, 1):
            params = {
                "station": site,
                "tz": "UTC",
                "vars": "sknt,gust_sknt",
                "sample": "1min",
                "what": "download",
                "delim": "comma",
                "sts": (start - timedelta(minutes=59)).strftime("%Y-%m-%dT%H:%MZ"),
                "ets": end.strftime("%Y-%m-%dT%H:%MZ"),
            }
            url = BASE + "/cgi-bin/request/asos1min.py?" + urlencode(params)
            try:
                raw = fetch(session, url, pace=11)
                dates, winds = minute_labels(raw, site, hour(start), hour(end))
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".partial")
                with tmp.open("wb") as stream:
                    np.savez_compressed(
                        stream, source=url, sha256=hashlib.sha256(raw).hexdigest(), hours=dates, knots=winds
                    )
                tmp.replace(dest)
                LOG.info("%d/%d %s K%s %d complete hours", i, len(pending), start.date(), site, len(dates))
                failures = 0
            except (requests.RequestException, ValueError) as exc:
                LOG.warning("%s K%s unavailable: %s", start.date(), site, exc)
                failures += 1
                if failures >= 4:
                    raise RuntimeError("Repeated errors reading ASOS minutes") from exc


def maxima(start: int, end: int, ids: np.ndarray, root: Path = FOLDER) -> np.ndarray:
    """Return station targets for the half-open period. Never infer calm wind from missing data."""
    sites = catalog()["surface"]
    columns = {"K" + sites[i]["id"]: j for j, i in enumerate(ids)}
    values = np.full((end - start, len(ids)), np.nan, np.float32)
    for month in sorted(root.glob("??????")):
        if not month.name.isdigit():
            continue
        date = datetime.strptime(month.name, "%Y%m").replace(tzinfo=UTC)
        first = hour(date)
        if first >= end or first + 186 * 24 <= start:
            continue
        for path in sorted(month.glob("K???.npz")):
            if path.stem not in columns:
                continue
            with np.load(path, allow_pickle=False) as data:
                t, v = data["hours"], data["knots"]
            if np.any(np.diff(t) <= 0) or np.any((v < 0) | (v > 145)) or t.shape != v.shape:
                raise ValueError(f"Malformed one-minute aggregation {path}")
            keep = (t >= start) & (t < end)
            values[t[keep] - start, columns[path.stem]] = v[keep].astype(np.float32) * KT_MPH
    return values


def verified_maxima(start: int, end: int, ids: np.ndarray) -> np.ndarray:
    """Reject disagreeing copies of the same ASOS peak rather than combine them."""
    values = maxima(start, end, ids)
    if DIRECT.is_dir():
        direct = maxima(start, end, ids, DIRECT)
        conflict = np.isfinite(values) & np.isfinite(direct) & (values != direct)
        if conflict.any():
            LOG.warning("Excluding %d conflicting ASOS peak hours", int(conflict.sum()))
            values[conflict] = np.nan
    # Keep this documented exclusion reproducible without the optional NOAA
    # cross-check archive. The mirror reads a nearby 12 as the gust in Page 1
    # lines ending in FFF at KALO on 2025-07-29 04:20 and 04:21 UTC.
    t = hour(datetime(2025, 7, 29, 5, tzinfo=UTC))
    if start <= t < end:
        sites = catalog()["surface"]
        for j, i in enumerate(ids):
            if sites[i]["id"] == "ALO":
                values[t - start, j] = np.nan
    return values


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=2020)
    parser.add_argument("--last", type=int, default=2026)
    parser.add_argument(
        "--direct", action="store_true", help="Collect original Page 1 files for cross-checking"
    )
    parser.add_argument(
        "--sites", type=int, default=0, help="Geographic sample of airports for minute labels"
    )
    args = parser.parse_args()
    if args.direct:
        gather(args.first, args.last)
    else:
        mirror(args.first, args.last, args.sites)
