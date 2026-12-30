"""Direct, moored Western Atlantic NDBC buoy reports (41xxx/44xxx) for Wave 2.

Covers Florida/Gulf Stream -> Cape Hatteras -> Mid-Atlantic -> Cape Cod ->
Georges Bank -> Gulf of Maine (18 stations). Reuses `buoys.parse` and causal
right-closed hour withholding identically to `pipeline/plains/buoys.py`, while
storing its archive separately under `ndbc/atlantic_v1` so live `r32` pins and
`buoys.py` stay 100% untouched.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .archive import ROOT
from .buoys import BASE, BOUNDS, CHANNELS, LAGS, MONTHS, OBSERVED, SPAN, parse
from .observations import hour, instant

LOG = logging.getLogger(__name__)
STATIONS = {
    "41002": (31.759, -74.936),
    "41004": (32.502, -79.099),
    "41008": (31.400, -80.866),
    "41009": (28.508, -80.185),
    "41010": (28.878, -78.467),
    "41013": (33.441, -77.764),
    "41025": (35.010, -75.454),
    "41048": (31.831, -69.573),
    "44005": (43.201, -69.127),
    "44007": (43.525, -70.140),
    "44008": (40.496, -69.250),
    "44009": (38.457, -74.702),
    "44011": (41.093, -66.589),
    "44013": (42.346, -70.651),
    "44014": (36.609, -74.842),
    "44017": (40.693, -72.049),
    "44025": (40.251, -73.164),
    "44027": (44.283, -67.300),
}
FOLDER = ROOT / "ndbc" / "atlantic_v1"
SITES = len(STATIONS)
SIGNATURE = hashlib.sha256(repr((STATIONS, OBSERVED, BOUNDS, LAGS)).encode()).hexdigest()


def fetch(session: requests.Session, path: str, folder: Path = FOLDER) -> pd.DataFrame | None:
    """Cache unmodified annual and monthly station observations for reconstruction."""
    local = folder / path
    if not local.is_file():
        time.sleep(0.45)
        response = session.get(BASE + path, timeout=(6, 40))
        if response.status_code == 404:
            return None
        response.raise_for_status()
        content = response.content
    else:
        content = local.read_bytes()
    raw = gzip.decompress(content) if content.startswith(b"\x1f\x8b") else content
    table = parse(raw)
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(".partial")
        tmp.write_bytes(content)
        tmp.replace(local)
    return table


def partial(session: requests.Session, year: int, mooring: str, folder: Path = FOLDER) -> pd.DataFrame | None:
    """Collect a current year missing from the annual archive, oldest months first."""
    now = datetime.now(UTC)
    parts = []
    for month in range(1, now.month + 1):
        name = f"stdmet/{MONTHS[month - 1]}/{mooring}"
        portion = None
        if month < now.month:
            portion = fetch(session, name + f"{month:x}{year}.txt.gz", folder=folder)
            if portion is None and month == now.month - 1:
                portion = fetch(session, name + ".txt", folder=folder)
        if month == now.month:
            portion = fetch(session, f"realtime2/{mooring}.txt", folder=folder)
        if portion is not None:
            parts.append(portion.loc[portion.index.year == year])
    if not parts:
        return None
    result = pd.concat(parts)
    return result[~result.index.duplicated(keep="first")]


def archive(year: int, folder: Path = FOLDER) -> None:
    """Pack one year, keeping outages and individual missing variables explicit."""
    index = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", inclusive="left", freq="h", tz="UTC")
    data = np.full((len(index), SITES, CHANNELS), np.nan, np.float32)
    with requests.Session() as session:
        for i, site in enumerate(STATIONS):
            try:
                block = fetch(session, f"historical/stdmet/{site}h{year}.txt.gz", folder=folder)
                if block is None and year == datetime.now(UTC).year:
                    block = partial(session, year, site, folder=folder)
            except (requests.RequestException, ValueError, OSError) as exc:
                LOG.warning("Atlantic buoy %s %s skipped: %s", year, site, exc)
                continue
            if block is not None:
                data[:, i] = block.reindex(index).to_numpy()
            LOG.info("Atlantic buoy %s %s, observed hours %s", year, site, np.isfinite(data[:, i]).sum(0).tolist())
    usable = int((np.isfinite(data[..., 0]).any(0)).sum())
    if usable < 10:
        raise ValueError(f"Only {usable} usable Atlantic buoys in {year}")
    dest = folder / f"{year}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, signature=SIGNATURE, observations=data, first=hour(index[0]))
    tmp.replace(dest)
    LOG.info("Saved %s (%d/%d stations with pressure)", dest, usable, SITES)


def available_years(folder: Path = FOLDER) -> list[int]:
    """Return sorted archived years present under `folder`."""
    if not folder.is_dir():
        return []
    years = []
    for p in sorted(folder.glob("*.npz")):
        if len(p.stem) == 4 and p.stem.isdigit():
            years.append(int(p.stem))
    return years


def history(start: int, end: int, folder: Path = FOLDER) -> np.ndarray:
    """Read a half-open time interval, filling unarchived years with NaN."""
    rows = np.full((end - start, SITES, CHANNELS), np.nan, np.float32)
    for year in range(instant(start).year, instant(end - 1).year + 1):
        path = folder / f"{year}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as f:
            if str(f["signature"]) != SIGNATURE:
                raise ValueError(f"Incompatible Atlantic buoy archive: {path}")
            first = int(f["first"])
            data = f["observations"]
            lower, upper = max(first, start), min(first + len(data), end)
            if upper > lower:
                rows[lower - start : upper - start] = data[lower - first : upper - first]
    return rows


def recent(now: int) -> tuple[np.ndarray, list[dict]]:
    """Read five-day station text files and discard everything after the input cutoff."""
    data = np.full((SPAN, SITES, CHANNELS), np.nan, np.float32)
    index = pd.date_range(instant(now - SPAN), periods=SPAN, freq="h")
    last = time.monotonic() + 28
    support = []
    with requests.Session() as session:
        for i, (station, (lat, lon)) in enumerate(STATIONS.items()):
            if time.monotonic() > last:
                LOG.warning("Atlantic buoy retrieval cutoff reached")
                break
            try:
                if i:
                    time.sleep(0.22)
                response = session.get(BASE + f"5day2/{station}_5day.txt", timeout=(2, 4))
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                data[:, i] = parse(response.content).reindex(index).to_numpy()
            except (
                requests.RequestException,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                OverflowError,
            ) as exc:
                LOG.warning("Atlantic buoy %s unavailable: %s", station, exc)
                continue
            rows = np.flatnonzero(np.isfinite(data[:, i, 0]))
            if len(rows) and rows[-1] >= SPAN - 3:
                j = int(rows[-1])
                support.append(
                    {
                        "id": station,
                        "lat": lat,
                        "lon": lon,
                        "age": SPAN - j,
                        "pressure_hpa": round(float(data[j, i, 0]), 1),
                    }
                )
    return data, support


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--first", type=int, default=2019)
    args.add_argument("--last", type=int, default=2026)
    options = args.parse_args()
    for yr in range(options.first, options.last + 1):
        archive(yr)
