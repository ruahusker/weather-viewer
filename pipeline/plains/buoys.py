"""Use direct, moored NDBC barometer, thermometer, dew-point and wind reports.

Rounded-up observation hours are right-closed. Withhold an additional hour,
including during historical replay. Do not read wave estimates, calculated
pressure tendencies or coastal and Great Lakes pressure reductions.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import logging
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import requests

from .archive import ROOT
from .observations import hour, instant

LOG = logging.getLogger(__name__)
STATIONS = {
    "42001": (25.922, -89.638),
    "42002": (25.950, -93.780),
    "42019": (27.908, -95.343),
    "42020": (26.970, -96.679),
    "42035": (29.235, -94.410),
    "42055": (22.140, -94.112),
    "46001": (56.296, -148.027),
    "46002": (42.560, -130.523),
    "46005": (46.147, -131.077),
    "46006": (40.730, -137.420),
    "46013": (38.235, -123.317),
    "46022": (40.716, -124.540),
    "46029": (46.148, -124.508),
    "46047": (32.418, -119.535),
    "46059": (38.067, -129.895),
    "46066": (52.776, -154.992),
    "46078": (55.561, -152.599),
    "46083": (58.276, -138.024),
    "46085": (55.840, -142.895),
    "46089": (45.928, -125.815),
}
BASE = "https://www.ndbc.noaa.gov/data/"
FOLDER = ROOT / "ndbc" / "v1"
LAGS = (0, 6, 12, 24)
OBSERVED = ("PRES", "ATMP", "DEWP", "WDIR", "WSPD")
BOUNDS = ((900, 1060), (-45, 45), (-50, 40), (0, 360), (0, 65))
SITES = len(STATIONS)
CHANNELS = len(OBSERVED)
SPAN = max(LAGS) + 3
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
SIGNATURE = hashlib.sha256(repr((STATIONS, OBSERVED, BOUNDS, LAGS)).encode()).hexdigest()


def parse(raw: bytes) -> pd.DataFrame:
    """Hourly sensor means. Average vector components, never wind directions."""
    if len(raw) > 20_000_000:
        raise ValueError("Unexpected buoy data length")
    columns = raw.split(b"\n", 1)[0].decode("ascii").strip().lstrip("#").split()
    if columns[:5] != ["YY", "MM", "DD", "hh", "mm"] or not set(OBSERVED).issubset(columns):
        raise ValueError("Unexpected NDBC station report")
    source = pd.read_csv(
        io.BytesIO(raw),
        sep=r"\s+",
        comment="#",
        names=columns,
        na_values=["MM"],
        usecols=[*columns[:5], *OBSERVED],
    )
    clock = dict(
        zip(("year", "month", "day", "hour", "minute"), (source[c] for c in columns[:5]), strict=True)
    )
    stamp = pd.to_datetime(clock, utc=True, errors="coerce")
    data = source[list(OBSERVED)].apply(pd.to_numeric, errors="coerce")
    for name, (lo, hi) in zip(OBSERVED, BOUNDS, strict=True):
        data[name] = data[name].where(data[name].between(lo, hi))
    data["DEWP"] = data["DEWP"].mask(data["DEWP"] > data["ATMP"] + 1)
    angle = np.deg2rad(data["WDIR"])
    data["u"] = -data["WSPD"] * np.sin(angle)
    data["v"] = -data["WSPD"] * np.cos(angle)
    fields = data[["PRES", "ATMP", "DEWP", "u", "v"]]
    return fields.groupby(stamp.dt.ceil("h")).mean()


def fetch(session: requests.Session, path: str) -> pd.DataFrame | None:
    """Cache unmodified annual and monthly station observations for reconstruction."""
    local = FOLDER / path
    if not local.is_file():
        time.sleep(0.60)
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


def partial(session: requests.Session, year: int, mooring: str) -> pd.DataFrame | None:
    """Collect a current year missing from the annual archive, oldest months first."""
    now = datetime.now(UTC)
    parts = []
    for month in range(1, now.month + 1):
        name = f"stdmet/{MONTHS[month - 1]}/{mooring}"
        portion = None
        if month < now.month:
            portion = fetch(session, name + f"{month:x}{year}.txt.gz")
            if portion is None and month == now.month - 1:
                portion = fetch(session, name + ".txt")
        if month == now.month:
            portion = fetch(session, f"realtime2/{mooring}.txt")
        if portion is not None:
            parts.append(portion.loc[portion.index.year == year])
    if not parts:
        return None
    result = pd.concat(parts)
    return result[~result.index.duplicated(keep="first")]


def archive(year: int) -> None:
    """Pack one year, keeping outages and individual missing variables explicit."""
    index = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", inclusive="left", freq="h", tz="UTC")
    data = np.full((len(index), SITES, CHANNELS), np.nan, np.float32)
    with requests.Session() as session:
        for i, site in enumerate(STATIONS):
            block = fetch(session, f"historical/stdmet/{site}h{year}.txt.gz")
            if block is None and year == datetime.now(UTC).year:
                block = partial(session, year, site)
            if block is not None:
                data[:, i] = block.reindex(index).to_numpy()
            LOG.info("Buoy %s %s, observed hours %s", year, site, np.isfinite(data[:, i]).sum(0))
    if (np.isfinite(data[..., 0]).any(0)).sum() < 10:
        raise ValueError("No usable buoy archive")
    dest = FOLDER / f"{year}.npz"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, signature=SIGNATURE, observations=data, first=hour(index[0]))
    tmp.replace(dest)


def history(start: int, end: int) -> np.ndarray:
    """Read a half-open time interval, strictly by station and hour."""
    rows = np.full((end - start, SITES, CHANNELS), np.nan, np.float32)
    for year in range(instant(start).year, instant(end - 1).year + 1):
        with np.load(FOLDER / f"{year}.npz", allow_pickle=False) as f:
            if str(f["signature"]) != SIGNATURE:
                raise ValueError("Incompatible buoy archive")
            first = int(f["first"])
            data = f["observations"]
            lower, upper = max(first, start), min(first + len(data), end)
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
                LOG.warning("Buoy retrieval cutoff reached")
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
                LOG.warning("Buoy %s unavailable: %s", station, exc)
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
    args.add_argument("--first", type=int, default=2020)
    args.add_argument("--last", type=int, default=2026)
    options = args.parse_args()
    for yr in range(options.first, options.last + 1):
        archive(yr)
