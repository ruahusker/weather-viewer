"""r37 shadow observations. NDBC moorings and timestamped NOAA MADIS maritime reports.

Only directly reported pressure and wind fields are read. No MADIS analyses,
model-dependent QC, 10 m equivalent winds, or pressure tendency products.
All historical NDBC inputs have an additional hour withheld.
"""

from __future__ import annotations

import gzip
import io
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import requests
from scipy.io import netcdf_file

LOG = logging.getLogger(__name__)
MARITIME = "https://madis-data.ncep.noaa.gov/madisPublic1/data/point/maritime/netcdf/"
# Pacific stations are independent of the fixed input order of the deployed networks.
SITES = {
    "46002": (42.56, -130.52),
    "46005": (46.15, -131.08),
    "46006": (40.73, -137.42),
    "46011": (34.94, -121.00),
    "46013": (38.23, -123.32),
    "46014": (39.22, -123.98),
    "46015": (42.75, -124.84),
    "46022": (40.72, -124.54),
    "46025": (33.76, -119.08),
    "46026": (37.75, -122.84),
    "46027": (41.84, -124.38),
    "46028": (35.76, -121.90),
    "46029": (46.15, -124.51),
    "46041": (47.35, -124.74),
    "46042": (36.79, -122.41),
    "46047": (32.42, -119.54),
    "46050": (44.68, -124.54),
    "46053": (34.25, -119.84),
    "46054": (34.27, -120.47),
    "46059": (38.07, -129.90),
    "46069": (33.66, -120.23),
    "46086": (32.5, -118.03),
    "46089": (45.93, -125.82),
    "46092": (36.75, -122.03),
}
# Fixed spatial holdouts, excluded from input histories and cycling.
BLIND = ("46011", "46042", "46069", "46014", "46041")
DTYPE = np.dtype(
    [
        ("station", "U12"),
        ("kind", "U10"),
        ("time", "i8"),
        ("received", "i8"),
        ("lat", "f8"),
        ("lon", "f8"),
        ("p", "f4"),
        ("u", "f4"),
        ("v", "f4"),
    ]
)


def normalize_id(station: str) -> str:
    """MADIS may send a five-digit mooring ID in seven-digit WMO form."""
    if len(station) == 7 and station.startswith("4600") and station.isdecimal():
        return "46" + station[-3:]
    return station


def eligible(reports: np.ndarray, issue: int, age: int = 3 * 3600) -> np.ndarray:
    """Select only what could have been seen, using both source clocks."""
    ok = (
        (reports["received"] <= issue)
        & (reports["time"] <= reports["received"])
        & (reports["time"] > issue - age)
    )
    return reports[ok]


def decode_maritime(raw: bytes, cutoff: datetime) -> np.ndarray:
    """Decode the raw point file, preserving ship positions at observation time."""
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
        content = stream.read(32 << 20)
    if len(content) >= 32 << 20:
        raise ValueError("Oversized maritime file")
    with netcdf_file(io.BytesIO(content), "r", mmap=False) as nc:
        v = nc.variables
        if (
            v["seaLevelPress"].units != b"pascal"
            or v["windSpeed"].units != b"meter/sec"
            or v["windDir"].units != b"degree"
        ):
            raise ValueError("Unknown maritime units")
        lat, lon = v["latitude"][:], v["longitude"][:]
        seen, obs = v["timeReceived"][:], v["timeObs"][:]
        limit = cutoff.timestamp()
        indices = np.flatnonzero(
            (lat >= 27)
            & (lat <= 51)
            & (lon >= -145)
            & (lon < -116)
            & (obs <= seen)
            & (seen <= limit)
            & (obs > limit - 30 * 3600)
        )
        rows = []
        for i in indices:
            name = normalize_id(
                v["stationName"][i].tobytes().strip(b"\x00 ").decode("ascii", "ignore")
            )
            mode = v["dataPlatformType"][i]
            if mode in (0, 1) and name in SITES:
                kind = "mooring"
                y, x = SITES[name]
                if abs(y - lat[i]) + abs(x - lon[i]) > 0.35:
                    continue
            elif (
                mode == 1
                and name.isalnum()
                and not name.isdecimal()
                and name not in ("SHIP", "BUOY")
            ):
                # MADIS groups ships and floating buoys. Keep that uncertainty.
                kind = "mobile"
            else:
                continue
            p = float(v["seaLevelPress"][i]) / 100.0
            p = p if 900 <= p <= 1060 else np.nan
            d, sp = float(v["windDir"][i]), float(v["windSpeed"][i])
            u = w = np.nan
            if 0 <= d <= 360 and 0 <= sp <= 65:
                u, w = -sp * np.sin(np.deg2rad(d)), -sp * np.cos(np.deg2rad(d))
            if np.isfinite(p) or np.isfinite(u):
                rows.append((name, kind, obs[i], seen[i], lat[i], lon[i], p, u, w))
    return np.array(rows, dtype=DTYPE)


def maritime(
    cache: Path, cutoff: datetime, hours: int = 4, *, budget_s: float | None = None
) -> np.ndarray:
    """Load recent hours into a private cache. Refresh provisional files each cycle."""
    if cutoff.tzinfo is None or not 1 <= hours <= 30:
        raise ValueError("Require an aware cutoff and 1 to 30 hourly files")
    cutoff = cutoff.astimezone(UTC)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    deadline = time.monotonic() + budget_s if budget_s is not None else None
    with requests.Session() as session:
        for h in range(hours):
            if deadline is not None and time.monotonic() >= deadline:
                LOG.warning("MADIS read budget reached after %d hours", h)
                break
            dt = cutoff - timedelta(hours=h)
            path = cache / dt.strftime("%Y%m%d_%H00.gz")
            try:
                if not path.exists() or path.stat().st_mtime < min(
                    cutoff.timestamp(), dt.timestamp() + 10800
                ):
                    response = session.get(MARITIME + path.name, timeout=(3, 8))
                    response.raise_for_status()
                    reports = decode_maritime(response.content, cutoff)
                    tmp = path.with_suffix(".part")
                    tmp.write_bytes(response.content)
                    tmp.replace(path)
                else:
                    reports = decode_maritime(path.read_bytes(), cutoff)
                rows.append(reports)
            except (OSError, ValueError, KeyError, EOFError) as exc:
                LOG.warning("Skipping %s: %s", path.name, exc)
    if not rows:
        return np.empty(0, dtype=DTYPE)
    data = np.concatenate(rows)
    # The same report can be broadcast with both 5- and 7-digit IDs.
    # Prefer the first version actually received, including for replays.
    data.sort(order=["received", "station", "time"])
    _, keep = np.unique(data[["station", "time"]], return_index=True)
    return data[keep]


def mooring_year(folder: Path, year: int) -> Path:
    """Hourly mean pressure and wind archive. Source hours use right-closed intervals."""

    import pandas as pd

    from .buoys import BASE, parse

    path = folder / f"moorings-{year}.npz"
    folder.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    index = pd.date_range(
        f"{year}-01-01", f"{year + 1}-01-01", freq="h", tz="UTC", inclusive="left"
    )
    obs = np.full((len(index), len(SITES), 3), np.nan, np.float32)
    with requests.Session() as session:
        for j, station in enumerate(SITES):
            url = BASE + f"historical/stdmet/{station}h{year}.txt.gz"
            for attempt in range(3):
                try:
                    response = session.get(url, timeout=(5, 18))
                    if response.status_code == 404:
                        break
                    response.raise_for_status()
                    block = parse(gzip.decompress(response.content))
                    obs[:, j] = block.reindex(index)[["PRES", "u", "v"]].to_numpy()
                    break
                except (OSError, ValueError, KeyError) as exc:
                    LOG.warning("Mooring %s %s: %s", station, year, exc)
                    time.sleep(1 + attempt)
            time.sleep(0.22)
    good = np.isfinite(obs[..., 0]).any(0).sum()
    if good < 10:
        raise ValueError(f"Insufficient stations for {year}: {good}")
    np.savez_compressed(
        path, obs=obs, stations=list(SITES), first=int(index[0].timestamp()) // 3600
    )
    LOG.info("NDBC %s: %s sites with pressure", year, good)
    return path


def winter_2026(folder: Path) -> Path:
    """Separate fixed January–March evaluation from monthly NDBC station files."""

    import pandas as pd

    from .buoys import BASE, parse

    index = pd.date_range(
        "2026-01-01", "2026-04-01", freq="h", tz="UTC", inclusive="left"
    )
    data = np.full((len(index), len(SITES), 3), np.nan, np.float32)
    with requests.Session() as session:
        for j, station in enumerate(SITES):
            for month, title in enumerate(("Jan", "Feb", "Mar"), start=1):
                url = BASE + f"stdmet/{title}/{station}{month}2026.txt.gz"
                try:
                    result = session.get(url, timeout=(4, 12))
                    result.raise_for_status()
                    df = parse(gzip.decompress(result.content))
                    ok = index.month == month
                    data[ok, j] = df.reindex(index[ok])[["PRES", "u", "v"]].to_numpy()
                except (ValueError, OSError, KeyError) as exc:
                    LOG.warning("Skipping %s: %s", station, exc)
                time.sleep(0.3)
    if np.isfinite(data[..., 0]).any(0).sum() < 12:
        raise ValueError("Too few Q1 stations")
    dest = folder / "moorings-2026.npz"
    np.savez_compressed(
        dest, obs=data, stations=list(SITES), first=int(index[0].timestamp()) // 3600
    )
    return dest
