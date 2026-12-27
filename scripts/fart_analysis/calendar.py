"""Select observation times and wind sites independently of any measured weather."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np

from pipeline.plains.doppler_data import PAIRS
from pipeline.plains.observations import hour, instant

H = timedelta(hours=1)
OFFSETS = (2, 6, 10, 14, 18, 22)
YEARS = (2023, 2024, 2025, 2026)


@lru_cache(maxsize=4)
def days(year: int) -> tuple[datetime, ...]:
    """Reuse the training and development orbits. Reserve new 2026 issue days."""
    if year not in YEARS:
        raise ValueError("Bad analysis year")
    out = []
    for month in range(5 if year == 2023 else 1, 13):
        if year == 2026:
            dates = (1, 10, 19, 28) if month < 12 else (1, 6, 10, 15)
        else:
            dates = (3, 17 if month < 12 else 11)
        out.extend(datetime(year, month, d, tzinfo=UTC) for d in dates)
    return tuple(out)


def issues(year: int) -> np.ndarray:
    return np.array([hour(d) + h for d in days(year) for h in OFFSETS], dtype=np.int64)


def flights(t: np.ndarray) -> np.ndarray:
    """All verification launches are strictly in the future."""
    leads = (12 - t[:, None] % 12) + np.arange(5) * 12
    if not np.isin(t % 24, OFFSETS).all() or leads.max() > 60 or leads.min() < 2:
        raise ValueError("Invalid issue")
    return leads


@lru_cache(maxsize=4)
def wind_sites(year: int) -> dict[int, tuple[str, ...]]:
    """Prioritize first-flight checks and balance site counts in each year."""
    stations = sorted(PAIRS)
    if len(stations) < 40:
        raise ValueError("National radar catalog required")
    use = Counter()
    rng = np.random.default_rng(37219 + year)
    out = {}
    for day in days(year):
        # No repeated site on the same day.
        order = rng.permutation(stations).tolist()
        order.sort(key=use.__getitem__)
        for h in OFFSETS:
            n = 10 if h % 12 == 10 else 5
            take, order = order[:n], order[n:]
            out[hour(day) + h] = tuple(take)
            use.update(take)
    return out


def record() -> dict:
    return {
        "measurements": "ATMS 18-22, ASOS, FART balloon catalog and Level II velocity",
        "satellite_delay_minutes": 20,
        "radar_minimum_delay_minutes": 3,
        "radar_maximum_age_minutes": 20,
        "balloon_lag_hours": 2,
        "neighboring_sondes": PAIRS,
        "sites": {
            instant(t).strftime("%Y%m%d%H"): list(v)
            for year in YEARS
            for t, v in wind_sites(year).items()
        },
    }


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(path: Path, values: dict) -> str:
    data = json.dumps(values, allow_nan=False, sort_keys=True, indent=1) + "\n"
    if path.exists():
        if data != path.read_text():
            raise ValueError(f"Contents changed at {path}")
    else:
        with path.open("x") as f:
            f.write(data)
    return digest(path)
