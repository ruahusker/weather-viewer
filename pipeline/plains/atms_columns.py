"""Match locally received microwave beams to an upstream FART air column.

Only direct NOAA-20/21 ATMS brightness temperatures, channels 18–22.
Geolocation and acquisition checks are shared with the satellite collector.
Keep distinct passes separate and select a single nearby pass at each site.
"""

from __future__ import annotations

import logging
import re
import zlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from pyproj import Geod
from scipy.spatial import cKDTree

from pipeline import atms, atms_feed

from .observations import LEVELS

LOG = logging.getLogger(__name__)
HOUR = timedelta(hours=1)
INVALID = (*atms_feed.INVALID, ArithmeticError, AttributeError, zlib.error)
COLUMNS = (
    "granule",
    "scan",
    "beam",
    "lat",
    "lon",
    "zenith",
    *[f"bt_{k}_K" for k in atms.BANDS],
)
EARTH_KM = 6371.0
GEOD = Geod(ellps="WGS84")
META = ("present", "age", "satellite", "zenith", "closest", "n")
BANDS = tuple(f"bt{k}" for k in range(18, 23))
VARIABLES = (
    *META,
    *BANDS,
    *[v + "_std" for v in BANDS],
    "wing_lower",
    "wing_upper",
    "min18",
    "min20",
)
N = len(VARIABLES)


def xyz(lonlat: np.ndarray) -> np.ndarray:
    lon, lat = np.deg2rad(lonlat[:, :2].astype(float)).T
    return EARTH_KM * np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )


def flow(upper: np.ndarray, terrain: np.ndarray) -> np.ndarray:
    """Mean lower and middle tropospheric flow in knots where levels exist."""
    u = upper[:, :4, 2:4]
    use = (upper[:, :4, 4] > terrain[:, None]) & np.isfinite(u).all(axis=2)
    weights = use * np.array([0.0, 0.35, 0.5, 0.15])
    return np.sum(
        np.where(use[:, :, None], u, 0.0) * weights[:, :, None], 1
    ) / np.maximum(weights.sum(1, keepdims=True), 0.001)


def backtrace(positions: np.ndarray, velocity: np.ndarray, age: float) -> np.ndarray:
    if age < 0 or not np.isfinite(velocity).all():
        raise ValueError("Invalid transport interval")
    distance = np.hypot(*velocity.T) * 1852.0 * age
    # Azimuth of the originating parcel, clockwise from geographic north.
    azimuth = np.rad2deg(np.arctan2(-velocity[:, 0], -velocity[:, 1]))
    lon, lat, _ = GEOD.fwd(
        positions[:, 0].astype(float), positions[:, 1].astype(float), azimuth, distance
    )
    return np.column_stack((lon, lat))


@dataclass
class Pass:
    satellite: int
    tree: cKDTree
    p: np.ndarray
    ages: np.ndarray

    @classmethod
    def split(cls, sat: int, p: np.ndarray, age: np.ndarray) -> list[Pass]:
        if not len(p):
            return []
        if len(p) != len(age) or not np.isfinite(age).all() or np.any(np.diff(age) > 0):
            raise ValueError("Unsorted beam times")
        cut = np.flatnonzero(np.diff(age) < -0.25) + 1
        return [
            cls(sat, cKDTree(xyz(q[:, [4, 3]])), q, a)
            for q, a in zip(np.split(p, cut), np.split(age, cut), strict=True)
        ]

    def sample(
        self, positions: np.ndarray, wind: np.ndarray, lead: int
    ) -> tuple[np.ndarray, np.ndarray]:
        pos = backtrace(positions, wind, float(np.median(self.ages)) + lead)
        distance, index = self.tree.query(xyz(pos), k=16, distance_upper_bound=45.0)
        support = np.isfinite(distance)
        valid = (support.sum(1) >= 3) & (distance[:, 0] <= 32.0)
        output = np.zeros((len(pos), N), "f")
        cost = np.full(len(pos), np.inf)
        if not valid.any():
            return cost, output
        d = distance[valid]
        j = index[valid].clip(max=len(self.p) - 1)
        angle = self.p[j, 5]
        w = np.exp(-0.5 * (d / 22.0) ** 2)
        w /= w.sum(1, keepdims=True)
        v = self.p[j, 6:]
        mean = (w[:, :, None] * v).sum(1)
        std = np.sqrt((w[:, :, None] * (v - mean[:, None, :]) ** 2).sum(1))
        cold = np.where(support[valid, :, None], v, np.inf).min(1)
        age = (w * self.ages[j]).sum(1)
        zenith = (w * angle).sum(1)
        cost[valid] = age + 0.2 * (zenith / 55.0) ** 2 + 0.1 * d[:, 0] / 32.0
        output[valid] = np.column_stack(
            (
                np.ones(len(age)),
                age,
                np.full(len(age), self.satellite),
                zenith,
                d[:, 0],
                support[valid].sum(1),
                mean,
                std,
                mean[:, 0] - mean[:, 2],
                mean[:, 2] - mean[:, 4],
                cold[:, 0],
                cold[:, 2],
            )
        )
        return cost, output


def sample(
    passes: list[Pass],
    positions: np.ndarray,
    wind: np.ndarray,
    lead: int,
) -> np.ndarray:
    chosen = np.zeros((len(positions), N), "f")
    best = np.full(len(positions), np.inf)
    for orbit in passes:
        cost, data = orbit.sample(positions, wind, lead)
        use = cost < best
        chosen[use] = data[use]
        best[use] = cost[use]
    return chosen


def check(info: dict, p: np.ndarray) -> None:
    """Protect against malformed observations, wrong channels and units."""
    if (
        tuple(info["columns"]) != COLUMNS
        or not info.get("updated")
        or p.dtype != np.float32
        or np.any(p[:, 1:3] != np.floor(p[:, 1:3]))
        or np.any((p[:, 1] < 0) | (p[:, 1] >= 12))
        or np.any((p[:, 2] < 0) | (p[:, 2] >= 96))
        or not atms.in_region(p[:, 3], p[:, 4]).all()
        or np.any((p[:, 5] < 0) | (p[:, 5] > 55))
        or np.any((p[:, 6:] <= 65) | (p[:, 6:] >= 330))
    ):
        raise ValueError("Invalid ATMS measurement")
    last = None
    for f in info["files"]:
        begin = datetime.fromisoformat(f["begin"])
        end = datetime.fromisoformat(f["end"])
        received = datetime.fromisoformat(f["received"])
        sdr, geo = (atms.KEY.fullmatch(f[src]) for src in ("sdr", "geo"))
        if (
            not sdr
            or not geo
            or sdr[1] != "SATMS"
            or geo[1] != "GATMO"
            or sdr[2] != atms.MONIKER[info["satellite"]]
            or sdr.groups()[1:6] != geo.groups()[1:6]
            or sdr[3] + sdr[4] != begin.strftime("%Y%m%d%H%M%S%f")[:15]
            or sdr[5] != end.strftime("%H%M%S%f")[:7]
            or max(sdr[7], geo[7]) > received.astimezone(UTC).strftime("%Y%m%d%H%M%S%f")
            or begin.tzinfo != UTC
            or (last is not None and begin <= last)
            or len(f["sha256"]) != 2
            or not all(re.fullmatch("[0-9a-f]{64}", d) for d in f["sha256"])
        ):
            raise ValueError("Invalid ATMS provenance")
        last = begin


def available(source: Path, at: datetime) -> tuple[list[Pass], dict]:
    """Read only files received by nominal initialization, with no network calls."""
    if at.tzinfo != UTC or at.minute or at.second or at.microsecond:
        raise ValueError("Expected UTC initialization hour")
    passes = []
    record = {}
    for sat in atms.MONIKER:
        parts = []
        for lag in range(8, 0, -1):
            f = source / atms_feed.filename(sat, at - lag * HOUR)
            if not f.is_file():
                continue
            try:
                meta, p = atms_feed.restore(f)
                check(meta, p)
                start = []
                for entry in meta["files"]:
                    age = (at - datetime.fromisoformat(entry["begin"])) / HOUR
                    seen = datetime.fromisoformat(entry["local_receipt"])
                    start.append(age if seen <= at and 0 < age <= 8 else np.nan)
                ages = np.asarray(start)[p[:, 0].astype(int)]
                take = np.isfinite(ages)
                if not take.any():
                    continue
                record[f.name] = [
                    g
                    for i, g in enumerate(meta["files"])
                    if np.isfinite(start[i]) and g["points"]
                ]
                parts.append((p[take], ages[take].astype("f")))
            except INVALID as exc:
                LOG.warning("Skipping invalid ATMS observations %s (%s)", f.name, exc)
        if parts:
            points, age = (np.concatenate(items) for items in zip(*parts, strict=True))
            passes.extend(Pass.split(int(sat[1:]), points, age))
    return passes, record


def upstream(
    passes: list[Pass], positions: np.ndarray, air: np.ndarray, lead: int
) -> np.ndarray:
    """Approximate origin using the forecast 700 hPa wind, with a layer fallback."""
    if (
        not 2 <= lead <= 13
        or air.shape != (len(positions), 8, 5)
        or positions.shape[1] != 3
        or not np.isfinite(air).all()
        or not np.isfinite(positions).all()
    ):
        raise ValueError("Unexpected microwave transport geometry")
    k = LEVELS.index(700)
    elevation = positions[:, 2]
    velocity = np.where(
        (air[:, k, 4] > elevation)[:, None], air[:, k, 2:4], flow(air, elevation)
    )
    return sample(passes, positions[:, :2], velocity, lead)
