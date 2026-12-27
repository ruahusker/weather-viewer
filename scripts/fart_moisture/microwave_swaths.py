"""Time-aware co-location of observed microwave swaths with FART sensors.

Keep each pass independent, never interpolate across gaps between overpasses.
For the upstream experiment trace an approximate parcel back along FART's
own wind. This is a test of information content, not a humidity retrieval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pyproj import Geod
from scipy.spatial import cKDTree

from pipeline.plains.observations import LEVELS, instant
from scripts.fart_moisture.microwave import MONIKER, YEARS, filename, load
from scripts.fart_moisture.microwave_weather import TIMES, issue_times

LOG = logging.getLogger(__name__)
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


def flow(
    upper: np.ndarray, terrain: np.ndarray, pressure: np.ndarray | None = None
) -> np.ndarray:
    """Mean lower and middle tropospheric flow in knots where levels exist."""
    u = upper[:, :4, 2:4]
    use = (upper[:, :4, 4] > terrain[:, None]) & np.isfinite(u).all(axis=2)
    if pressure is not None:
        use &= np.array(LEVELS[:4])[None] < pressure[:, None]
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
        self, positions: np.ndarray, wind: np.ndarray | None, lead: int
    ) -> tuple[np.ndarray, np.ndarray]:
        pos = (
            positions
            if wind is None
            else backtrace(positions, wind, float(np.median(self.ages)) + lead)
        )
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
    wind: np.ndarray | None = None,
    lead: int = 0,
) -> np.ndarray:
    chosen = np.zeros((len(positions), N), "f")
    best = np.full(len(positions), np.inf)
    for orbit in passes:
        cost, data = orbit.sample(positions, wind, lead)
        use = cost < best
        chosen[use] = data[use]
        best[use] = cost[use]
    return chosen


def read(root: Path, hour: int) -> tuple[list[Pass], dict]:
    issue = instant(hour)
    passes = []
    source = {}
    for i, sat in enumerate(MONIKER):
        path = root / "data" / filename(sat, issue)
        if not path.exists():
            source[sat] = None
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != path.with_suffix(".sha256").read_text().strip():
            raise ValueError("ATMS cache checksum changed")
        p, ages = load(path, sat, issue)
        segments = Pass.split(i, p, ages)
        passes.extend(segments)
        source[sat] = {"sha256": digest, "beams": len(p), "passes": len(segments)}
    return passes, source


def prepare(root: Path, year: int) -> None:
    dest = root / f"observations-{year}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    weather = root / f"weather-{year}.npz"
    with np.load(weather, allow_pickle=False) as z:
        points = np.asarray(json.loads(str(z["stations"]))["coordinates"], float)
        sonde = z["sondes"]
        init = z["issue"]
        fields = z["forecast"]
        air = z["air"]
        if not np.array_equal(init, issue_times(year)) or not np.array_equal(
            z["lead"], TIMES[1:]
        ):
            raise ValueError("Wrong launch file")
    wet, adv, profile, ahead, sources = [], [], [], [], []
    for i, t in enumerate(init):
        passes, metadata = read(root, int(t))
        sources.append(metadata)
        wet.append(sample(passes, points))
        profile.append(sample(passes, sonde))
        winds = flow(air[i], sonde[:, 2])
        ahead.append(sample(passes, sonde, winds, 2))
        positions = []
        for j, h in enumerate(TIMES[1:]):
            local = fields[i, j]
            wind = flow(
                local[:, 27:].reshape(len(points), 5, 5), local[:, 26], local[:, 21]
            )
            positions.append(sample(passes, points, wind, int(h)))
        adv.append(np.stack(positions))
    missing = sum(m is None for d in sources for m in d.values())
    if missing > len(init) // 4:
        raise ValueError(f"Insufficient archive, missing {missing} windows")
    arrays = {
        "local": np.stack(wet),
        "upwind": np.stack(adv),
        "sonde": np.stack(profile),
        "origin": np.stack(ahead),
    }
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            issue=init,
            sources=json.dumps(sources),
            names=VARIABLES,
            weather=hashlib.sha256(weather.read_bytes()).hexdigest(),
            **arrays,
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info(
        "Year %d missing windows %d, coverage %s",
        year,
        missing,
        {k: round(float(v[..., 0].mean()), 3) for k, v in arrays.items()},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", nargs="+", type=int, choices=YEARS, required=True)
    args = p.parse_args()
    for year in args.years:
        prepare(args.root, year)
