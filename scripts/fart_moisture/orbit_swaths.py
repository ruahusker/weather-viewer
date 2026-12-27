"""Sample NOAA microwave observations at balloon sites and forecast origins.

Inputs are scan-time eligible measurements and FART's own forecast. Reuse the
same scene across future anchors, without ever reading future satellite data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np

from pipeline.atms import MONIKER
from pipeline.plains.observations import LEVELS, instant
from scripts.fart_moisture.microwave_swaths import VARIABLES, N, Pass, flow, sample
from scripts.fart_moisture.orbit_weather import schedule
from scripts.fart_moisture.orbits import Daily, days, path_for, verify

LOG = logging.getLogger(__name__)
METHODS = ("local", "lower", "p700", "p500")
VERSION = 1


def winds(air: np.ndarray, terrain: np.ndarray) -> np.ndarray:
    """Three steering choices from real above-terrain atmospheric levels."""
    if (
        air.ndim != 3
        or air.shape[1:] != (8, 5)
        or terrain.shape != (len(air),)
        or not np.isfinite(air).all()
        or not np.isfinite(terrain).all()
    ):
        raise ValueError("Invalid microwave transport column")
    base = flow(air, terrain)
    values = [base]
    for level in (700, 500):
        k = LEVELS.index(level)
        ok = air[:, k, 4] > terrain
        values.append(np.where(ok[:, None], air[:, k, 2:4], base))
    return np.stack(values)


def measure(
    passes: list[Pass], positions: np.ndarray, air: np.ndarray, hours: np.ndarray
) -> np.ndarray:
    if (
        air.shape != (len(hours), len(positions), 8, 5)
        or positions.shape[1] != 3
        or not np.isfinite(positions).all()
        or np.any(hours < 2)
        or np.any(hours > 37)
    ):
        raise ValueError("Unexpected forecast or location")
    result = np.zeros((len(hours), len(METHODS), len(positions), N), "f")
    result[:, 0] = sample(passes, positions[:, :2])
    for i, h in enumerate(hours):
        speeds = winds(air[i], positions[:, 2])
        for j, wind in enumerate(speeds, 1):
            result[i, j] = sample(passes, positions[:, :2], wind, int(h))
    valid = result[..., 0] > 0
    if (
        not np.isfinite(result).all()
        or (result[..., 1][valid] > 8).any()
        or (result[..., 1][valid] <= 0).any()
    ):
        raise ValueError("Invalid observed age or intensity")
    return result


def collect(root: Path, year: int) -> None:
    src = root / f"air-{year}.npz"
    dest = root / f"swaths-{year}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    launches, leads, _ = schedule(year)
    with np.load(src) as z:
        if not np.array_equal(launches, z["issue"]) or not np.array_equal(
            leads, z["lead"]
        ):
            raise ValueError("Mismatched weather dates")
        positions = np.asarray(json.loads(str(z["sites"]))["coordinates"])
        air = z["air"]
    data = np.zeros((len(launches), 3, len(METHODS), len(positions), N), "f")
    hashes = {}
    start = time.monotonic()
    for k, day in enumerate(days(year)):
        daily = {}
        for sat in MONIKER:
            path = path_for(root / "data", sat, day)
            hashes[path.name] = verify(path)
            daily[sat] = Daily.load(path, sat, day)
        for ix in range(k * 24, (k + 1) * 24):
            issue = instant(int(launches[ix]))
            orbits = []
            for sat, measurements in daily.items():
                points, ages = measurements.at(issue)
                orbits.extend(Pass.split(int(sat[1:]), points, ages))
            data[ix] = measure(orbits, positions, air[ix], leads[ix])
        selection = data[k * 24 : k * 24 + 24]
        LOG.info(
            "%s %s %.2fs",
            day.date(),
            np.round(selection[:, 0, :, :, 0].mean((0, 2)), 3),
            time.monotonic() - start,
        )
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            issue=launches,
            lead=leads,
            x=data,
            version=VERSION,
            methods=METHODS,
            fields=VARIABLES,
            hashes=json.dumps(hashes),
            weather=hashlib.sha256(src.read_bytes()).hexdigest(),
        )
    tmp.replace(dest)
    LOG.info("Saved %d launches in %.1fs", len(launches), time.monotonic() - start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("years", nargs="+", type=int)
    a = p.parse_args()
    for year in a.years:
        collect(a.root, year)
