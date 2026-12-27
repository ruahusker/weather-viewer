"""Group quality-screened 183 GHz measurements where air arrives at issue.

Both the true and geometry-only treatments use identical time, location,
view angle and support. Empty coordinates remain explicitly unobserved.
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from pipeline.atms import MONIKER
from pipeline.plains.observations import hour, instant
from scripts.fart_analysis.background import Mesh, Weather, valid
from scripts.fart_analysis.calendar import OFFSETS, YEARS, days, digest
from scripts.fart_analysis.satellite import filename, read
from scripts.fart_moisture.microwave_swaths import N, Pass, sample

LOG = logging.getLogger(__name__)
MESH: Mesh | None = None
# A single coherent backtrace for the shared footprint. Relative humidity
# at individual levels is calibrated separately using training flights.
WEIGHTS = np.array([0.0, 0.0, 0.25, 0.50, 0.20, 0.05], np.float32)


def name(root: Path, t: int) -> Path:
    return root / "beams" / f"{t}.npz"


def flow(air: np.ndarray, ground: np.ndarray) -> np.ndarray:
    k = valid(air, ground) * WEIGHTS
    return (air[..., 2:4] * k[..., None]).sum(1) / np.maximum(
        k.sum(1, keepdims=True), 0.001
    )


def initialize() -> None:
    global MESH
    MESH = Mesh.build()


def process(job: tuple[Path, datetime, bool]) -> tuple[int, int]:
    root, day, allow_missing = job
    if MESH is None:
        raise RuntimeError("Initialize mesh")
    folder = root / "swaths" if day.year == 2026 else root.parents[0] / "orbits/data"
    records = {}
    hashes = []
    for sat in MONIKER:
        path = folder / filename(sat, day)
        if not path.exists() and allow_missing:
            hashes.append("")
            continue
        records[sat] = read(path, sat, day)
        hashes.append(digest(path))
    if not records:
        raise ValueError(f"No sensors for {day}")
    sig = np.array(hashes)
    n = b = 0
    for off in OFFSETS:
        t = hour(day) + off
        dest = name(root, t)
        if dest.exists():
            with np.load(dest, allow_pickle=False) as cached:
                if int(cached["issue"]) != t or not np.array_equal(
                    cached["hashes"], sig
                ):
                    raise ValueError("Changed swaths")
                obs = cached["obs"]
        else:
            segments = []
            for sat, a in records.items():
                points, age = a.at(instant(t))
                if len(points):
                    segments.extend(Pass.split(int(sat[1:]), points, age))
            w = Weather.load(root, t)
            wind = flow(w.air[0], w.ground[0])
            obs = sample(segments, MESH.nodes, wind, 0)
            if (
                obs.shape != (MESH.n, N)
                or not np.isfinite(obs).all()
                or np.any((obs[:, 0] > 0) & ((obs[:, 1] <= 0) | (obs[:, 1] > 8.0)))
            ):
                raise ValueError("Invalid microwave support")
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, hashes=sig, issue=t, obs=obs)
            tmp.replace(dest)
        n += len(obs)
        b += int(np.sum(obs[:, 0] > 0))
    return n, b


def load(root: Path, t: int) -> np.ndarray:
    with np.load(name(root, t), allow_pickle=False) as f:
        if int(f["issue"]) != t:
            raise ValueError("Incorrect ATMS issue")
        return f["obs"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", type=int, nargs="+", default=YEARS, choices=YEARS)
    p.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    p.add_argument("--allow-missing", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    start = time.monotonic()
    (a.root / "beams").mkdir(parents=True, exist_ok=True)
    jobs = [(a.root, d, a.allow_missing) for y in a.years for d in days(y)]
    b = n = 0
    with ProcessPoolExecutor(max_workers=a.workers, initializer=initialize) as pool:
        for i, (total, covered) in enumerate(pool.map(process, jobs), 1):
            b += covered
            n += total
            if i % 5 == 0 or i == len(jobs):
                LOG.info(
                    "Days %d/%d, %d/%d cells (%.2f%%) %.1fs",
                    i,
                    len(jobs),
                    b,
                    n,
                    100 * b / n,
                    time.monotonic() - start,
                )


if __name__ == "__main__":
    main()
