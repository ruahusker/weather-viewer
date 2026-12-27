"""Project unchanged r29 onto the transport mesh and exact verification pixels."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import extended_grid as grid
from pipeline.plains.kinematics import Geometry
from pipeline.plains.observations import LEVELS
from scripts.fart_analysis.calendar import YEARS, digest, flights, issues
from scripts.fart_analysis.drivers import HOURS, Driver, archive
from scripts.fart_moisture.environment import Grid, Weights, geometry
from scripts.fart_moisture.orbit_weather import sites

LOG = logging.getLogger(__name__)
# The physical increment is deliberately wider than the 3 km display grid.
# Dynamics use every twentieth cell. Forecast verification uses actual pixels.
STEP = 20
AXES = (np.arange(8, grid.HEIGHT, STEP), np.arange(2, grid.WIDTH, STEP))
TIME = HOURS[::3]
NLEVEL = 6
P = np.array(LEVELS[:NLEVEL], np.float32)
VERSION = 1


def locate(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fractional mesh row and column of points in Albers metres."""
    return np.array(
        [
            ((grid.TOP - y) / grid.SPACING - 0.5 - AXES[0][0]) / STEP,
            ((x - grid.LEFT) / grid.SPACING - 0.5 - AXES[1][0]) / STEP,
        ]
    )


@dataclass
class Mesh:
    points: np.ndarray
    mask: np.ndarray
    ij: tuple
    indices: tuple
    ids: np.ndarray
    geometry: Geometry
    xy: np.ndarray
    at: np.ndarray

    @property
    def n(self) -> int:
        return len(self.xy)

    @property
    def nodes(self) -> np.ndarray:
        return self.points[: self.n]

    @property
    def sites(self) -> np.ndarray:
        return self.points[self.n :]

    @classmethod
    def build(cls) -> Mesh:
        rc = tuple(np.meshgrid(*AXES, indexing="ij"))
        mask = grid.mask()[rc]
        ij = tuple(x[mask] for x in rc)
        v = sites()
        indices = tuple(
            np.r_[k, extra] for k, extra in zip(ij, (v["rows"], v["cols"]), strict=True)
        )
        if not grid.mask()[indices].all() or len(v["ids"]) != 77:
            raise ValueError("Check forecast region")
        locations = np.column_stack(
            [x[indices] for x in (*grid.grid(), grid.terrain())]
        ).astype("f")
        x, y = (
            grid.LEFT + (indices[1] + 0.5) * grid.SPACING,
            grid.TOP - (indices[0] + 0.5) * grid.SPACING,
        )
        n = len(ij[0])
        xy = np.column_stack((x[:n], y[:n])) / 1000
        at = locate(x[n:], y[n:])
        return cls(
            locations, mask, ij, indices, np.array(v["ids"]), geometry(rc, mask), xy, at
        )

    def field(self, a: np.ndarray, fill: float = 0.0) -> np.ndarray:
        if a.shape[0] != self.n:
            raise ValueError("Incorrect mesh size")
        out = np.full((*self.mask.shape, *a.shape[1:]), fill, a.dtype)
        out[self.mask] = a
        return out

    def valid(self, air: np.ndarray, ground: np.ndarray) -> np.ndarray:
        return valid(air, ground)


def valid(air: np.ndarray, ground: np.ndarray) -> np.ndarray:
    n = air.shape[-2]
    return (np.asarray(LEVELS[:n]) < ground[..., 0, None]) & (
        air[..., 4] > ground[..., 5, None]
    )


def path(root: Path, t: int) -> Path:
    return root / "background" / f"{t}.npz"


def schedule(t: int) -> np.ndarray:
    return flights(np.array([t], dtype="i8"))[0]


@dataclass
class Weather:
    t: int
    ground: np.ndarray
    air: np.ndarray
    ref_ground: np.ndarray
    ref_air: np.ndarray

    @classmethod
    def load(cls, root: Path, t: int, source: bool = False) -> Weather:
        with np.load(path(root, t), allow_pickle=False) as f:
            if (
                int(f["issue"]) != t
                or f["version"] != VERSION
                or not np.array_equal(f["time"], TIME)
            ):
                raise ValueError("Incompatible background")
            if source and str(f["sha"]) != digest(archive(root, t)):
                raise ValueError("Different weather source")
            return cls(
                t,
                *[
                    f[k].astype("f", copy=False)
                    for k in ("ground", "air", "ref_ground", "ref_air")
                ],
            )


class Projection:
    def __init__(self, root: Path):
        self.mesh = Mesh.build()
        self.mapper = Grid.__new__(Grid)
        self.mapper.setup(Weights(), self.mesh.indices)
        self.root = root
        if not self.mapper.mask.all() or not np.allclose(
            self.mesh.points,
            self.mapper.patch.layout.points[: self.mapper.n],
            atol=1.0e-6,
        ):
            raise ValueError("Incorrect projected layout")

    def save(self, t: int) -> int:
        src = archive(self.root, t)
        dst = path(self.root, t)
        if dst.exists():
            w = Weather.load(self.root, t, source=True)
            return len(w.ground)
        d = Driver.load(self.root, t)
        model = self.mapper
        state = model.begin(d.obs[None], d.issue, HOURS, d.surface, d.raw, d.air)
        leads = schedule(t)
        n = self.mesh.n
        ground, upper, gs, us = [], [], [], []
        for i in np.union1d(TIME, leads):
            g, u, _ = model.prepare(
                state, t, int(i), d.surface[i], d.raw[i], d.air[i], False
            )
            if not np.isfinite(g).all() or not np.isfinite(u).all():
                raise ValueError(f"Nonfinite projected weather {t}+{i}")
            if i in TIME:
                ground.append(g[:n])
                upper.append(u[:n, :NLEVEL])
            if i in leads or i == 0:
                gs.append(g[n:])
                us.append(u[n:, :NLEVEL])
        if len(ground) != len(TIME) or len(gs) != 1 + len(leads):
            raise ValueError("Missing time")
        tmp = dst.with_suffix(".tmp")
        with tmp.open("wb") as f:
            # Preserve full precision for projection, masks and verification.
            np.savez(
                f,
                version=VERSION,
                issue=t,
                sha=digest(src),
                time=TIME,
                ground=ground,
                air=upper,
                ref_ground=gs,
                ref_air=us,
            )
        tmp.replace(dst)
        return len(ground)


PROJECTOR: Projection | None = None


def initialize(root: Path) -> None:
    global PROJECTOR
    torch.set_num_threads(1)
    PROJECTOR = Projection(root)


def one(t: int) -> int:
    if PROJECTOR is None:
        raise RuntimeError("Projection not initialized")
    return PROJECTOR.save(t)


def run(root: Path, years: list[int], limit: int, workers: int) -> None:
    if shutil.disk_usage(root).free < 28 * 1024**3:
        raise RuntimeError("Insufficient space for transport grid")
    (root / "background").mkdir(parents=True, exist_ok=True)
    times = [int(t) for y in years for t in issues(y)]
    if limit:
        times = times[:limit]
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=initialize, initargs=(root,)
    ) as pool:
        for i, n in enumerate(pool.map(one, times), 1):
            if n != len(TIME):
                raise ValueError("Bad FART time axis")
            if i == 1 or i % 18 == 0 or i == len(times):
                LOG.info(
                    "Background %d/%d %.1fs", i, len(times), time.monotonic() - start
                )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", type=int, nargs="+", default=YEARS, choices=YEARS)
    p.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(a.root, a.years, a.limit, a.workers)


if __name__ == "__main__":
    main()
