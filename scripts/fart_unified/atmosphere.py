"""Private 12 km inputs from the same pre-issue FART forecasts in all lead ranges.

Recompute the 12 km fields on the same lattice for the old and new calendars.
Stored columns contain no radar, verification masks, or target statistics.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains.observations import LEVELS
from scripts.fart_analysis import drivers
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env
from scripts.fart_moisture import episode_weather as ep
from scripts.fart_moisture.bridge import bounds
from scripts.fart_moisture.following_inputs import center
from scripts.fart_storm import cases, physics, weather
from scripts.fart_unified import calendar, satellite, stations

LOG = logging.getLogger(__name__)
SIDE = 32
STEP = 4
OFFSET = 2
FIELDS = weather.FIELDS


@dataclass
class Driver:
    t: int
    times: np.ndarray
    obs: np.ndarray
    surface: np.ndarray
    raw: np.ndarray
    air: np.ndarray

    @classmethod
    def read(cls, root: Path, t: int, replay: bool) -> Driver:
        if replay:
            d = drivers.Driver.load(root, t)
            return cls(t, drivers.HOURS, d.obs, d.surface, d.raw, d.air)
        path = root / "unified/stations" / f"{t}.npz"
        with np.load(path, allow_pickle=False) as z:
            if (
                int(z["t"]) != t
                or not np.array_equal(z["observed"], t - np.array([0, 1, 3, 6]))
                or int(z["sonde"]) != (t - 2) // 12 * 12
            ):
                raise ValueError("Wrong station clock")
            obj = cls(t, z["times"], z["obs"][0], z["surface"], z["raw"], z["air"])
        start, end = bounds(t)
        if obj.times[-1] > start:
            last = np.load(root / "unified/tail" / f"{t}.npy", allow_pickle=False)
            anchor = obj.air[obj.index(start)]
            for i in np.flatnonzero(obj.times > start):
                frac = (obj.times[i] - start) / (end - start)
                obj.air[i] = (1 - frac) * anchor + frac * last
        return obj

    def index(self, h: int) -> int:
        i = int(np.searchsorted(self.times, h))
        if i >= len(self.times) or self.times[i] != h:
            raise ValueError("Missing atmospheric lead")
        return i


@lru_cache(maxsize=1)
def weights() -> env.Weights:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    return env.Weights()


def anchor(site: str) -> tuple[int, int]:
    r, c = center(site)
    return r + OFFSET, c + OFFSET


@lru_cache(maxsize=56)
def area(site: str) -> env.Grid:
    return env.Grid(weights(), anchor(site), SIDE, STEP)


def columns(g: env.Grid, history: np.ndarray, state: tuple) -> np.ndarray:
    """Mask pressure levels below terrain before exposing the predictor tensor."""
    s, u, _ = state
    ok = (s[:, 0, None] > np.asarray(LEVELS)[None]) & (u[..., 4] > s[:, 5, None])
    a = np.where(ok[..., None], u, np.nan)
    more = np.column_stack(
        (
            s[:, 0],
            s[:, 5],
            env.rh(a[:, 1, 0], a[:, 1, 1]),
            env.rh(a[:, 3, 0], a[:, 3, 1]),
            a[:, 2, 2:4],
            a[:, 2, 0],
            a[:, 3, 4],
            a[:, 1, 2:4],
            a[:, 3, 2:4],
        )
    )
    x = ep.fine(g, history, state)
    z = np.concatenate((x, g.scatter(more)), axis=-1)
    for keys, level in (((7, 9), 1), ((10, 11), 2), ((8, 9), 3)):
        invalid = g.scatter((~ok[:, level])[:, None])[..., 0] > 0
        for k in keys:
            z[..., k][invalid] = np.nan
    if (
        z.shape != (SIDE, SIDE, len(FIELDS))
        or np.isinf(z).any()
        or not np.array_equal(np.isfinite(z[..., 0]), g.mask)
    ):
        raise ValueError("Invalid atmospheric inputs")
    return z


def field(d: Driver, site: str, leads: list[int]) -> dict[int, np.ndarray]:
    g = area(site)
    init = g.begin(d.obs[None], d.t, d.times, d.surface, d.raw, d.air)
    if not leads or min(leads) < 1 or max(leads) > 60:
        raise ValueError("Unsupported forecast sequence")
    use = {k for h in leads for k in (max(1, h - 2), h)}
    saved = {}
    out = {}
    for h in sorted(use | {k - 1 for k in use}):
        idx = d.index(h)
        state = g.prepare(
            init, d.t, h, d.surface[idx], d.raw[idx], d.air[idx], h in use
        )
        saved[h] = state[0]
        if h in use:
            out[h] = columns(g, saved[h - 1], state)
    return {h: np.stack([out[max(h - 2, 1)], out[h]]) for h in leads}


def roster(root: Path, group: str) -> dict[int, list[tuple[str, int]]]:
    if group in satellite.PLANS:
        info = cases.load(root, group, satellite.PLANS[group])
        return {
            t: [(site, h + j) for site, h in cases.pairs(info, t) for j in range(3)]
            for t in cases.launches(info)
        }
    if group not in ("train", "development"):
        raise ValueError("Development only")
    return {
        t: [(x.radar, x.lead) for x in row]
        for t, row in calendar.proposals().items()
        if row[0].split == group
    }


def inputs(root: Path, t: int, replay: bool, leads: list[int]) -> dict:
    if replay:
        return physics.source(root, t)
    return {
        "driver": digest(root / "unified/stations" / f"{t}.npz"),
        "extension": digest(root / "unified/tail" / f"{t}.npy")
        if max(leads) > bounds(t)[0]
        else None,
    }


@torch.inference_mode()
def process(job: tuple) -> tuple:
    root, group, t, pairs, method = job
    replay = group in satellite.PLANS
    if not pairs or len(set(pairs)) != len(pairs):
        raise ValueError("Invalid roster")
    path = root / "unified" / group / "atmosphere" / f"{t}.npz"
    sites = np.asarray([s for s, h in pairs])
    leads = np.asarray([h for s, h in pairs])
    source = inputs(root, t, replay, leads.tolist())
    if not path.is_file():
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Low disk")
        d = Driver.read(root, t, replay)
        if not replay and not np.array_equal(
            d.times, stations.hours(t, leads.tolist())
        ):
            raise ValueError("Station selection changed")
        out = np.empty((len(pairs), 2, SIDE, SIDE, len(FIELDS)), np.float16)
        for site in sorted(set(sites.tolist())):
            ids = np.flatnonzero(sites == site)
            values = field(d, site, leads[ids].tolist())
            for i in ids:
                out[i] = values[int(leads[i])]
        with path.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                issue=t,
                site=sites,
                lead=leads,
                method=method,
                states=out,
                **source_strings(source),
            )
        path.with_suffix(".part").replace(path)
    with np.load(path, allow_pickle=False) as z:
        if (
            int(z["issue"]) != t
            or str(z["method"]) != method
            or not np.array_equal(z["site"], sites)
            or not np.array_equal(z["lead"], leads)
            or any(str(z[k]) != v for k, v in source_strings(source).items())
            or z["states"].shape != (len(pairs), 2, SIDE, SIDE, len(FIELDS))
        ):
            raise ValueError("Atmospheric file changed")
    return t, len(pairs), digest(path), source


def source_strings(source: dict) -> dict:
    return {k: v or "" for k, v in source.items()}


def run(root: Path, group: str, workers: int, limit: int) -> None:
    dest = root / "unified" / group / "atmosphere"
    dest.mkdir(parents=True, exist_ok=True)
    schedule = roster(root, group)
    method = freeze(
        dest / "method.json",
        {
            "code": {
                mod.__name__: digest(Path(mod.__file__))
                for mod in (calendar, stations, weather, drivers, env, ep)
            },
            "this": digest(Path(__file__)),
            "roster": schedule,
            "names": list(FIELDS),
            "plans": satellite.PLANS,
            "km": STEP * 3,
            "offset": OFFSET,
        },
    )
    tasks = [(root, group, t, rows, method) for t, rows in schedule.items()][
        : limit or None
    ]
    before = time.monotonic()
    files = {}
    count = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (t, n, sha, source) in enumerate(pool.map(process, tasks), 1):
            files[str(t)] = {"sha": sha, "source": source}
            count += n
            if (
                i == 1
                or i == len(tasks)
                or i % (2 if group in satellite.PLANS else 36) == 0
            ):
                LOG.info(
                    "%s %d/%d, %d forecasts %.1fs",
                    group,
                    i,
                    len(tasks),
                    count,
                    time.monotonic() - before,
                )
    if not limit:
        LOG.info(
            "%s weather %s",
            group,
            freeze(dest / "receipt.json", {"method": method, "files": files}),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("extra", "fit", "train", "development"))
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.group, a.workers, a.limit)
