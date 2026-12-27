"""Rebuild r29a weather, plus a causal aligned sequence for the storm network.

The replay retains the original weather, support, generator weights and seed path
for the control. Separate predictors use only above-ground air. No observations
from later launches and no verification pixels are accessible to the worker.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from pipeline.plains.observations import LEVELS
from scripts.fart_analysis import column_replay as col
from scripts.fart_analysis import drivers
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env
from scripts.fart_moisture import episode_weather as ep
from scripts.fart_moisture import sequence_run
from scripts.fart_storm import cases, physics

LOG = logging.getLogger(__name__)
GEN = "ca94dad85ab42577a550962c8dd10e12487fa94c7b11b7f4a642aab938938287"
ADDED = (
    "pressure",
    "elevation",
    "rh850",
    "rh500",
    "u700",
    "v700",
    "t700",
    "height500",
    "u850",
    "v850",
    "u500",
    "v500",
)
FIELDS = (*env.FIELDS, *ADDED)
NATIVE = 64
WEIGHTS = None


def lattice(at: tuple[int, int]) -> tuple[slice, slice]:
    """Index 3 km pixels at native 6 km points, whose global indices are odd."""
    return (slice(1 - at[0] % 2, None, 2), slice(1 - at[1] % 2, None, 2))


def project(
    f: env.Grid, at: tuple[int, int], x: np.ndarray, state: tuple
) -> np.ndarray:
    ground, upper, _ = state
    use = (ground[:, 0, None] > np.array(LEVELS)[None]) & (
        upper[:, :, 4] > ground[:, 5, None]
    )
    air = np.where(use[..., None], upper, np.nan)
    additions = np.column_stack(
        (
            ground[:, 0],
            ground[:, 5],
            env.rh(air[:, 1, 0], air[:, 1, 1]),
            env.rh(air[:, 3, 0], air[:, 3, 1]),
            air[:, 2, 2:4],
            air[:, 2, 0],
            air[:, 3, 4],
            air[:, 1, 2:4],
            air[:, 3, 2:4],
        )
    )
    ix = lattice(at)
    z = np.concatenate((x[ix], f.scatter(additions)[ix]), axis=-1)
    # Below terrain and absent 700 hPa motion have an explicit missing flag.
    for channels, mask in (
        ((7, 9), ~use[:, 1]),
        ((10, 11), ~use[:, 2]),
        ((8, 9), ~use[:, 3]),
    ):
        missing = f.scatter(mask[:, None])[ix][..., 0] > 0
        for k in channels:
            z[..., k][missing] = np.nan
    if z.shape != (64, 64, len(FIELDS)) or np.isinf(z).any():
        raise ValueError("Invalid atmospheric columns")
    return z


def sequence(area: env.Area, d: drivers.Driver, site: str, h: int) -> tuple:
    t = d.issue
    f, c = area.image, area.air

    def start(g: env.Grid) -> np.ndarray:
        return g.begin(d.obs[None], t, drivers.HOURS, d.surface, d.raw, d.air)

    w0 = start(f)
    a0 = start(c)

    def make(g: env.Grid, i: int, fine: bool = False) -> tuple:
        return g.prepare(
            w0 if g is f else a0, t, i, d.surface[i], d.raw[i], d.air[i], fine
        )

    wind = {
        i: col.flow(ep.pressure(c, make(c, i)))
        for i in (h - 6, h - 3, h - 1, h, h + 1, h + 2)
    }
    noise = sequence_run.spin(site, t, np.stack([wind[h + int(j)] for j in ep.OFFSETS]))
    weather = []
    random = []
    context = []
    prev = make(f, h - 3)[0]
    for i in range(h - 2, h + 3):
        if i == h:
            # Exactly the same initial previous pressure as the frozen replay.
            prev = make(f, h - 1)[0]
        if i > h:
            sequence_run.advect(noise, sequence_run.weather_wind(wind[i]))
        state = make(f, i, True)
        x = ep.fine(f, prev, state)
        if not np.array_equal(np.isfinite(x[..., 0]), f.mask):
            raise ValueError("Changed weather support")
        context.append(project(f, area.at, x, state))
        if i >= h:
            x[~f.mask] = col.EMPTY
            weather.append(x)
            random.append(noise.field.copy())
        prev = state[0]
    return (np.stack(weather), np.stack(random), f.mask, np.stack(context))


def init() -> None:
    global WEIGHTS
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    WEIGHTS = env.Weights()


@torch.inference_mode()
def process(job: tuple) -> tuple:
    root, group, t, info, method = job
    folder = root / "storm" / group / "weather"
    data = folder / f"{t}.npz"
    receipt = folder / f"{t}.json"
    source = physics.source(root, t)
    if receipt.exists():
        r = json.loads(receipt.read_bytes())
        if r["method"] != method or r["inputs"] != source or digest(data) != r["sha"]:
            raise ValueError("Changed weather during resume")
        return t, digest(receipt), r["seconds"]
    if data.exists() or shutil.disk_usage(root).free < 15 * 1024**3:
        raise ValueError("Check partial export or disk space")
    d = drivers.Driver.load(root, t)
    start = time.monotonic()
    pairs = cases.pairs(info, t)
    n = len(pairs)
    at = np.array([info["centers"][s] for s, h in pairs], dtype="i4")
    shape = (n, 3, 128, 128)
    wx = np.empty((*shape, len(env.FIELDS)), dtype="f2")
    random = np.empty(shape, dtype="f")
    mask = np.empty((n, 128, 128), dtype=bool)
    states = np.empty((n, 5, NATIVE, NATIVE, len(FIELDS)), dtype="f2")
    for j, (s, h) in enumerate(pairs):
        area = env.Area(WEIGHTS, tuple(at[j]))
        wx[j], random[j], mask[j], states[j] = sequence(area, d, s, h)
        if j == 0:
            LOG.info("First patch %d %s F%02d %.1fs", t, s, h, time.monotonic() - start)
    if not np.isfinite(random).all():
        raise ValueError("Nonfinite noise")
    tmp = data.with_suffix(".part")
    with tmp.open("wb") as buf:
        np.savez(
            buf,
            weather=wx,
            noise=random,
            mask=mask,
            states=states,
            at=at,
            site=[s for s, h in pairs],
            lead=[h for s, h in pairs],
            issue=t,
            method=method,
            source=source["driver"],
        )
    with np.load(tmp, allow_pickle=False) as z:
        if not np.array_equal(
            z["states"], states, equal_nan=True
        ) or not np.array_equal(z["noise"], random):
            raise ValueError("Incomplete data")
    tmp.replace(data)
    secs = time.monotonic() - start
    return (
        t,
        freeze(
            receipt,
            {
                "inputs": source,
                "method": method,
                "sha": digest(data),
                "issue": t,
                "seconds": secs,
                "count": n,
                "bytes": data.stat().st_size,
            },
        ),
        secs,
    )


def run(root: Path, group: str, pin: str, workers: int, limit: int = 0) -> None:
    info = cases.load(root, group, pin)
    if (
        digest(root / "drivers.json") != physics.DRIVER
        or digest(Path(gen.__file__)) != GEN
    ):
        raise ValueError("Different r29a source")
    folder = root / "storm" / group / "weather"
    folder.mkdir(parents=True, exist_ok=True)
    work = cases.launches(info)
    settings = {
        p.__name__: digest(Path(p.__file__))
        for p in (cases, drivers, col, env, ep, sequence_run, gen)
    }
    method = freeze(
        folder / "method.json",
        {
            "group": group,
            "plan": pin,
            "drivers": physics.DRIVER,
            "code": digest(Path(__file__)),
            "sources": settings,
            "fields": FIELDS,
            "lags": [-2, -1, 0, 1, 2],
            "launches": work,
        },
    )
    LOG.info("Weather method %s", method)
    jobs = [(root, group, t, info, method) for t in work[: limit or None]]
    files = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init) as pool:
        for i, (t, checksum, secs) in enumerate(pool.map(process, jobs), 1):
            LOG.info("Weather %d/%d issue %d in %.1fs", i, len(jobs), t, secs)
            files[str(t)] = checksum
    if not limit:
        LOG.info(
            "Weather complete %s",
            freeze(folder / "receipt.json", {"method": method, "files": files}),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=tuple(cases.FAMILIES))
    p.add_argument("--plan", required=True)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    run(args.root, args.group, args.plan, args.workers, args.limit)
