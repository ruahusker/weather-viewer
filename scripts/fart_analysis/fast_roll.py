"""Reproduce the six-layer M1 test with parallel gridding and smaller scratch.

Only independent strips of the initial projection are parallel. Each forecast
hour still uses the entire national pressure solve and one common domain.
"""

from __future__ import annotations

import argparse
import logging
import resource
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import extended_grid as grid
from scripts.fart_analysis import drivers, feedback, rolling_cost
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env

LOG = logging.getLogger(__name__)
STATE = None


def init(root: Path, t: int, path: Path) -> None:
    global STATE
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    STATE = drivers.Driver.load(root, t), env.Weights(), path


def strip(job: tuple) -> int:
    step, lo, hi, first, mask = job
    d, weights, path = STATE
    g = env.Grid.strip(weights, slice(lo, hi, step), slice(step // 2, None, step))
    if not np.array_equal(g.mask, mask):
        raise ValueError("Strip geometry mismatch")
    w = g.begin(d.obs[None], d.issue, drivers.HOURS, d.surface, d.raw, d.air)
    data = np.load(path, mmap_mode="r+")
    for i in range(len(data)):
        h = i * 3
        s, u, _ = g.prepare(w, d.issue, h, d.surface[h], d.raw[h], d.air[h], False)
        target = data[i, first : first + g.n]
        target[:, 0] = s[:, 0]
        target[:, 1] = s[:, 5]
        target[:, 2:] = u[:, :6].reshape(g.n, 30)
    return g.n


def project(
    root: Path, t: int, path: Path, step: int, last: int, workers: int
) -> rolling_cost.Mesh:
    ax = [np.arange(step // 2, n, step) for n in (grid.HEIGHT, grid.WIDTH)]
    ij = tuple(np.meshgrid(*ax, indexing="ij"))
    mask = env.inside(ij)
    geo = env.geometry(ij, mask)
    width = max(1, 45000 // len(ax[1]))
    size = int(mask.sum())
    cache = np.lib.format.open_memmap(
        path, mode="w+", dtype="f", shape=(last // 3 + 1, size, 32)
    )
    del cache
    jobs = []
    n = 0
    for i in range(0, len(ax[0]), width):
        end = min(i + width, len(ax[0]))
        section = mask[i:end]
        jobs.append((step, ax[0][i], int(ax[0][end - 1]) + 1, n, section.copy()))
        n += int(section.sum())
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(root, t, path)
    ) as pool:
        total = 0
        for i, count in enumerate(pool.map(strip, jobs), 1):
            total += count
            if i % 10 == 0 or i == len(jobs):
                LOG.info("Projection %d/%d", total, size)
    if n != size or total != n:
        raise ValueError("Incomplete projection")
    return rolling_cost.Mesh(geo)


def unpack(data: np.ndarray, h: int) -> feedback.Weather:
    k, j = divmod(h, 3)
    x = data[k].copy() if j == 0 else data[k] * (1 - j / 3) + data[k + 1] * (j / 3)
    ground = np.zeros((len(x), 6), "f")
    ground[:, 0] = x[:, 0]
    ground[:, 5] = x[:, 1]
    a = feedback.Weather.raw(ground, x[:, 2:].reshape(len(x), 6, 5))
    a.pressure = a.pressure.copy()
    a.temp = a.temp.copy()
    return a


def run(root: Path, t: int, km: int, end: int, workers: int) -> None:
    if shutil.disk_usage(root).free < 17 * 1024**3:
        raise RuntimeError("Check scratch space")
    folder = root / "cost"
    folder.mkdir(exist_ok=True)
    output = folder / f"fast-{t}-{km}-{end}-{workers}.json"
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        path = Path(scratch) / "air.npy"
        mesh = project(root, t, path, km // 3, end, workers)
        solver = feedback.Update(mesh, km)
        state = base = unpack(np.load(path, mmap_mode="r"), 0)
        stamp = time.monotonic()
        LOG.info("%d km %d columns ready %.1fs", km, mesh.n, stamp - started)
        records = []
        for h in range(1, end + 1):
            tic = time.monotonic()
            future = unpack(np.load(path, mmap_mode="r"), h)
            state, water, budget = solver.step(state, base, future)
            base = future
            diff = state.change(base)
            use = state.ok & base.ok
            rms = [
                float(np.sqrt(np.mean(k[use] ** 2, dtype="d")))
                for k in np.moveaxis(diff, -1, 0)
            ]
            records.append(
                {
                    "lead": h,
                    "rms": rms,
                    "seconds": time.monotonic() - tic,
                    "wet": float(np.mean(water > 0)),
                    "closure": budget.residual,
                    "dp": float(abs(state.pressure - base.pressure).max()),
                }
            )
            del water, budget, diff
            if h in (1, 3, 12, 24, 36, 48, end):
                LOG.info(
                    "%d km F%02d %.1fs RMS %s",
                    km,
                    h,
                    time.monotonic() - started,
                    np.round(rms, 4),
                )
        finished = time.monotonic()
        summary = {
            "start": t,
            "km": km,
            "columns": mesh.n,
            "end": end,
            "workers": workers,
            "records": records,
            "projection_s": stamp - started,
            "update_s": finished - stamp,
            "total_s": finished - started,
            "max_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "child_max_rss": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            "cache_bytes": path.stat().st_size,
            "source": digest(drivers.archive(root, t)),
            "solver": digest(Path(feedback.__file__)),
            "script": digest(Path(__file__)),
        }
    LOG.info("Parallel test %.1fs %s", summary["total_s"], freeze(output, summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--km", type=int, choices=(3, 6, 9, 15), default=3)
    p.add_argument("--issue", type=int, default=482186)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    p.add_argument("--end", type=int, choices=range(3, 61, 3), default=60)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(a.root, a.issue, a.km, a.end, a.workers)
