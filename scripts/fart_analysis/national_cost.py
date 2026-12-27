"""Measure observation-only pressure adjustment and water supply at multiple resolutions.

Operate on FART's own provisional station predictions and pressure profiles.
Use every third provisional hour as a background and interpolate the hourly
air columns. No new observations later than issue are read. Geometry and
solver cover the full forecast area. No map rendering or publication.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import resource
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import extended_grid as grid
from scripts.fart_analysis import balance, drivers
from scripts.fart_analysis.calendar import digest
from scripts.fart_moisture import environment as env

LOG = logging.getLogger(__name__)


def project(
    step: int, d: drivers.Driver, work: Path, base: env.Weights, last: int
) -> tuple:
    ax = [np.arange(step // 2, n, step) for n in (grid.HEIGHT, grid.WIDTH)]
    ij = tuple(np.meshgrid(*ax, indexing="ij"))
    mask = env.inside(ij)
    geo = env.geometry(ij, mask)
    width = max(1, 45000 // len(ax[1]))
    leads = np.arange(0, last + 1, 3)
    size = int(mask.sum())
    # Interpolate in strips to bound working memory on the M1. The physics
    # calculation below always operates over the entire connected field.
    path = work / "tmp.npy"
    data = np.lib.format.open_memmap(
        path, mode="w+", dtype="f", shape=(len(leads), size, 46)
    )
    n = 0
    for r in range(0, len(ax[0]), width):
        end = min(len(ax[0]), r + width)
        g = env.Grid.strip(
            base,
            slice(ax[0][r], int(ax[0][end - 1]) + 1, step),
            slice(step // 2, None, step),
        )
        if not np.array_equal(g.mask, mask[r:end]):
            raise ValueError("Wrong geometry")
        w = g.begin(d.obs[None], d.issue, drivers.HOURS, d.surface, d.raw, d.air)
        for i, h in enumerate(leads):
            s, u, _ = g.prepare(
                w, d.issue, int(h), d.surface[h], d.raw[h], d.air[h], False
            )
            data[i, n : n + g.n, :6] = s
            data[i, n : n + g.n, 6:] = u.reshape(g.n, -1)
        n += g.n
        del g
        if step == 1 and end < len(ax[0]) and r // width % 3 == 2:
            # Release completed file mappings on the 16 GiB M1. Each set
            # of strips still uses exactly the same single-precision cells.
            data.flush()
            del data
            data = np.load(path, mmap_mode="r+")
            LOG.info("3 km %d/%d columns projected", n, size)
    if n != size:
        raise ValueError("Missing points")
    data.flush()
    del data
    gc.collect()
    return geo, path


def background(cache: np.ndarray, h: int) -> tuple:
    k, j = divmod(h, 3)
    t = cache[k].copy() if not j else cache[k] * (1 - j / 3) + cache[k + 1] * (j / 3)
    i = max(0, k - 1) if j == 0 else k
    last = min(k + 1, len(cache) - 1)
    dpdt = (cache[last, :, 0] - cache[i, :, 0]) / (3 * (last - i))
    return t[:, :6], t[:, 6:].reshape(len(t), 8, 5), dpdt


def advance(state: np.ndarray, z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Move short-lived condensate and let it fall out or evaporate.

    This is a tracer diagnostic. It is not a conserved rainfall accumulation.
    """
    if state.shape != z.shape[:2] or mask.shape != state.shape:
        raise ValueError("Hydrometeor grid mismatch")
    y, x = np.indices(mask.shape, dtype="f")
    prior = cv2.remap(
        state,
        x - z[..., 8],
        y - z[..., 9],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    survival = 0.55 * np.exp(-z[..., 5] / 12.0)
    return np.where(mask, z[..., 1] + survival * prior, 0.0).astype("f")


def one(
    root: Path,
    step: int,
    d: drivers.Driver,
    weights: env.Weights,
    setup: float,
    last: int,
) -> dict:
    if shutil.disk_usage(root).free < 18 * 1024**3:
        raise RuntimeError("Check scratch area")
    with tempfile.TemporaryDirectory(dir=root) as temp:
        start = time.monotonic()
        g, path = project(step, d, Path(temp), weights, last)
        solver = balance.Analysis(g, step * 3000)
        stamp = time.monotonic()
        LOG.info(
            "%d km %d columns, provisional gridding %.2fs",
            step * 3,
            g.mask.sum(),
            stamp - start,
        )
        state = np.zeros(g.mask.shape, "f")
        info = []
        for h in range(last + 1):
            when = time.monotonic()
            # Close the map before allocating the full physics workspace.
            # background() returns independent arrays for both its branches.
            raw = background(np.load(path, mmap_mode="r"), h)
            z, record = solver.diagnose(*raw)
            del raw
            state = advance(state, z, g.mask)
            info.append(
                {
                    **record,
                    "time": time.monotonic() - when,
                    "reservoir": float(state.mean()),
                }
            )
            del z
            if h in (0, 12, 36, last):
                LOG.info(
                    "%d km F%02d %.2fs %s",
                    step * 3,
                    h,
                    time.monotonic() - start,
                    info[-1],
                )
        end = time.monotonic()
        return {
            "km": step * 3,
            "columns": int(g.mask.sum()),
            "hours": len(info),
            "issue": d.issue,
            "source": digest(drivers.archive(root, d.issue)),
            "solver": digest(Path(balance.__file__)),
            "run": digest(Path(__file__)),
            "load_s": setup,
            "projection_s": stamp - start,
            "physics_s": end - stamp,
            "total_s": end - start + setup,
            "max_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "cache_bytes": path.stat().st_size,
            "records": info,
        }


def run(root: Path, issue: int, spacings: list[int], last: int, tag: str) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start = time.monotonic()
    forecast = drivers.Driver.load(root, issue)
    weights = env.Weights()
    load = time.monotonic() - start
    folder = root / "cost"
    folder.mkdir(exist_ok=True)
    for km in spacings:
        out = folder / f"{tag}-{issue}-{km}-{last}.json"
        result = one(root, km // 3, forecast, weights, load, last)
        out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        LOG.info("Finished %s in %.2fs %s", out.name, result["total_s"], digest(out))
        gc.collect()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--issue", type=int, default=482186)
    p.add_argument(
        "--km", nargs="+", type=int, choices=(3, 6, 9, 15, 30), default=[15, 9, 6]
    )
    p.add_argument("--last", type=int, default=60, choices=range(3, 61, 3))
    p.add_argument("--tag", default="initial")
    a = p.parse_args()
    if not a.tag.isalnum():
        raise ValueError("Invalid test name")
    run(a.root, a.issue, a.km, a.last, a.tag)
