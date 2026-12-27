"""Apply the national continuity and moisture calculation to selected forecast hours.

Compute the pressure projection over the full domain before taking any
site samples. Use identical physical smoothing lengths for all three meshes.
Pair every resolution with the same observations in a separate program.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import extended_grid as grid
from scripts.fart_analysis import (
    balance,
    column_replay,
    drivers,
    expanded,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env
from scripts.fart_moisture.diagnostics import SUBSET
from scripts.fart_moisture.following_inputs import center

LOG = logging.getLogger(__name__)
KM = (15, 9, 6)
N = len(balance.LABELS)
DEV = "f54bc418d67d1dd6e69c7579ea76d47a32090d47086a93e57a4661f2c571a646"


def jobs(root: Path, year: int) -> list:
    if year == 2025:
        src = root / expanded.SUB / "plan.json"
        if digest(src) != DEV:
            raise ValueError("Expected larger 2025 experiment")
        result = list(map(tuple, json.loads(src.read_text())["jobs"]))
    elif year == 2026:
        result = column_replay.roster(root, year)
    else:
        raise ValueError("Unexpected year")
    return result


def groups(root: Path, year: int) -> dict:
    data = defaultdict(list)
    for site, t, h, n in jobs(root, year):
        data[t].extend((site, i) for i in range(h, h + n))
    if any(len(set(v)) != len(v) for v in data.values()):
        raise ValueError("Duplicate launch")
    return {t: sorted(v, key=lambda a: (a[1], a[0])) for t, v in sorted(data.items())}


def needed(hours: list) -> list:
    keep = set()
    for h in hours:
        k, j = divmod(h, 3)
        keep.update(range(k if j else k - 1, min(20, k + 1) + 1))
    return sorted(keep)


def extract(z: np.ndarray, step: int, at: tuple[int, int], mask: np.ndarray) -> tuple:
    r, c = env.axes(at, env.TILE, 1)
    x = (c.astype("f") - step // 2) / step
    y = (r.astype("f") - step // 2) / step

    def sample(ix: tuple, fields: tuple | None = None) -> np.ndarray:
        a, b = x[ix], y[ix]
        den = cv2.remap(mask, a, b, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Read only the nearby source for the multi-channel interpolation.
        i, j = max(0, int(b.min()) - 2), max(0, int(a.min()) - 2)
        part = z[i : int(b.max()) + 3, j : int(a.max()) + 3]
        if fields is not None:
            part = np.ascontiguousarray(part[..., fields])
        out = cv2.remap(
            part, a - j, b - i, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        result = out / np.maximum(0.05, den)[..., None]
        # The last two transport predictors are converted to physical
        # distance so that one scale is comparable to another.
        if fields is None:
            result[..., 8:10] *= step * 3
        return result.clip(-5000, 5000).astype("f2")

    return sample(SUBSET), sample(np.s_[::2, ::2], (2, 3, 12, 15))


class Solver:
    def __init__(self, km: int):
        self.step = step = km // 3
        ax = [np.arange(step // 2, n, step) for n in (grid.HEIGHT, grid.WIDTH)]
        ij = tuple(np.meshgrid(*ax, indexing="ij"))
        mask = env.inside(ij)
        geo = env.geometry(ij, mask)
        self.mask = mask.astype("f")
        self.n = int(mask.sum())
        self.physics = balance.Analysis(geo, km * 1000)
        width = max(1, 54000 // len(ax[1]))
        model = env.Weights()
        self.parts = []
        for r in range(0, len(ax[0]), width):
            end = min(len(ax[0]), r + width)
            g = env.Grid.strip(
                model,
                slice(ax[0][r], int(ax[0][end - 1]) + 1, step),
                slice(step // 2, None, step),
            )
            if not np.array_equal(g.mask, mask[r:end]):
                raise ValueError("Geometry changed")
            self.parts.append(g)

    def weather(self, driver: drivers.Driver, leads: list) -> dict:
        w = driver
        data = {i: np.empty((self.n, 46), "f") for i in leads}
        first = 0
        for g in self.parts:
            a = g.begin(w.obs[None], w.issue, drivers.HOURS, w.surface, w.raw, w.air)
            for i in leads:
                h = i * 3
                s, u, _ = g.prepare(
                    a, w.issue, h, w.surface[h], w.raw[h], w.air[h], False
                )
                data[i][first : first + g.n, :6] = s
                data[i][first : first + g.n, 6:] = u.reshape(g.n, -1)
            first += g.n
        if first != self.n:
            raise ValueError("Column count mismatch")
        return data

    def predict(self, root: Path, t: int, pairs: list) -> dict:
        d = drivers.Driver.load(root, t)
        active = sorted({h for _, h in pairs})
        cache = self.weather(d, needed(active))
        saved = []
        table = []
        idx = []
        for h in active:
            k, j = divmod(h, 3)
            a, b = (k if j else k - 1), min(k + 1, 20)
            q = (1 - j / 3) * cache[k] + j / 3 * cache[b] if j else cache[k]
            change = (cache[b][:, 0] - cache[a][:, 0]) / (3 * (b - a))
            field, stats = self.physics.diagnose(
                q[:, :6], q[:, 6:].reshape(self.n, 8, 5), change
            )
            table.append(stats)
            for p in pairs:
                if p[1] == h:
                    idx.append(p)
                    saved.append(extract(field, self.step, center(p[0]), self.mask))
            del field
        if idx != pairs:
            raise ValueError("Changed output order")
        return {
            "fine": np.stack([u[1] for u in saved]),
            "low": np.stack([u[0] for u in saved]),
            "stats": json.dumps(table, allow_nan=False),
        }


MODEL: Solver | None = None


def init(km: int) -> None:
    global MODEL
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    MODEL = Solver(km)


def one(args: tuple) -> tuple:
    if MODEL is None:
        raise RuntimeError("Missing solver")
    root, t, pairs, output, key = args
    if not output.exists():
        data = MODEL.predict(root, t, pairs)
        with output.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                **data,
                identity=key,
                t=t,
                driver=digest(drivers.archive(root, t)),
                site=[s for s, h in pairs],
                lead=[h for s, h in pairs],
            )
        output.with_suffix(".part").replace(output)
    with np.load(output, allow_pickle=False) as f:
        if (
            int(f["t"]) != t
            or str(f["identity"]) != key
            or str(f["driver"]) != digest(drivers.archive(root, t))
            or list(zip(f["site"], f["lead"], strict=True)) != pairs
        ):
            raise ValueError("Forecast key mismatch")
    return output.name, digest(output), len(pairs)


def run(root: Path, year: int, km: int, workers: int, limit: int) -> None:
    folder = root / "resolution" / str(year) / str(km)
    folder.mkdir(exist_ok=True, parents=True)
    tasks = groups(root, year)
    key = freeze(
        folder / "identity.json",
        {
            "code": digest(Path(__file__)),
            "physics": digest(Path(balance.__file__)),
            "km": km,
            "year": year,
            "entries": {str(h): v for h, v in tasks.items()},
        },
    )
    items = [(root, t, q, folder / f"{t}.npz", key) for t, q in tasks.items()]
    if limit:
        items = items[:limit]
    if shutil.disk_usage(folder).free < 30 * 1024**3 or (km == 6 and workers > 4):
        raise RuntimeError("Check available storage and memory")
    begin = time.monotonic()
    seen = 0
    files = {}
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(km,)
    ) as pool:
        for i, (k, sha, n) in enumerate(pool.map(one, items), 1):
            seen += n
            files[k] = sha
            if i == 1 or i % 6 == 0 or i == len(items):
                LOG.info(
                    "%d km %d %d/%d %d frames %.2fs",
                    km,
                    year,
                    i,
                    len(items),
                    seen,
                    time.monotonic() - begin,
                )
    if not limit:
        LOG.info(
            "Resolution %s",
            freeze(
                folder / "receipt.json",
                {"identity": key, "count": seen, "files": files},
            ),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--year", type=int, choices=(2025, 2026), required=True)
    p.add_argument("--km", type=int, choices=KM, required=True)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.year, a.km, a.workers, a.limit)
