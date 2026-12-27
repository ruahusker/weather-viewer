"""Run full-domain physics for 2025 development. Retain matched 15 km samples.

A report hour is available immediately when the solver crosses it. No radar
is read here. At every grid spacing both mass and transport are evolved
over the entire region from F00, even when verifying only F36-60.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import drivers, moist, national_cost, resolution
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import environment as env
from scripts.fart_moisture.diagnostics import SUBSET

LOG = logging.getLogger(__name__)


def sample(v: np.ndarray, mesh: moist.Domain, site: str) -> np.ndarray:
    step = mesh.km // 3
    x = env.axes(resolution.center(site), env.TILE, 1)
    y, col = [((k[SUBSET].astype("f") - step // 2) / step).astype("f") for k in x]

    def map_grid(z: np.ndarray) -> np.ndarray:
        return cv2.remap(z, col, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    den = map_grid(mesh.mask.astype("f"))
    if not den.any():
        raise ValueError("Uncovered site")
    fields = map_grid(v) / np.maximum(den, 0.01)[..., None]
    return np.dstack((fields, den))


def process(
    root: Path,
    t: int,
    sites: list,
    lib,
    release,
    km: int,
    nz: int,
    workers: int,
    folder: Path,
    pin: str,
) -> tuple:
    dest = folder / f"{t}.npz"
    if dest.is_file():
        with np.load(dest, allow_pickle=False) as a:
            if (
                str(a["pin"]) != pin
                or digest(drivers.archive(root, t)) != str(a["source"])
                or list(zip(a["site"].tolist(), a["lead"].tolist(), strict=True))
                != sites
            ):
                raise ValueError("Changed physical study")
        return digest(dest), len(sites)
    times = defaultdict(list)
    for site, h in sites:
        times[h].append(site)
    source = digest(drivers.archive(root, t))
    d = drivers.Driver.load(root, t)
    grids = []
    stats = []
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        g, path = national_cost.project(
            km // 3, d, Path(scratch), release, (max(times) + 2) // 3 * 3
        )
        cache = np.load(path, mmap_mode="r")
        mesh = moist.Domain.project(g, km)
        data = np.zeros((*mesh.mask.shape, len(moist.FIELDS)), "f")
        left = moist.reference(cache[0], mesh, nz)
        state = moist.Solver(lib, mesh, left, workers, moist.DT[km])
        for h in range(1, max(times) + 1):
            index = (h - 1) % 3
            if not index:
                right = moist.reference(cache[1 + (h - 1) // 3], mesh, nz)
            v = state.advance(left, right, index)
            r = moist.audit(v)
            stats.append(
                (
                    r["maxima"]["max_cfl"],
                    r["water_max_mm"],
                    r["means"]["rain"],
                    r["wet_fraction"],
                    r["maxima"]["wind_change"],
                )
            )
            if h in times:
                data[mesh.mask] = v[:, moist.FIELDS]
                grids.extend(sample(data, mesh, s) for s in times[h])
            if index == 2:
                left = right
        del cache
    x = np.stack(grids)
    if (
        x.shape != (len(sites), 25, 25, len(moist.FIELDS) + 1)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Missing physics")
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            site=[s for s, h in sites],
            lead=[h for s, h in sites],
            x=x,
            pin=pin,
            source=source,
            issue=t,
            stats=stats,
        )
    dest.with_suffix(".part").replace(dest)
    return digest(dest), len(sites)


def schedule(root: Path, mode: str) -> dict:
    groups = resolution.groups(root, 2025)
    # Fit launch dates in order of initial UTC within each round.
    order = (2, 22, 14, 6, 10, 18)
    if mode == "pair":
        order = order[:2]
    return {t: g for j in order for t, g in groups.items() if t % 24 == j}


def run(
    root: Path,
    km: int,
    nz: int,
    workers: int,
    mode: str,
    tag: str,
    stripe: int,
    total: int,
) -> None:
    if not tag.isalnum() or not 0 <= stripe < total:
        raise ValueError("Check experiment setup")
    folder = root / "moist" / tag
    folder.mkdir(exist_ok=True, parents=True)
    lib = moist.compile_model(root / "moist/bin")
    receipt = folder / "method.json"
    method = {
        "km": km,
        "levels": nz,
        "input": resolution.DEV,
        "schedule": mode,
        "workers": workers,
        "total": total,
        "solver": digest(moist.SOURCE),
        "interface": digest(Path(moist.__file__)),
        "code": digest(Path(__file__)),
        "projection": digest(Path(national_cost.__file__)),
        "columns": (*moist.SAVED, "support"),
    }
    pin = freeze(receipt, method)
    if read(receipt)["solver"] != digest(moist.SOURCE):
        raise ValueError("Unexpected solver")
    tasks = list(schedule(root, mode).items())[stripe::total]
    release = env.Weights()
    start = time.monotonic()
    count = 0
    files = {}
    for i, (t, sites) in enumerate(tasks, 1):
        tic = time.monotonic()
        sha, n = process(root, t, sites, lib, release, km, nz, workers, folder, pin)
        files[str(t)] = sha
        count += n
        LOG.info(
            "%s %d/%d at %d, %d maps %.2fs total %.1fs",
            tag,
            i,
            len(tasks),
            t,
            n,
            time.monotonic() - tic,
            time.monotonic() - start,
        )
    LOG.info(
        "Complete %s %d %s",
        tag,
        count,
        freeze(
            folder / f"receipt-{stripe}.json",
            {"method": pin, "count": count, "files": files},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag")
    p.add_argument("--km", type=int, choices=tuple(moist.DT), default=30)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--mode", choices=("pair", "all"), default="all")
    p.add_argument("--stripe", type=int, default=0)
    p.add_argument("--total", type=int, default=2)
    a = p.parse_args()
    run(a.root, a.km, a.layers, a.workers, a.mode, a.tag, a.stripe, a.total)
