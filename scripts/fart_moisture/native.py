"""Build matching, complete national weather fields for reconstructed launches.

Process rows with 21 extra points on either side to include the full 700 hPa
filter and gradient stencil. Retain just the central rows. Grids contain FART
predictors only. No forecasts are written to the public store.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import extended_grid as grid
from pipeline.plains.moisture import native_columns
from pipeline.plains.products import rh
from scripts.fart_moisture.environment import Grid, Weights
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.recent import ISSUES, init_hour, restore

LOG = logging.getLogger(__name__)
HEIGHT = 96
HALO = 21
RECORDS = 16
FIRST, LAST = init_hour("2026122704"), init_hour("2026122723")


def bounds(stamp: str) -> tuple[int, int]:
    t = init_hour(stamp)
    begin, end = FIRST - t, LAST - t
    if not 13 <= begin <= end <= 60:
        raise ValueError("Invalid national replay period")
    return begin, end


def setup(patch: Grid, source: tuple) -> Callable[[int, bool], tuple]:
    init, window, surface, anchors, profiles = source
    initial = patch.begin(window, init, np.arange(61), surface, anchors, profiles)

    def step(h: int, fine: bool) -> tuple:
        return patch.prepare(
            initial, init, h, surface[h], anchors[h], profiles[h], fine
        )

    return step


def prepare(folder: Path, stamp: str, weights: Weights) -> None:
    _, end = bounds(stamp)
    dest = folder / "pressure.npy"
    if dest.exists():
        return
    source = restore(folder, stamp)
    patch = Grid.strip(weights, slice(2, None, 5), slice(2, None, 5))
    step = setup(patch, source)
    tmp = dest.with_suffix(".part")
    data = np.lib.format.open_memmap(
        tmp, dtype="f4", mode="w+", shape=(end, patch.n, 31)
    )
    start = time.monotonic()
    for h in range(1, end + 1):
        ground, upper, _ = step(h, False)
        data[h - 1] = native_columns(ground, upper)
        if h % 12 == 0:
            LOG.info(
                "F%s pressure through %d in %.1f s", stamp, h, time.monotonic() - start
            )
    data.flush()
    del data
    tmp.replace(dest)


def central(first: int) -> tuple[slice, np.ndarray]:
    last = min(grid.HEIGHT, first + HEIGHT)
    source = slice(max(0, first - HALO), min(last + HALO, grid.HEIGHT))
    rows = np.nonzero(grid.mask()[source])[0] + source.start
    return source, np.flatnonzero((rows >= first) & (rows < last))


def band(
    folder: Path, stamp: str, patch: Grid, idx: np.ndarray, first: int, source: tuple
) -> None:
    start = time.monotonic()
    begin, end = bounds(stamp)
    dest = folder / f"rows-{first:04}.npy"
    if dest.exists():
        return
    tmp = dest.with_suffix(".part")
    data = np.lib.format.open_memmap(
        tmp, dtype="f2", mode="w+", shape=(end - begin + 1, len(idx), RECORDS)
    )
    step = setup(patch, source)
    prev = step(begin - 1, False)[0][:, 0].copy()
    for h in range(begin, end + 1):
        ground, upper, (fields, rate, echo) = step(h, True)
        omega = patch.geometry.pressure_motion(ground, upper, prev)
        prev = ground[:, 0].copy()
        valid = upper[:, 2, 4] > ground[:, 5]
        q = np.where(valid, rh(upper[:, 2, 0], upper[:, 2, 1]), np.nan)
        shear = np.hypot(*(upper[:, 3, 2:4] - upper[:, 1, 2:4]).T)
        fine = np.column_stack(
            (
                fields[:, 10],
                rate,
                fields[:, 13],
                fields[:, :4],
                upper[:, 1, 0],
                upper[:, 3, 0],
                shear,
                q,
                omega,
                echo,
                upper[:, 2, 2:4],
            )
        )
        data[h - begin] = fine[idx]
        if (
            not np.isfinite(data[h - begin, :, :10]).all()
            or not np.isfinite(data[h - begin, :, 12:]).all()
        ):
            raise ValueError("Invalid echo conditioning grid")
        if h == begin or h == end or h % 5 == 0:
            LOG.info(
                "%s rows %4d F%02d, %d cells in %.1fs",
                stamp,
                first,
                h,
                len(idx),
                time.monotonic() - start,
            )
        del ground, upper, fields, rate, echo, fine, omega, q, shear
    data.flush()
    del data
    tmp.replace(dest)


def seal(folder: Path, stamp: str) -> None:
    first, last = bounds(stamp)
    files = ["inputs.npz", "bridge.npz", "station.npz", "pressure.npy"]
    with np.load(folder / "inputs.npz") as z:
        summary = json.loads(str(z["meta"]))
    n = 0
    for j in range(0, grid.HEIGHT, HEIGHT):
        fname = f"rows-{j:04}.npy"
        x = np.load(folder / fname, mmap_mode="r")
        _, idx = central(j)
        if x.shape != (last - first + 1, len(idx), RECORDS):
            raise ValueError("Incomplete national conditioning tile")
        n += len(idx)
        files.append(fname)
    if n != int(grid.mask().sum()) or np.load(
        folder / "pressure.npy", mmap_mode="r"
    ).shape != (last, int(grid.mask()[2::5, 2::5].sum()), 31):
        raise ValueError("Missing domestic or extended forecast locations")
    record = {
        "stamp": stamp,
        "lead": [first, last],
        "metadata": summary,
        "cells": n,
        "files": {k: sha(folder / k) for k in files},
        "created": datetime.now(UTC).isoformat(),
    }
    (folder / "weather.json").write_text(json.dumps(record, indent=1, allow_nan=False))
    LOG.info("Sealed national reconstruction %s F%d...%d", stamp, first, last)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("stage", choices=["pressure", "native", "seal"])
    p.add_argument("--stamps", nargs="+", default=ISSUES)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if a.stage == "seal":
        for stamp in a.stamps:
            seal(a.folder / stamp, stamp)
        return
    weights = Weights()
    if a.stage == "pressure":
        for stamp in a.stamps:
            prepare(a.folder / stamp, stamp, weights)
        return
    sources = {s: restore(a.folder / s, s) for s in a.stamps}
    for i, j in enumerate(range(0, grid.HEIGHT, HEIGHT)):
        if i % a.shards != a.shard:
            continue
        pending = [
            s for s in a.stamps if not (a.folder / s / f"rows-{j:04}.npy").exists()
        ]
        if not pending:
            continue
        if shutil.disk_usage(a.folder).free < 12 * 1024**3:
            raise OSError("Insufficient scratch space")
        rows, idx = central(j)
        patch = Grid.strip(weights, rows, slice(None))
        for stamp in pending:
            band(a.folder / stamp, stamp, patch, idx, j, sources[stamp])
        del patch


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
