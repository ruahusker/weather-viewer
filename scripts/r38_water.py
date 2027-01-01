"""Save compact r38 training features, separately from all verifying data."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_airmass as air
from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_boundary as coast
from pipeline.plains import pacific_front as front
from pipeline.plains import pacific_moisture as water
from pipeline.plains import pacific_transport as tr
from scripts.r38_examples import N, geometry
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def read(path: Path) -> np.ndarray:
    """Load aligned 12 km water features for the radar network."""
    file = path.parent.parent / "training/layers" / path.with_suffix(".npz").name
    with np.load(file) as a:
        if (
            str(a["version"]) != air.VERSION
            or int(a["issue"]) != issue_hour(path.stem)
            or not np.array_equal(a["leads"], np.arange(1, 19))
        ):
            raise ValueError("Moisture and forecast disagree")
        x = a["x"]
    if x.shape != (18, N, water.CHANNELS, 32, 32) or x.dtype != np.int8:
        raise ValueError("Incorrect water budget shape")
    return x.reshape(-1, water.CHANNELS, 32, 32)


def prepare(root: Path, stamp: str, *, sites: bool = True) -> bool:
    if not 2021 <= int(stamp[:4]) <= 2025:
        raise ValueError("Reserved year")
    issue = issue_hour(stamp)
    name = f"{stamp}.npz"
    target = root / "training/water" / name
    windows = root / "training/layers" / name
    if target.is_file() and (windows.is_file() or not sites):
        with np.load(target) as f:
            if str(f["version"]) != air.VERSION or int(f["issue"]) != issue:
                raise ValueError("Use a new experiment directory")
        return False
    inputs = [
        root / k / name for k in ("atmos", "marine", "archive/goes", "archive/history")
    ]
    if not all(p.exists() for p in inputs):
        return False
    with (
        np.load(inputs[0]) as data,
        np.load(inputs[1]) as change,
        np.load(inputs[2]) as goes,
        np.load(inputs[3]) as history,
    ):
        if (
            int(data["issue"]) != issue
            or int(change["issue"]) != issue
            or str(change["version"]) != coast.VERSION
        ):
            raise ValueError("Wrong boundary issue")
        state = data["state"]
        state[..., change["mask"]] = change["state"]
        model = air.Analysis(issue, state.astype("f"), data["mw"], goes, history)
    if sites:
        focus = geometry()[1]
        local = np.empty((18, N, water.CHANNELS, 32, 32), np.int8)
    coarse = []
    for h, layer, context in model.evolve():
        if context is not None:
            coarse.append(context)
        if sites:
            vals = bands.encode(tr.sample(layer, focus.x, focus.y))
            local[h - 1] = vals.reshape(water.CHANNELS, N, 32, 32).swapaxes(0, 1)

    def save(file: Path, x: np.ndarray, leads: tuple) -> None:
        file.parent.mkdir(exist_ok=True, parents=True)
        tmp = file.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, issue=issue, version=air.VERSION, leads=leads, x=x)
        tmp.replace(file)

    if sites:
        save(windows, local, tuple(range(1, 19)))
    save(target, np.stack(coarse), front.LEADS)
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--years", type=int, nargs="+", default=[2025, 2024, 2023, 2022, 2021]
    )
    p.add_argument("--shard", type=int, nargs=2, default=(0, 1))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--skip-sites", action="store_true")
    opt = p.parse_args()
    if not 0 <= opt.shard[0] < opt.shard[1]:
        p.error("Invalid split")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    start = time.monotonic()
    n = 0
    for year in opt.years:
        paths = sorted((opt.root / "marine").glob(f"{year}??????.npz"))
        for path in paths[opt.shard[0] :: opt.shard[1]]:
            if not prepare(opt.root, path.stem, sites=not opt.skip_sites):
                continue
            n += 1
            if n == 1 or n % 10 == 0:
                LOG.info("%s %d %.1fs", path.stem, n, time.monotonic() - start)
            if opt.limit and n >= opt.limit:
                return
    LOG.info("Complete %d in %.1fs", n, time.monotonic() - start)


if __name__ == "__main__":
    main()
