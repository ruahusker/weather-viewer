"""Generate only additional scalar features for a private Pacific experiment.

These files are not labels. The only inputs are the precomputed forecast
column and (for the optional thermal diagnostics) pre-issue observations.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_lift as lift
from scripts.r38_examples import N, geometry
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def extra_path(path: Path) -> Path:
    return path.parent / lift.VERSION / path.name


def generate(path: Path) -> bool:
    dest = extra_path(path)
    if dest.is_file():
        return False
    root = path.parent.parent
    info = json.loads(path.with_suffix(".json").read_text())
    issue = issue_hour(path.stem)
    if issue != int(info["issue"]) or info["version"] != bands.VERSION:
        raise ValueError(f"Wrong input metadata {path}")
    with np.load(root / "atmos" / path.with_suffix(".npz").name) as f:
        if int(f["issue"]) != issue:
            raise ValueError("Wrong atmospheric issue")
        state = f["state"]
    if info.get("marine"):
        from pipeline.plains.pacific_boundary import VERSION

        with np.load(root / "marine" / path.with_suffix(".npz").name) as ocean:
            if int(ocean["issue"]) != issue or str(ocean["version"]) != VERSION:
                raise ValueError("Incorrect marine issue")
            state[..., ocean["mask"]] = ocean["state"]
    state = state.astype("f")
    target = geometry()[1]
    buf = np.empty((18, N, lift.CHANNELS, 32, 32), dtype=np.int8)
    for h in range(1, 19):
        result = lift.sample(state, h, target.x, target.y)
        buf[h - 1] = (
            bands.encode(result).reshape(lift.CHANNELS, N, 32, 32).swapaxes(0, 1)
        )
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".tmp.npy")
    np.save(tmp, buf)
    tmp.replace(dest)
    return True


def read(path: Path) -> np.ndarray:
    arr = np.load(extra_path(path), mmap_mode="r")
    if arr.shape != (18, N, lift.CHANNELS, 32, 32) or arr.dtype != np.int8:
        raise ValueError("Invalid lift features")
    return arr.reshape(-1, lift.CHANNELS, 32, 32)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--features", default="physical")
    p.add_argument(
        "--years", nargs="+", type=int, default=[2025, 2024, 2023, 2022, 2021]
    )
    p.add_argument("--storms", action="store_true")
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    start = time.monotonic()
    n = 0
    roots = [opt.root, opt.root / "storms"] if opt.storms else [opt.root]
    for root in roots:
        for year in opt.years:
            for path in sorted((root / opt.features).glob(f"{year}??????.npy")):
                if generate(path):
                    n += 1
                    if n % 25 == 0 or n == 1:
                        LOG.info("%s %d %.1fs", path.stem, n, time.monotonic() - start)
    LOG.info("Complete %d %.1fs", n, time.monotonic() - start)


if __name__ == "__main__":
    main()
