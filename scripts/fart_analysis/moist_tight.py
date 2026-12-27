"""Compare a tighter mesh on the same representative 2025 cases as the 30 km model."""

from __future__ import annotations

import argparse
import logging
import time
from collections import defaultdict
from pathlib import Path

import cv2
import torch

from scripts.fart_analysis import moist, moist_archive, resolution
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env

LOG = logging.getLogger(__name__)


def select(groups: dict) -> dict:
    # A single launch per day, selected by coverage of both lead bands.
    # No weather values, observation availability or scores enter the choice.
    candidates = defaultdict(list)
    for t, sites in groups.items():
        early = sum(h < 36 for _, h in sites)
        candidates[t // 24].append(
            (min(early, len(sites) - early), len(sites), -max(h for _, h in sites), t)
        )
    return {max(c)[-1]: groups[max(c)[-1]] for _, c in sorted(candidates.items())}


def run(root: Path, tag: str, km: int, stripe: int, workers: int) -> None:
    if not tag.isalnum():
        raise ValueError("Bad test name")
    plan = select(resolution.groups(root, 2025))
    if len(plan) != 24 or sum(len(v) for v in plan.values()) != 3159:
        raise ValueError("Different development sample")
    folder = root / "moist" / tag
    folder.mkdir(exist_ok=True, parents=True)
    pin = freeze(
        folder / "method.json",
        {
            "km": km,
            "levels": 12,
            "dt": moist.DT[km],
            "workers": workers,
            "code": digest(Path(__file__)),
            "archive": digest(Path(moist_archive.__file__)),
            "solver": digest(moist.SOURCE),
            "interface": digest(Path(moist.__file__)),
            "schedule": {str(k): v for k, v in plan.items()},
            "data": resolution.DEV,
        },
    )
    lib = moist.compile_model(root / "moist/bin")
    release = env.Weights()
    begin = time.monotonic()
    files = {}
    tasks = list(plan.items())[stripe::2]
    for i, (t, sites) in enumerate(tasks, 1):
        tic = time.monotonic()
        key, count = moist_archive.process(
            root, t, sites, lib, release, km, 12, workers, folder, pin
        )
        files[str(t)] = key
        LOG.info(
            "%s %d/%d at %d, %d samples %.1fs total %.1fs",
            tag,
            i,
            len(tasks),
            t,
            count,
            time.monotonic() - tic,
            time.monotonic() - begin,
        )
    LOG.info(
        "Done %s",
        freeze(folder / f"receipt-{stripe}.json", {"method": pin, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tag")
    parser.add_argument("--km", type=int, choices=(9, 12, 15), default=12)
    parser.add_argument("--stripe", type=int, choices=(0, 1), required=True)
    parser.add_argument("--workers", type=int, default=7, choices=range(1, 9))
    args = parser.parse_args()
    run(args.root, args.tag, args.km, args.stripe, args.workers)
