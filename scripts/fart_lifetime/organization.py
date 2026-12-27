"""Describe echo size and spacing in opened 2025 weather.

Count pairs on both axes and in both directions. Each neighbor must be
measured. Small echo components cut by a missing observation or the patch
boundary are censored. The conditional wet-neighbor rate asks whether rain
is grouped, separately from the total number of predicted wet grid cells.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_lifetime import inventory, lifecycle, weather
from scripts.fart_moisture import episode_pairs
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
RADII = (1, 3, 6, 11, 21)
LEVELS = (5, 20)
COLUMNS = ("area", "total", "objects", "up_to_8", "up_to_35", "inside")


def sums(wet: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Aggregate counts with missing data on a 3 km patch."""
    if known.dtype != bool or wet.dtype != bool or known.shape != wet.shape:
        raise ValueError("Invalid pixel mask")
    active = wet & known
    count, ids, stats, _ = cv2.connectedComponentsWithStats(
        active.astype("u1"), connectivity=8
    )
    edge = cv2.erode(
        known.astype("u1"),
        np.ones((3, 3), "u1"),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    ignore = np.bincount(ids[active & (edge == 0)], minlength=count) > 0
    ignore[0] = True
    sizes = stats[~ignore, cv2.CC_STAT_AREA]
    row = [
        active.sum(),
        known.sum(),
        len(sizes),
        sizes[sizes <= 8].sum(),
        sizes[sizes <= 35].sum(),
        sizes.sum(),
    ]
    for n in RADII:
        shared = possible = 0
        for a, v in [(active, known), (active.T, known.T)]:
            shared += 2 * (a[n:] & a[:-n]).sum()
            possible += (a[n:] & v[:-n]).sum() + (v[n:] & a[:-n]).sum()
        row.extend((shared, possible))
    return np.asarray(row, dtype="i8")


def summary(values: np.ndarray) -> dict:
    a, n, objects, tiny, small, inside = values[: len(COLUMNS)]
    pairs = values[len(COLUMNS) :].reshape(-1, 2)
    return {
        "area": float(a / n),
        "objects": int(objects),
        "tiny": float(tiny / inside),
        "small": float(small / inside),
        "uncensored_fraction": float(inside / a),
        "neighbor": {
            str(3 * k): float(u / v) for k, (u, v) in zip(RADII, pairs, strict=True)
        },
    }


def run(root: Path, folder: Path, modes: list[str], history: str, seal: str) -> None:
    if folder.exists() or len(set(modes)) != len(modes):
        raise ValueError("Repeated diagnostic")
    rules = [lifecycle.options()[k] for k in modes]
    model = lifecycle.Learner.open(root / "lifetime", history, True, seal)
    if any(r.keep for r in rules) != (model.extra is not None):
        raise ValueError("Wrong conditional source")
    names = ["observed", "r29", *modes]
    counts = np.zeros((len(names), len(LEVELS), len(COLUMNS) + 2 * len(RADII)), "i8")
    n = 0
    start = time.monotonic()
    for i, (rows, y) in enumerate(episode_pairs.development(root / "episodes")):
        row = rows[-1]
        h = int(row["lead"])
        if h < 36:
            continue
        valid = np.isfinite(y[-1]) & row["support"]
        state = model.patch(row)
        maps = [y[-1], state.base] + [rule.apply(state, h) for rule in rules]
        for j, z in enumerate(maps):
            for k, t in enumerate(LEVELS):
                counts[j, k] += sums(z >= t, valid)
        n += 1
        if n % 500 == 0:
            LOG.info("Measured %d patches in %.1fs", n, time.monotonic() - start)
    if (
        n != 4932
        or i + 1 != 6576
        or not np.array_equal(counts[0] % 3, np.zeros_like(counts[0]))
    ):
        raise ValueError("Mismatched 2025 cases")
    payload = {
        "count": n,
        "calendar": episode_pairs.RECEIPT,
        "field": inventory.FIELD,
        "fit": seal,
        "history": history,
        "code": {p.name: sha(p) for p in [Path(__file__), Path(lifecycle.__file__)]},
        "sums": counts.tolist(),
        "modes": names,
        "scores": {},
    }
    for j, key in enumerate(names):
        payload["scores"][key] = {
            str(t): summary(counts[j, k]) for k, t in enumerate(LEVELS)
        }
    weather.keyfile(folder, payload)
    LOG.info("Echo size and spacing %s", sha(folder))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("modes", nargs="+", choices=list(lifecycle.options()))
    cli.add_argument("--history", default="none")
    cli.add_argument("--seal", default="")
    a = cli.parse_args()
    run(a.root, a.output, a.modes, a.history, a.seal)
