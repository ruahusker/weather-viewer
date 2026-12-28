"""Development-only concurrency check for paired CPU issue assembly on Vibe.

No radar scores are calculated. Rebuild one issue per development season
at the same time. Require exact historical control and candidate maps before
using the same single-core-per-issue policy on two different launches.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import portable_pairs as pairs

LOG = logging.getLogger(__name__)
PINS = {
    "extra": "6c739d1d2171add59e8d652ecac67d33946604cdda219a72548933f4b2f0a1f8",
    "fit": "8bc244ec00813d23f5820ec6987d9bead12d0f084cec2e5f74dade075fda4758",
}


def rebuild(task: tuple) -> dict:
    root, g = task
    start = time.monotonic()
    path = root / "unified"
    folder = path / "portable-pairs-v3" / g
    rec = archive.read(folder / "receipt.json", PINS[g])
    policy = archive.read(folder / "method.json", rec["method"])
    spec = pairs.design(g)
    info = cases.load(root, g, spec["plan"])
    t = min(cases.launches(info))
    if (
        any(policy[k] != v for k, v in spec.items())
        or torch.get_num_threads() != 1
        or cv2.getNumThreads() != 1
    ):
        raise ValueError("Different CPU method or thread count")
    bank = pairs.model.Model(root)
    sample = bank.inputs(root, info, t, path, check=True)
    if sample.inputs != policy["sources"][str(t)]:
        raise ValueError("Mismatched sensors")
    sample.row.m = bank.forecast(sample)
    expected, dry = pairs.read_pair(
        folder / f"{t}.npz", rec["files"][str(t)], info, t, rec["method"]
    )
    pairs.validate(info, t, sample.row, sample.dry)
    if not np.array_equal(dry, sample.dry) or not all(
        np.array_equal(getattr(expected, k), getattr(sample.row, k))
        for k in ("s", "h", "b", "m", "mask")
    ):
        raise ValueError("Forecast changed")
    return {
        "t": t,
        "group": g,
        "frames": len(expected.s),
        "sha": rec["files"][str(t)],
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "wall": time.monotonic() - start,
    }


def check(root: Path) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    path = root / "unified"
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("fork")) as pool:
        records = list(pool.map(rebuild, [(root, g) for g in PINS]))
    return freeze(
        path / "qc/worker-check.json",
        {
            "records": records,
            "wall": time.monotonic() - start,
            "inputs": PINS,
            "source": digest(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Two-issue replay %s", check(parser.parse_args().root))
