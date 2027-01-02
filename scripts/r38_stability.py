"""Development-only sensitivity of the two r38 estimates to intensity thresholds.

The inputs are compressed paired 2025 predictions after the coastal blend.
This is an approximate diagnostic. Score a fresh pass over the full native
grid before making any decision about deployment.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.pacific_consensus import fuse
from scripts.r38_pair_screen import check, data
from scripts.r38_verify import box

LOG = logging.getLogger(__name__)
TESTS = {
    20: (19, 19.5, 20, 20.5, 21),
    35: (33, 34, 35, 36, 37),
    45: (41, 42, 43, 44, 45),
}


def evaluate(root: Path, first: str, second: str, modes: list[str]) -> dict:
    files = check(root, first, second)
    if not files or any(not p.stem.startswith("2025") for p in files):
        raise ValueError("Expected development year only")
    accum = np.zeros((len(modes), len(TESTS), 5, 18, 7), dtype="d")
    for i, path in enumerate(files):
        a, b, obs, cap = data(root, path, second)
        grid = [fuse(a, b, name) for name in modes]
        for j, (event, choices) in enumerate(TESTS.items()):
            valid = obs > -100
            if event >= 35:
                valid &= ~((cap < event) & (obs >= cap))
            wet = valid & (obs >= event)
            clear = valid & (obs < 5)
            n = box(valid, 11)
            w = np.where(n >= 30.25, 1 / n.clip(1), 0) * valid
            ref = box(wet, 11) * w
            for m, value in enumerate(grid):
                for k, cut in enumerate(choices):
                    called = valid & (value >= cut)
                    p = box(called, 11) * w
                    for z, x in enumerate(
                        (
                            wet,
                            clear,
                            called,
                            called & wet,
                            called & clear,
                            2 * ref * p,
                            p * p + ref * ref,
                        )
                    ):
                        accum[m, j, k, :, z] += x.sum((1, 2, 3), dtype="d")
        if i % 20 == 0:
            LOG.info("Checked %s %d of %d", first, i + 1, len(files))
    report = {}
    for m, name in enumerate(modes):
        report[name] = {}
        for band, ix in [("middle", slice(3, 12)), ("total", slice(18))]:
            report[name][band] = {}
            for j, event in enumerate(TESTS):
                y, clear, count, hits, false, num, den = accum[m, j, :, ix].sum(1).T
                report[name][band][event] = {
                    label: value.round(6).tolist()
                    for label, value in (
                        ("fss", num / den.clip(1e-9)),
                        ("detection", hits / y.clip(1)),
                        ("far", 1 - hits / count.clip(1)),
                        ("false", 1000 * false / clear.clip(1)),
                    )
                }
    return {
        "paired": [first, second],
        "n": len(files),
        "cuts": TESTS,
        "results": report,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("first")
    p.add_argument("second")
    p.add_argument("dest", type=Path)
    p.add_argument("--modes", nargs="+", default=["taper", "overlap", "minimum"])
    opt = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    summary = evaluate(opt.root, opt.first, opt.second, opt.modes)
    opt.dest.write_text(json.dumps(summary, allow_nan=False, indent=2))
    LOG.info("Saved %s", opt.dest)


if __name__ == "__main__":
    main()
