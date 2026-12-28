"""Equal-area diagnosis allowing multiple disjoint cohorts at the same valid hour.

Several development launches have overlapping triplets at distinct sites.
Verify each roster against the pinned launch plan instead of assuming exactly
one 16-site cohort. Only group after validating every (site, lead) identity.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import cases, displacement, upstream
from scripts.fart_unified import arrays, compare, quality

LOG = logging.getLogger(__name__)


def groups(info: dict, t: int, sites: np.ndarray, h: np.ndarray) -> list:
    expect = [(s, u + k) for s, u in cases.pairs(info, t) for k in range(3)]
    actual = list(zip(sites, h, strict=True))
    if actual != expect or len(set(actual)) != len(actual) or not actual:
        raise ValueError("Unknown or repeated verification")
    return [(int(u), np.flatnonzero(h == u)) for u in sorted(set(h.tolist()))]


def evaluate(job: tuple) -> list:
    root, trial, group, pin, t = job
    cv2.setNumThreads(1)
    fc = quality.Sealed(root, trial, group, pin)
    sites, h, p, y, _, _ = fc.load(t)
    ref = compare.Reference(root, group)
    base, _ = ref.aligned(t, sites, h)
    result = []
    for lead, ix in groups(ref.info, t, sites, h):
        fields = np.stack(
            [
                [compare.enlarge(row[k, ..., 1]) for row in p[ix]]
                for k in range(p.shape[1])
            ]
        )
        result.append(
            (t, lead, len(ix), compare.ranks(y[ix], base[ix], fields, 100 * t + lead))
        )
    return result


def run(root: Path, trial: str, group: str, pin: str, workers: int) -> None:
    if group not in compare.CONTROLS or not 1 <= workers <= 8:
        raise ValueError("Development only")
    fc = quality.Sealed(root, trial, group, pin)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for scores in pool.map(
            evaluate, [(root, trial, group, pin, t) for t in fc.issues]
        ):
            rows.extend(scores)
    t, h, count, fields = map(np.stack, zip(*rows, strict=True))
    result = {}
    for low, high in compare.BANDS:
        valid = (h >= low) & (h <= high)
        result[f"{low}-{high}"] = {
            name: compare.analyze(fields[valid, j], t[valid])
            for j, name in enumerate(compare.MODES)
        }
    report = {
        "arms": ["r29a", *fc.arms],
        "scores": result,
        "prediction": pin,
        "reference": compare.CONTROLS[group],
        "labels": arrays.OUTCOMES[group],
        "draws": quality.DRAWS,
        "source": digest(Path(__file__)),
        "modules": {
            m.__name__: digest(Path(m.__file__))
            for m in (compare, displacement, upstream, cases)
        },
        "hour_rosters": {str(n): int((count == n).sum()) for n in np.unique(count)},
    }
    LOG.info("Placement %s", freeze(fc.dest / "ranking.json", report))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("trial")
    p.add_argument("group", choices=tuple(compare.CONTROLS))
    p.add_argument("--pin", required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.root, args.trial, args.group, args.pin, args.workers)
