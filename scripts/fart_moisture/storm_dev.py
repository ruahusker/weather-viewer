"""Compare forecast-only transport adjustments against 2025 paired hours."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_moisture import (
    episode_pairs,
    metrics,
    storm_motion,
    storm_scores,
    storm_synthesis,
)
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def evaluate(rows: list, obs: np.ndarray, variants: dict) -> dict:
    first, second = [storm_synthesis.predict(r, variants) for r in rows]
    return storm_scores.results(rows, obs, first, second)


def run(root: Path, dest: Path, variants: dict, limit: int = 0, step: int = 1) -> None:
    if dest.exists() or next(iter(variants)) != "selected":
        raise ValueError("Expected the first sequence candidate and a new output path")
    t = time.monotonic()
    scores = []
    for n, (rows, obs) in enumerate(episode_pairs.development(root, limit, step)):
        scores.append(evaluate(rows, obs, variants))
        if n == 0 or (n + 1) % 100 == 0:
            LOG.info("%s comparisons in %.1f s", n + 1, time.monotonic() - t)
    meta = {
        "code": sha(Path(__file__)),
        "scores": sha(Path(storm_scores.__file__)),
        "steering": sha(Path(storm_motion.__file__)),
        "mapping": sha(Path(storm_synthesis.__file__)),
        "forecast": episode_pairs.FORECAST,
        "observed": episode_pairs.OBSERVED,
        "limit": limit,
        "step": step,
        "designs": {k: asdict(v) for k, v in variants.items()},
    }
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            info=json.dumps(meta, allow_nan=False),
            levels=metrics.LEVELS,
            methods=(*storm_synthesis.BASE, *variants),
            columns=metrics.TOTALS,
            **{k: np.stack([s[k] for s in scores]) for k in scores[0]},
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("%s paired hours complete in %.1f s", len(scores), time.monotonic() - t)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--variants", nargs="+")
    args = parser.parse_args()
    versions = storm_synthesis.designs()
    if args.variants:
        versions = {k: versions[k] for k in args.variants}
    run(args.root, args.path, versions, args.limit, args.step)
