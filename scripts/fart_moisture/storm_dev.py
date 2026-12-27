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
    sequence_common,
    storm_motion,
    storm_synthesis,
)
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def compare(
    before: np.ndarray, after: np.ndarray, obs: np.ndarray, base: int = 0
) -> np.ndarray:
    """Compare each challenger to the baseline on the same preceding hits."""
    if not 0 <= base < len(before):
        raise ValueError("Bad comparison index")
    pick = [*range(len(before)), base]
    counts = sequence_common.compare(before[pick], after[pick], obs[0], obs[1], 20.0)
    return counts[..., [0, 2, 1]]


def evaluate(rows: list, obs: np.ndarray, variants: dict) -> dict:
    first, second = [storm_synthesis.predict(r, variants) for r in rows]
    if not np.isfinite(obs).any(axis=(-2, -1)).all():
        raise ValueError("Missing reference")
    common = np.isfinite(obs).all(axis=0)
    match = metrics.Match(np.where(common, obs[1], np.nan), second[0])
    control = compare(first, second, obs)
    extra = compare(first, second, obs, 3)
    # Count only clear-sky breakouts and back-edge remnants that were
    # already clearly distinct from the observed precipitating area.
    active0 = (first >= 20.0) & common
    active1 = (second >= 20.0) & common
    measured = (obs >= 20.0) & common
    ground = np.stack([(~measured[0] & measured[1]), (measured[0] & ~measured[1])])
    maps = np.stack([~active0 & active1, active0 & ~active1])
    yx = ground[:, None] & maps

    def count(q: np.ndarray) -> np.ndarray:
        return np.count_nonzero(q, axis=(-2, -1))

    truth = np.broadcast_to(count(ground[:, None]), maps.shape[:2])
    timing = np.stack([truth, count(maps), count(yx)], axis=-1)
    return {
        "site": rows[1]["name"],
        "valid": rows[1]["valid"],
        "leads": rows[1]["lead"],
        "common": control,
        "prior": extra,
        "transition": timing.transpose(1, 0, 2),
        "scores": np.stack([match.score(y) for y in second]),
        "static": np.stack([match.score(y)[1] for y in first]),
        "wet": count(active0),
        "carry": count(active0 & active1),
        "reference": np.array([count(measured[0]), count(measured[0] & measured[1])]),
    }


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
