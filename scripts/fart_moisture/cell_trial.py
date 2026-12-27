"""Check late forecast detail across the radar intensity range on paired development dates."""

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
    storm_cells,
    storm_layers,
    storm_refresh,
    storm_scores,
    storm_synthesis,
)
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
EXTRA = (5, 10, 15, 20, 25, 30, 35)


def forecast(row: dict, prior: storm_synthesis.Response, variants: dict) -> np.ndarray:
    state = storm_synthesis.State.from_patch(row)
    previous = prior.predict(state)
    reference = row["reference"]
    samples = [*reference, previous]
    for option in variants.values():
        dbz = option.predict(state, int(row["lead"]), reference, previous)
        control = samples[option.anchor]
        threshold = 20 if option.edge else 35
        if (
            not np.isfinite(dbz).all()
            or np.any((dbz >= 5) & ~state.support)
            or not np.array_equal(dbz >= threshold, control >= threshold)
            or not np.array_equal(
                dbz[control >= threshold], control[control >= threshold]
            )
        ):
            raise ValueError("Core or support changed")
        samples.append(dbz)
    return np.stack(samples)


def details(first: np.ndarray, second: np.ndarray, target: np.ndarray) -> dict:
    """Include levels between the training thresholds to detect bunching."""
    match = np.isfinite(target).all(0)
    old = first[:, match]
    new = second[:, match]
    history = target[:, match]
    rows = []
    for t in EXTRA:
        truth = history >= t
        forecast = new >= t
        past = old >= t
        correct = past == truth[0]
        common = correct & correct[:1]
        dry = common & truth[0] & ~truth[1]
        rain = common & truth[0] & truth[1]
        entries = [
            np.broadcast_to(truth[1], forecast.shape),
            forecast,
            forecast & truth[1],
            dry,
            dry & forecast,
            dry & forecast[:1],
            rain,
            rain & forecast,
            rain & forecast[:1],
            past,
            past & forecast,
            ~past & forecast & ~truth[0] & truth[1],
        ]
        rows.append(np.stack([v.sum(1) for v in entries], -1))
    return {"detail": np.stack(rows, 1)}


def run(root: Path, dest: Path, step: int, limit: int, variants: dict) -> None:
    if dest.exists() or not variants:
        raise ValueError("New score table required")
    prior = storm_synthesis.designs()["selected"]
    scores = []
    start = time.monotonic()
    for n, (pair, target) in enumerate(episode_pairs.development(root, limit, step)):
        maps = [forecast(row, prior, variants) for row in pair]
        scores.append(
            {**storm_scores.results(pair, target, *maps), **details(*maps, target)}
        )
        if n == 0 or (n + 1) % 200 == 0:
            LOG.info("%d pairs %.1fs", n + 1, time.monotonic() - start)
    sources = {
        storm_cells.Cells: storm_cells,
        storm_layers.Rain: storm_layers,
        storm_refresh.Margin: storm_refresh,
    }
    modules = {sources[type(rule)] for rule in variants.values()}
    if len(modules) != 1:
        raise ValueError("Use one predictor family")
    module = modules.pop()
    info = {
        "code": sha(Path(__file__)),
        "model": sha(Path(module.__file__)),
        "module": module.__name__,
        "control": sha(Path(storm_synthesis.__file__)),
        "scores": sha(Path(storm_scores.__file__)),
        "forecast": episode_pairs.FORECAST,
        "observed": episode_pairs.OBSERVED,
        "step": step,
        "limit": limit,
        "designs": {k: asdict(v) for k, v in variants.items()},
    }
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            info=json.dumps(info),
            levels=metrics.LEVELS,
            extra=EXTRA,
            columns=metrics.TOTALS,
            methods=(*storm_synthesis.BASE, "selected", *variants),
            **{k: np.stack([s[k] for s in scores]) for k in scores[0]},
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("Saved %d pairs %s %s", len(scores), dest, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--layers", action="store_true")
    group.add_argument("--refresh", action="store_true")
    p.add_argument("--options", nargs="+")
    a = p.parse_args()
    cv2.setNumThreads(1)
    choices = storm_layers.designs() if a.layers else storm_cells.designs()
    if a.refresh:
        choices = storm_refresh.designs()
    if a.options:
        choices = {k: choices[k] for k in a.options}
    run(a.root, a.output, a.step, a.limit, choices)
