"""Verify joint radar transition rules on the paired 2025 development windows."""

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
    cell_trial,
    echo_evolution,
    echo_tables,
    episode_pairs,
    metrics,
    storm_axis,
    storm_bands,
    storm_scores,
    storm_synthesis,
)
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def forecast(
    row: dict,
    prior: storm_synthesis.Response,
    variants: dict,
    model: echo_tables.Tables,
) -> np.ndarray:
    state = storm_synthesis.State.from_patch(row)
    previous = prior.predict(state)
    reference = row["reference"]
    ribbon = storm_bands.Band.patch(row, state)
    context = echo_evolution.Context.build(ribbon, model.patch(row))
    samples = [*reference, previous]
    for option in variants.values():
        dbz = option.apply(context, int(row["lead"]))
        control = reference[0]
        threshold = 35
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


def run(
    root: Path, dest: Path, step: int, limit: int, variants: dict, fit: str
) -> None:
    if dest.exists() or not variants:
        raise ValueError("New score table required")
    prior = storm_synthesis.designs()["selected"]
    model = echo_tables.Tables.load(root / "thermal" / f"{fit}-0-1.npz")
    if model.tag != echo_evolution.FITS[fit]:
        raise ValueError("Unexpected training weights")
    scores = []
    start = time.monotonic()
    for n, (pair, target) in enumerate(episode_pairs.development(root, limit, step)):
        maps = [forecast(row, prior, variants, model) for row in pair]
        scores.append(
            {
                **storm_scores.results(pair, target, *maps),
                **cell_trial.details(*maps, target),
            }
        )
        if n == 0 or (n + 1) % 200 == 0:
            LOG.info("%d pairs %.1fs", n + 1, time.monotonic() - start)
    module = echo_evolution
    info = {
        "code": sha(Path(__file__)),
        "table": sha(Path(echo_tables.__file__)),
        "fit": model.tag,
        "domain": sha(Path(storm_bands.__file__)),
        "axis": sha(Path(storm_axis.__file__)),
        "detail": sha(Path(cell_trial.__file__)),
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
            extra=cell_trial.EXTRA,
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
    p.add_argument("--fit", choices=tuple(echo_evolution.FITS), default="point")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--options", nargs="+")
    a = p.parse_args()
    cv2.setNumThreads(1)
    echo_tables.torch.set_num_threads(1)
    choices = echo_evolution.designs()
    if a.options:
        choices = {k: choices[k] for k in a.options}
    run(a.root, a.output, a.step, a.limit, choices, a.fit)
