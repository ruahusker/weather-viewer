"""Compare separate initiation and survival rules on previously opened dates."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_lifetime import (
    inventory,
    lifecycle,
    pilot,
    predict,
    render,
    review,
    scoring,
)
from scripts.fart_moisture import episode_pairs, sequence_run
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def controls() -> dict[str, lifecycle.Rule]:
    """Isolate timing effects on opened data. These cannot be issued."""
    chosen = lifecycle.options()["cell"]
    return {
        "no_growth": replace(chosen, new=0),
        "no_survival": replace(chosen, keep=0),
        "neither": replace(chosen, new=0, keep=0),
    }


def pairs(
    root: Path,
    folder: Path,
    model: lifecycle.Learner,
    rules: dict,
    meta: dict,
    limit: int,
) -> None:
    t = time.monotonic()
    results = []
    for i, (rows, y) in enumerate(episode_pairs.development(root / "episodes", limit)):
        base = np.stack([x["reference"][0] for x in rows])
        states = [model.patch(row) for row in rows]
        last = rows[-1]
        item = pilot.evaluate(base, states, y, int(last["lead"]), rules)
        results.append(
            dict(item, lead=last["lead"], valid=last["valid"], site=last["name"])
        )
        if (i + 1) % 500 == 0:
            LOG.info("%d pairs in %.1fs", i + 1, time.monotonic() - t)
    if limit:
        return
    arrays = scoring.pack(results)
    if len(results) != 6576 or any(
        (arrays["lead"] == j).sum() != 1644 for j in (24, 36, 48, 60)
    ):
        raise ValueError("Incomplete paired evaluation")
    out = folder / "pairs.npz"
    with out.open("xb") as file:
        np.savez_compressed(file, meta=json.dumps(meta, sort_keys=True), **arrays)
    reports = pilot.summary(arrays, list(rules))
    sequence_run.write(
        folder / "pairs.json", {"meta": meta, "scores": sha(out), "results": reports}
    )


def triples(
    root: Path,
    folder: Path,
    model: lifecycle.Learner,
    rules: dict,
    meta: dict,
    limit: int,
) -> None:
    store, lookup, controls = review.source(root)
    t = time.monotonic()
    results = {k: ([], []) for k in rules}
    for i in range(0, limit or review.archive.SIZE, review.archive.BATCH):
        for rows in store.batch(i):
            states = [model.patch(row) for row in rows]
            for key, rule in rules.items():
                images = [
                    review.frame(row, state, rule)
                    for row, state in zip(rows, states, strict=True)
                ]
                review.compare(
                    images, root / "following", lookup, *results[key], controls
                )
        if i % 400 == 0:
            LOG.info(
                "%d paths in %.1fs", i + review.archive.BATCH, time.monotonic() - t
            )
    if limit:
        return
    for key in rules:
        card = review.finish(folder / key, *results[key], meta | {"rule": key})
        LOG.info(
            "%s FSS %.5f checks %s",
            key,
            card["late"]["thresholds"]["20"]["fss33"]["change"],
            card["summary"]["failed"],
        )


def run(
    root: Path,
    folder: Path,
    split: str,
    history: str,
    seal: str,
    names: list[str],
    limit: int,
) -> None:
    dev = split == "pairs"
    catalog = lifecycle.options()
    if history == "hybrid":
        catalog.update(controls())
    rules = {k: catalog[k] for k in names}
    if (
        folder.exists()
        or len(rules) != len(names)
        or not rules
        or history == "none"
        and any(rule.keep for rule in rules.values())
        or not 0 <= limit <= 6000
        or limit % 4
    ):
        raise ValueError("Invalid development comparison")
    model = lifecycle.Learner.open(root / "lifetime", history, dev, seal)
    meta = {
        "development": split,
        "history": history,
        "long": seal,
        "area": inventory.FIELD,
        "supply": inventory.SUPPLY if history == "supply" else "",
        "source": episode_pairs.RECEIPT if dev else review.STUDY,
        "methods": names,
        "rules": {k: asdict(v) for k, v in rules.items()},
        "limit": limit,
        "code": {
            p.name: sha(p)
            for p in (
                Path(__file__),
                *[
                    Path(m.__file__)
                    for m in (lifecycle, render, review, scoring, pilot, predict)
                ],
            )
        },
    }
    folder.mkdir()
    (pairs if dev else triples)(root, folder, model, rules, meta, limit)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("split", choices=("pairs", "triples"))
    cli.add_argument("--options", nargs="+", default=list(lifecycle.options()))
    cli.add_argument(
        "--history", choices=("none", "supply", *lifecycle.PHYSICAL), default="supply"
    )
    cli.add_argument("--seal", default="")
    cli.add_argument("--limit", type=int, default=0)
    a = cli.parse_args()
    run(a.root, a.out, a.split, a.history, a.seal, a.options, a.limit)
