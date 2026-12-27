"""Compare conservative lifetime rules on the already-open 2025 pairs."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_lifetime import inventory, predict, render
from scripts.fart_moisture import (
    episode_pairs,
    late_decision,
    late_replay,
    sequence_run,
)
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def evaluate(
    controls: np.ndarray, frames: list[render.Frame], y: np.ndarray, h: int, rules: dict
) -> dict:
    if len(frames) != 2 or controls.shape != y.shape or h not in (24, 36, 48, 60):
        raise ValueError("Expected development pair")
    rows = []
    for rule in rules.values():
        pairs = [
            np.stack((m, rule.apply(f, h + i - 1)))
            for i, (m, f) in enumerate(zip(controls, frames, strict=True))
        ]
        scores = late_replay.compare(*pairs, y)
        active = pairs[1] >= 20
        valid = np.isfinite(y).all(axis=0)
        measured = y[1] >= 20
        changes = []
        for new in (True, False):
            region = valid & (active[1] == new) & (active[0] != new)
            changes.append([int(region.sum()), int((region & measured).sum())])
        rows.append({**scores, "edits": np.array(changes)})
    return {k: np.stack([item[k] for item in rows]) for k in rows[0]}


def summary(values: dict, methods: list, draws: int = 8000) -> dict:
    report = {}
    for i, name in enumerate(methods):
        one = {
            k: (v if k in ("valid", "lead", "site") else v[:, i])
            for k, v in values.items()
        }
        late = one["lead"] >= 36
        early = late_decision.summarize(one, ~late, draws)
        later = late_decision.summarize(one, late, draws)
        decision = late_decision.screen(later, early, 3.0)
        flow = later["movement20"]
        delta = flow["retained"]["change"] - flow["stale"]["change"]
        edits = one["edits"][late].sum(0)
        report[name] = {
            "late": later,
            "earlier": early,
            "screen": decision,
            "continuation_separation": delta,
            "added_removed": edits.tolist(),
        }
        LOG.info(
            "%s FSS %+.5f FAR %+.4f false/1k %+.3f exit %+.5f onset %+.5f separation %+.4f issues %s",
            name,
            later["thresholds"]["20"]["fss33"]["change"],
            later["thresholds"]["20"]["far"]["change"],
            later["thresholds"]["20"]["false_per_1000"]["change"],
            flow["exit_csi"]["change"],
            flow["onset_csi"]["change"],
            delta,
            decision["failed"],
        )
    return report


def run(root: Path, out: Path, options: list[str], limit: int) -> None:
    if (
        out.exists()
        or out.with_suffix(".json").exists()
        or len(set(options)) != len(options)
    ):
        raise ValueError("Unique options and new destination required")
    models = render.options()
    rules = {k: models[k] for k in options}
    net = predict.Model.open(root / "lifetime/fit/field.npz", inventory.FIELD, True)
    meta = {
        "stage": "paired development",
        "input": episode_pairs.RECEIPT,
        "observed": episode_pairs.OBSERVED,
        "fit": net.tag,
        "limit": limit,
        "options": options,
        "rules": {k: asdict(v) for k, v in rules.items()},
        "code": {
            p.name: sha(p)
            for p in (
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (
                        render,
                        inventory,
                        predict,
                        late_decision,
                        late_replay,
                        episode_pairs,
                    )
                ),
            )
        },
    }
    start = time.monotonic()
    results = []
    for i, (rows, y) in enumerate(episode_pairs.development(root / "episodes", limit)):
        controls = np.stack([r["reference"][0] for r in rows])
        frames = [render.Frame.patch(r, net, True) for r in rows]
        end = rows[-1]
        outrow = evaluate(controls, frames, y, int(end["lead"]), rules)
        results.append(
            {"lead": end["lead"], "valid": end["valid"], "site": end["name"], **outrow}
        )
        if i % 500 == 0:
            LOG.info("%d in %.1fs", i + 1, time.monotonic() - start)
    values = {k: np.stack([v[k] for v in results]) for k in results[0]}
    with out.open("xb") as f:
        np.savez_compressed(f, meta=json.dumps(meta, sort_keys=True), **values)
    if not limit:
        report = summary(values, options)
        sequence_run.write(
            out.with_suffix(".json"),
            {"meta": meta, "scores": sha(out), "results": report},
        )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--options", nargs="+", default=list(render.options()))
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    run(args.root, args.out, args.options, args.limit)
