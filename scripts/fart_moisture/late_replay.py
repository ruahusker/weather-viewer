"""One paired comparison on previously opened 2025 development observations.

Only score the existing narrow rule and the current FART control. Reuse
out-of-fold probabilities, already issued weather and fixed texture.
Do not consult the separate 2026 targets here.
"""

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
    echo_evolution,
    echo_extent,
    echo_tables,
    episode_pairs,
    metrics,
    placement,
    sequence_common,
    storm_bands,
    storm_synthesis,
)
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
METHODS = ("r27e", "narrow")
TRAINED = "point"
PILOT = "b80eb1e62def1eb16b233965229fa6148aea6dfc331b0be72c768d7604f9e610"


def forecast(
    row: dict, model: echo_tables.Tables, rule: echo_extent.Extent
) -> np.ndarray:
    state = storm_synthesis.State.from_patch(row)
    ribbon = storm_bands.Band.patch(row, state)
    context = echo_evolution.Context.build(ribbon, model.patch(row))
    reference = row["reference"][0]
    result = rule.apply(context, int(row["lead"]))
    core = reference >= 35
    if (
        not np.isfinite(result).all()
        or np.any((result >= 5) & ~state.support)
        or np.any((result >= 35) != core)
        or np.any(result[core] != reference[core])
    ):
        raise ValueError("Support or strong core changed")
    return np.stack([reference, result])


def compare(first: np.ndarray, last: np.ndarray, target: np.ndarray) -> dict:
    """Both methods must have identical observation support and scan times."""
    if (
        first.shape != last.shape
        or last.shape != target.shape
        or first.ndim != 3
        or len(first) != 2
    ):
        raise ValueError("Expected a pair of forecasts and two scans")
    valid = np.isfinite(target).all(axis=0)
    if not valid.any() or not np.isfinite(first[:, valid]).all():
        raise ValueError("No common measurement or forecast")
    match = metrics.Match(np.where(valid, target[1], np.nan), last[0])
    scores = np.stack([match.score(m) for m in last])
    agree = sequence_common.compare(first, last, *target, 20.0)[0]
    # placement.matched reports the first argument first. Preserve the
    # control then challenger order used throughout this table.
    same = placement.matched(match, last)[0, 0]

    def totals(y: np.ndarray) -> np.ndarray:
        return np.count_nonzero(y, axis=(-2, -1))

    transitions = []
    for active, transition in (
        ((first < 20) & (last >= 20), (target[0] < 20) & (target[1] >= 20)),
        ((first >= 20) & (last < 20), (target[0] >= 20) & (target[1] < 20)),
    ):
        observed = valid & transition
        issued = valid & active
        transitions.append(
            np.stack(
                [np.full(2, observed.sum()), totals(issued), totals(issued & observed)],
                -1,
            )
        )
    return {
        "scores": scores,
        "common": agree,
        "matched": same,
        "transition": np.stack(transitions, 1),
    }


def run(directory: Path, output: Path) -> None:
    pilot = directory / "storm31.npz"
    if output.exists() or sha(pilot) != PILOT:
        raise ValueError("A new output and original development pilot are required")
    rule = echo_extent.designs()[METHODS[1]]
    model = echo_tables.Tables.load(directory / "thermal" / f"{TRAINED}-0-1.npz")
    with np.load(pilot, allow_pickle=False) as saved:
        record = json.loads(str(saved["info"]))
        if record["fit"] != model.tag or record["designs"][METHODS[1]] != asdict(rule):
            raise ValueError("Different 2025 candidate")
        indexes = [saved["methods"].tolist().index(k) for k in METHODS]
        keys = zip(saved["site"], saved["valid"], saved["leads"], strict=True)
        earlier = dict(zip(keys, saved["scores"][:, indexes], strict=True))
    info = {
        "source": "development",
        "year": 2025,
        "methods": METHODS,
        "model": model.tag,
        "pilot": PILOT,
        "rule": asdict(rule),
        "archive": episode_pairs.RECEIPT,
        "targets": episode_pairs.OBSERVED,
        "levels": metrics.LEVELS.tolist(),
        "code": {
            p.name: sha(p)
            for p in [
                Path(__file__),
                *(
                    Path(v.__file__)
                    for v in (
                        echo_evolution,
                        echo_extent,
                        echo_tables,
                        episode_pairs,
                        metrics,
                        placement,
                        sequence_common,
                        storm_bands,
                        storm_synthesis,
                    )
                ),
            ]
        },
    }
    entries = []
    start = time.monotonic()
    for rows, y in episode_pairs.development(directory):
        first, last = (forecast(row, model, rule) for row in rows)
        result = compare(first, last, y)
        site, valid, lead = (rows[1][k] for k in ("name", "valid", "lead"))
        expected = earlier.pop((site, valid, lead), None)
        if expected is not None and not np.allclose(
            expected, result["scores"], rtol=0, atol=1e-6
        ):
            raise ValueError("Does not reproduce the pilot")
        entries.append(dict(site=site, valid=valid, lead=lead, **result))
        if len(entries) % 500 == 0:
            LOG.info(
                "Compared %d pairs in %.1fs", len(entries), time.monotonic() - start
            )
    if earlier or len(entries) != 6576:
        raise ValueError("Incomplete evaluation")
    with output.with_suffix(".part").open("wb") as w:
        np.savez_compressed(
            w,
            info=json.dumps(info, allow_nan=False),
            **{k: np.stack([r[k] for r in entries]) for k in entries[0]},
        )
    output.with_suffix(".part").replace(output)
    LOG.info("Validated 6576 pairs including all pilot cases. SHA256 %s", sha(output))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    echo_tables.torch.set_num_threads(1)
    run(args.directory, args.output)
