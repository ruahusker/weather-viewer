"""Post-decision sensitivity to clusters of coastal storms.

This reads completed count arrays only. No echo fields, predictor paths,
tuning, reclassification or change to the recorded pass/fail decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import date, datetime
from pathlib import Path

import numpy as np

from scripts.r38_verify import EVENTS, FIELDS, INDEX, compute, numbers, pick

LOG = logging.getLogger(__name__)


def blocked_days(stamps: list[str]) -> np.ndarray:
    """Keep starts in the same seven-day calendar block together."""
    dates = [datetime.strptime(s, "%Y%m%d%H").date() for s in stamps]
    if (
        not dates
        or len(stamps) != len(set(stamps))
        or len({d.year for d in dates}) != 1
    ):
        raise ValueError("Expect unique launches from a single verification year")
    first = date(dates[0].year, 1, 1)
    return np.array([(d - first).days // 7 for d in dates])


def differences(values: np.ndarray) -> dict:
    deltas = values[:, 2, None] - values[:, :2]
    return {
        "range95": [numbers(np.nanquantile(v, [0.025, 0.975])) for v in deltas.T],
        "valid": [int(n) for n in np.isfinite(deltas).sum(0)],
    }


def diagnose(folder: Path, repeats: int = 5000) -> dict:
    raw = (folder / "report.json").read_bytes()
    r = json.loads(raw)
    with np.load(folder / "scores.npz", allow_pickle=False) as a:
        if (
            list(a["stamps"]) != r["origins"]
            or tuple(a["fields"]) != tuple(FIELDS)
            or tuple(a["events"]) != tuple(EVENTS)
            or r["arms"][:2] != ["r36c", "r37"]
        ):
            raise ValueError("Wrong experiment statistics")
        pairs = a["scores"].astype(np.float64)
    groups = blocked_days(r["origins"])
    ids = np.unique(groups)
    if len(ids) < 4 or repeats < 100:
        raise ValueError("Not enough complete blocks or replicates")
    rng = np.random.default_rng(20270102)
    weights = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=repeats)
    output = {
        "report": hashlib.sha256(raw).hexdigest(),
        "n": len(groups),
        "blocks": len(ids),
        "replicates": repeats,
    }
    for name, hours, k in (
        ("middle", (4, 12), 20),
        ("total", (1, 18), 20),
        ("total", (1, 18), 45),
    ):
        z = pick(pairs, *hours)[:, EVENTS.index(k)]
        blocks = np.stack([z[groups == i].sum(0) for i in ids])
        ordinary = compute(z.sum(0))
        bootstrap = compute(np.tensordot(weights, blocks, axes=1))
        omitted = compute(z.sum(0) - blocks)
        key = name + str(k)
        output[key] = data = {}
        for metric in (
            "fss33",
            "detection",
            "false_per_1000",
            "far",
            "gap_filled",
            "trail",
            "equal_fss33",
            "centered_fss33",
        ):
            if k >= 35 and metric != "fss33":
                continue
            if numbers(ordinary[metric]) != r["all"][name][str(k)][metric]:
                raise ValueError(f"Inconsistent source report for {key}, {metric}")
            diff = omitted[metric][:, 2, None] - omitted[metric][:, :2]
            data[metric] = {
                "paired": numbers(ordinary[metric]),
                **differences(bootstrap[metric]),
                "leave_week_out": [
                    numbers([np.nanmin(v), np.nanmax(v)]) for v in diff.T
                ],
            }
        events = z[:, 0, INDEX["wet"]]
        data["wet_starts"] = int(np.sum(events > 0))
        data["wet_cell_hours"] = int(events.sum())
        data["top_three_fraction"] = (
            round(float(np.sort(events)[-3:].sum() / events.sum()), 6)
            if events.sum()
            else None
        )
        if k == 20:
            delta = z[:, 2, INDEX["false_clear"]] - z[:, 1, INDEX["false_clear"]]
            clear = z[:, 1, INDEX["clear"]]
            data["false_change_vs_r37"] = {
                "increase": int((delta > 0).sum()),
                "equal": int((delta == 0).sum()),
                "decrease": int((delta < 0).sum()),
                "net": int(delta.sum()),
                "clear": int(clear.sum()),
                "maximum_extra": int(np.floor(0.003 * clear.sum())),
            }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = diagnose(args.folder)
    (args.folder / "stability.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    LOG.info(
        "Checked %s original launches in %s calendar blocks",
        result["n"],
        result["blocks"],
    )
