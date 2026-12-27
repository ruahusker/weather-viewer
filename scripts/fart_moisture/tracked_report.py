"""Describe the short-range national pilot through a specified observation hour.

Overlapping forecasts are many views of the same day's weather. Report
counts, paired outcomes and sensitivity to hour without pretending that
sites, cells or consecutive launches are independent weather events.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import metrics
from scripts.fart_moisture import tracked_actual as check
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)
METHODS = check.trial.METHODS
ZONES = check.short_leads.ZONES
FIELDS = check.trial.FIELDS


def schedule(hour: int) -> list[tuple[str, str, int]]:
    if not 11 <= hour <= 23:
        raise ValueError("Outside reserved measurement hours")
    return [
        (f"20261227{i:02d}", f"20261227{t:02d}", t - i)
        for t in range(11, hour + 1)
        for i in range(max(7, t - 12), min(19, t - 4) + 1)
    ]


def read(path: Path, start: str, end: str, lead: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as rec:
        meta = json.loads(str(rec["meta"]))
        a, b = rec["scores"], rec["motion"]
        if (
            meta["issue"] != start
            or meta["valid"] != end
            or meta["h"] != lead
            or meta["code"] != sha(Path(check.__file__))
            or not np.array_equal(rec["columns"], check.STEPS)
            or not np.array_equal(rec["levels"], check.LEVELS)
            or not np.array_equal(rec["zones"], ZONES)
            or not np.array_equal(rec["methods"], METHODS)
            or a.shape
            != (len(FIELDS), len(METHODS), len(metrics.LEVELS), len(metrics.TOTALS))
            or b.shape != (len(FIELDS), len(check.LEVELS), len(ZONES), len(check.STEPS))
            or not np.isfinite(a).all()
            or np.any(a < 0)
            or np.any(b < 0)
            or not np.isfinite(b).all()
            or np.any(a[:, 0, :, 0:2] != a[:, -1, :, 0:2])
            or np.any(a[:, 0, 2:, :8] != a[:, -1, 2:, :8])
            or np.any(b[:, 2, :, 4::2] != b[:, 2, :, 5::2])
        ):
            raise ValueError("Inconsistent trial record")
        return a, b


def rounded(x: float) -> float | None:
    return round(float(x), 7) if np.isfinite(x) else None


def movement(row: np.ndarray) -> dict:
    out = {}
    for j, k in enumerate(("lost", "stale", "start", "false")):
        n = int(row[j])
        a, b = map(int, row[4 + 2 * j : 6 + 2 * j])
        if min(a, b, n) < 0 or max(a, b) > n:
            raise ValueError("Invalid motion counts")
        out[k] = [n, a, b, rounded(a / n) if n else None, rounded(b / n) if n else None]
    out["on"] = [int(i) for i in row[-2:]]
    return out


def measure(totals: np.ndarray, steps: np.ndarray) -> dict:
    fields = {}
    for j, channel in enumerate(FIELDS):
        stat = metrics.scores(totals[j])
        levels = {}
        for q, t in enumerate(metrics.LEVELS):
            item = {
                "maps": {
                    method: [rounded(x) for x in stat[i, q, :7]]
                    for i, method in enumerate(METHODS)
                },
                "common_cells": int(totals[j, 0, q, 0]),
                "observed": int(totals[j, 0, q, 1]),
                "forecasts_and_hits": [
                    [int(v) for v in totals[j, i, q, 2:4]] for i in (0, -1)
                ],
            }
            if t in check.LEVELS:
                item["transition"] = {
                    key: movement(steps[j, q, i]) for i, key in enumerate(ZONES)
                }
            levels[str(int(t))] = item
        fields[channel] = levels
    return fields


def report(root: Path, hour: int) -> dict:
    plan = schedule(hour)
    bundle = []
    files = {}
    for start, end, h in plan:
        path = root / "tracked-observed" / start / (end + ".npz")
        bundle.append(read(path, start, end, h))
        files[start + "-" + end] = sha(path)
    a, b = (np.stack(col) for col in zip(*bundle, strict=True))
    lead = np.asarray([h for _, _, h in plan])
    valid = np.asarray([int(t[-2:]) for _, t, _ in plan])

    def pool(mask: np.ndarray) -> dict:
        if not mask.any():
            return {}
        return {
            "pairs": int(mask.sum()),
            "valid_times": len(np.unique(valid[mask])),
            **measure(a[mask].sum(0), b[mask].sum(0)),
        }

    return {
        "date": "2026-12-27",
        "through": hour,
        "actual_issues": len({p[0] for p in plan}),
        "hours": len(np.unique(valid)),
        "decision": check.trial.PIN,
        "code": sha(Path(__file__)),
        "warning": "One day with overlapping forecasts. Do not interpret as independent cases.",
        "score_names": metrics.SCORES[:7],
        "transition_names": [
            "eligible",
            "public",
            "private",
            "public_rate",
            "private_rate",
        ],
        "reference_and_candidate": [METHODS[0], METHODS[-1]],
        "files": files,
        "comparison": pool(lead <= 9),
        "later": pool(lead > 9),
        "leads": {str(h): pool(lead == h) for h in range(4, int(lead.max()) + 1)},
        "valid": {str(t): pool(valid == t) for t in range(11, hour + 1)},
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("hour", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    scores = report(args.root, args.hour)
    write(args.output, scores)
    LOG.info("National matched comparisons through %d %s", args.hour, sha(args.output))
