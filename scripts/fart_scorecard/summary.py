"""Aggregate paired HRRR and frozen r29 scores. Only radar is the target."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis import cell_metrics as cells
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision as stats
from scripts.fart_moisture import metrics, surface_scores
from scripts.fart_scorecard import offline

LOG = logging.getLogger(__name__)
RECEIPT = "790a7a150b6168fcdbd26b061f2d2b500c18992cf3ef78cc1bd4c96fdc3ad46c"
GROUPS = ((4, 9), (6, 6), (10, 12), (13, 18), (19, 35), (36, 48), (13, 48))


def read(p: Path) -> dict:
    return json.loads(p.read_bytes())


def aggregate(path: Path) -> tuple:
    if (
        digest(path / "receipt.json") != RECEIPT
        or digest(path / "manifest.json") != offline.CASES
    ):
        raise ValueError("Unregistered sample")
    receipts = read(path / "receipt.json")
    method = read(path / "score-method.json")
    inputs = read(path / "manifest.json")
    if (
        digest(path / "score-method.json") != receipts["method"]
        or method["sample"] != offline.CASES
        or set(receipts["files"]) != set(inputs["files"])
        or method["code"] != digest(Path(offline.__file__))
        or method["objects"] != digest(Path(cells.__file__))
        or method["metrics"] != digest(Path(metrics.__file__))
    ):
        raise ValueError("Algorithm mismatch")
    data = []
    ids = set()
    grids = set()
    for k, s in receipts["files"].items():
        p = path / "results" / k
        if s == "absent":
            continue
        if digest(p) != s:
            raise ValueError("Mismatched comparison")
        with np.load(p, allow_pickle=False) as f:
            n = len(f["site"])
            lead = int(f["lead"])
            t = int(f["time"])
            meta = json.loads(str(f["info"]))
            grids.add(meta["grid"])
            if (
                k != f"{t}-{lead:02d}.npz"
                or str(f["source"]) != inputs["files"][k]
                or str(f["identity"]) != receipts["method"]
                or len(meta["field"]) != 64
                or not 4 <= lead <= 48
            ):
                raise ValueError("Invalid issue")
            a = {key: f[key] for key in ("site", "scores", "objects", "support")}
            for site in a["site"]:
                if (t, lead, site) in ids:
                    raise ValueError("Duplicated case")
                ids.add((t, lead, site))
            if not np.array_equal(
                a["scores"][:, :, :, 0],
                np.broadcast_to(a["support"][:, 1, None, None], (n, 2, 4)),
            ):
                raise ValueError("Different denominators")
            data.append({**a, "valid": np.full(n, t + lead), "lead": np.full(n, lead)})
    if len(grids) != 1 or len(ids) != 6451 or len(data) != 1090:
        raise ValueError("Incomplete paired archive")
    return {k: np.concatenate([q[k] for q in data]) for k in data[0]}, sorted(grids)


def group(data: dict, start: int, end: int, *, by_issue: bool = False) -> dict:
    keep = (data["lead"] >= start) & (data["lead"] <= end) & (data["support"][:, 1] > 0)
    a = {k: v[keep] for k, v in data.items()}
    valid = a["valid"]
    if by_issue:
        # One paired draw per distinct initialization. All its scans stay together.
        blocks, draws = surface_scores.records(valid - a["lead"], span=1, draws=8000)
    else:
        blocks, draws = surface_scores.records(valid, draws=8000)
    totals = stats.combine(a["scores"], blocks, draws)
    sums = a["support"].sum(0)
    result = {
        "cases": len(valid),
        "scheduled": int(
            np.count_nonzero((data["lead"] >= start) & (data["lead"] <= end))
        ),
        "scans": len(set(zip(a["site"], valid, strict=True))),
        "sites": len(set(a["site"])),
        ("launches" if by_issue else "weeks"): draws.shape[1],
        "matched": int(sums[1]),
        "original": int(sums[0]),
        "mean_separation_m": float(sums[2] / sums[1]),
        "thresholds": {
            str(int(v)): stats.measures(totals[:, :, i])
            for i, v in enumerate(metrics.LEVELS)
        },
    }
    core = {}
    for km in (12, 24, 48):
        x = a["objects"][:, :, cells.LEVELS.index(35), cells.RADII.index(km)]
        counts = stats.combine(x, blocks, draws)
        if (counts[:, 0, 1] != counts[:, 1, 1]).any():
            raise ValueError("Different observed storms")
        core[str(km)] = {
            "forecast": counts[0, :, 0].astype(int).tolist(),
            "observed": int(counts[0, 0, 1]),
            "hits": counts[0, :, 2].astype(int).tolist(),
            **{k: stats.paired(v) for k, v in cells.scores(counts).items()},
        }
    result["cells35"] = core
    return result


def run(path: Path) -> None:
    a, grids = aggregate(path)
    out = {
        "forecast": ["FART r29 replay", "HRRR"],
        "change": "HRRR minus FART",
        "truth": "NEXRAD Level II",
        "pairs": RECEIPT,
        "grid": grids,
        "method": digest(Path(__file__)),
        "archive": offline.CASES,
        "interval": "8000 resamples of paired seven-day blocks of valid times",
        "groups": {f"F{i:02d}-{j:02d}": group(a, i, j) for i, j in GROUPS},
    }
    LOG.info("Scorecard %s", freeze(path / "scorecard.json", out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    run(a.folder)
