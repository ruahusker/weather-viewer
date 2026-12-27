"""Register one comparison and its scoring code before any radar join."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import following_issue as issue
from scripts.fart_moisture import following_report as report
from scripts.fart_moisture import following_verify as verify
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)


def registration(root: Path, option: str) -> dict:
    record = issue.spec(option)
    issue.source(root)
    control = root / "episodes/storm10.npz"
    with np.load(control, allow_pickle=False) as z:
        d = json.loads(str(z["info"]))
        if (
            len(z["leads"]) != 6576
            or np.sum(z["leads"] >= 36) != 4932
            or d["step"] != 1
            or d["limit"]
            or d["designs"][option] != record["method"]
            or d["fit"] != record["transition_fit"]
        ):
            raise ValueError("Missing 2025 comparison or changed choice")
    return {
        **record,
        "choice_source": sha(control),
        "design_code": sha(Path(__file__)),
        "measurement_code": sha(Path(verify.__file__)),
        "report_code": sha(Path(report.__file__)),
        "primary": {
            "threshold_dbz": 20,
            "neighborhood_km": 33,
            "lead_windows": [36, 48, 58],
            "hours_per_window": 3,
            "score": "Fractions skill score from pooled matched neighborhood totals",
            "comparisons": ["candidate minus r27e", "candidate minus previous"],
            "confidence": "Both paired 97.5 percent intervals above zero for superiority on both comparisons",
            "resample": "Complete 7 day blocks from first valid opening hour, sites and methods together",
            "draws": report.DRAWS,
            "seed": 727301,
        },
        "secondary": [
            "Fixed threshold CSI, detection, false alarm ratio and counts, area and edge length",
            "Placement at matched forecast area within a radar footprint",
            "New echoes, false starts and clearing conditional on both maps initially correct",
            "Retained echoes and stale echoes on the same initial hits at 5, 20 and 35 dBZ",
            "Onset and exit CSI and gain over persistence across one and two hours",
            "Contribution of the explicit moisture changes and steering adjustments",
            "3 km occurrence Brier score, reliability, size groups, other leads and thresholds",
        ],
        "interpretation": "An FSS gain alone cannot clear a method for release. Inspect false echoes, clearing, retention, timing, intense returns, operational cost, coverage and actual issued forecasts before any live decision.",
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("option")
    p.add_argument("lock", type=Path)
    args = p.parse_args()
    if (
        args.lock.exists()
        or (args.root / "following/observed").exists()
        or (args.root / "following/issued").exists()
    ):
        raise ValueError("Requires a fresh and unscored decision")
    write(args.lock, registration(args.root, args.option))
    proof = sha(args.lock)
    issue.contract(args.lock, proof)
    LOG.info("Locked %s %s", args.option, proof)
