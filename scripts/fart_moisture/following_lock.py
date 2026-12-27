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
from scripts.fart_moisture import late_decision
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)


def registration(root: Path, option: str) -> dict:
    record = issue.spec(option)
    issue.source(root, option)
    control = root / "episodes/decision-2025.npz"
    summary = root / "episodes/decision-2025-card.json"
    if (
        sha(control)
        != "959891f3fd576b4415b3c6ef666ec672d3e44ba5d5cdcdc14605dc8a6bba076f"
        or sha(summary)
        != "94064ad4dd7b4b710f7ebfe7cfb076b6b564ceef3244fc4b8139a335388a513d"
    ):
        raise ValueError("Unknown development comparison")
    approved = json.loads(summary.read_bytes())
    if (
        approved["verification"] != sha(control)
        or approved["scorecard"] != sha(Path(late_decision.__file__))
        or approved["summary"]["decision"] != "independent check only"
        or approved["summary"]["false_allowance_per_1000"] != 3
    ):
        raise ValueError("Development screen did not pass")
    with np.load(control, allow_pickle=False) as z:
        d = json.loads(str(z["info"]))
        if (
            len(z["lead"]) != 6576
            or np.sum(z["lead"] >= 36) != 4932
            or d["rule"] != record["method"]
            or d["model"] != record["transition_fit"]
            or any(
                sha(Path(__file__).with_name(file)) != digest
                for file, digest in d["code"].items()
            )
        ):
            raise ValueError("Missing 2025 comparison or changed choice")
    return {
        **record,
        "choice_source": sha(control),
        "development_card": sha(summary),
        "limits": {
            "false_per_1000": 3,
            "max_false_alarm_ratio_change": 0,
            "max_stale_change": 0.01,
            "min_retention_change": -0.01,
            "min_33km_fss_gain": 0.01,
            "timing_hours": [1, 2],
            "additional": "Require positive differences in area-matched placement, detection and CSI. Preserve 5 dBZ FSS and all cores at or above 35 dBZ. Earlier group FSS and CSI must not fall.",
        },
        "design_code": sha(Path(__file__)),
        "measurement_code": sha(Path(verify.__file__)),
        "report_code": sha(Path(report.__file__)),
        "primary": {
            "threshold_dbz": 20,
            "neighborhood_km": 33,
            "lead_windows": [36, 48, 58],
            "hours_per_window": 3,
            "score": "Fractions skill score from pooled matched neighborhood totals",
            "comparisons": ["point-narrow minus r27e"],
            "confidence": "Paired 95 percent interval above zero for late 20 dBZ FSS gain, plus the limits above",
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
            "Older experimental calculations are diagnostic references only. No alternate method can qualify.",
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
