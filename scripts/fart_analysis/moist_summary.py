"""Collect only aggregate diagnostics from the completed December 27 offline trials."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from scripts.fart_analysis.calendar import digest
from scripts.fart_analysis.ingredients import read

LOG = logging.getLogger(__name__)
CASES = (
    "plume30",
    "response",
    "paired12",
    "anomaly",
    "limits-atmosphere",
    "limits-water",
    "reserve",
    "power",
    "storm",
)
DELIVERED = ("plume12", "plume6", "deep6")


def aggregate(card: dict) -> dict:
    """Retain intervals for the main score and failure modes."""
    result = {"failed": card["summary"]["failed"]}
    for band in ("earlier", "late"):
        v = card[band]
        t = v["thresholds"]["20"]
        result[band] = {
            "maps": v["frames"],
            "20dBZ": {
                k: t[k]
                for k in (
                    "counts",
                    "fss33",
                    "false_per_1000",
                    "far",
                    "csi",
                    "detection",
                )
            },
            "equal_area20": v["equal_area20"],
            "1h": {k: v["movement20"][k] for k in ("stale", "retained")},
            "2h": {k: v["two_hour20"][k] for k in ("stale", "retained")},
            "35dBZ_cores": v["cores"]["counts"],
            "5dBZ_false_per_1000": v["thresholds"]["5"]["false_per_1000"],
        }
    return result


def results(root: Path) -> dict:
    base = root / "moist"
    hashes = {}

    def load(name: str) -> dict:
        rel = name + ".json"
        path = base / rel
        hashes[rel] = digest(path)
        return read(path)

    runs = {}
    for tag in (*DELIVERED, "winter12", "relief12", "june3"):
        recipe = load(tag + "/recipe")
        summary = load(tag + "/summary")
        if (
            hashes[tag + "/recipe.json"] != summary["recipe"]
            or len(summary["hours"]) != recipe["end"]
        ):
            raise ValueError("Unmatched M1 recipe")
        runs[tag] = {
            "recipe": recipe,
            "seconds_to_each_hour": [r["total_s"] for r in summary["hours"]],
            "max_local_water_residual_mm": max(
                r["water_max_mm"] for r in summary["hours"]
            ),
            "max_transport_cfl": max(r["maxima"]["max_cfl"] for r in summary["hours"]),
            **{k: v for k, v in summary.items() if k not in ("hours", "recipe")},
        }
    cycles = load("cycles")
    for tag in DELIVERED:
        timing = load(tag + "/timing")
        delivery = load("delivery/" + tag + "/receipt")
        response = load("sensitivity/" + tag + "/review")
        if (
            timing["cycles"] != hashes["cycles.json"]
            or timing["source"] != hashes[tag + "/summary.json"]
            or delivery["summary"] != timing["source"]
            or response["issue"] != runs[tag]["recipe"]["issue"]
        ):
            raise ValueError("Mixed timeline or forecast")
        runs[tag].update(
            timing=timing["test"],
            packet_hours=sorted(int(h) for h in delivery["files"]),
            sensitivity=response,
        )
    cases = {}
    for tag in CASES:
        report = load(tag + "/review/report")
        cases[tag] = {
            "forecast": report["forecast"],
            "comparisons": {
                k: aggregate(v["card"]) for k, v in report["results"].items()
            },
        }
    audit = load("storm/review/audit")
    if (
        audit["forecast"] != cases["storm"]["forecast"]
        or audit["report"] != hashes["storm/review/report.json"]
    ):
        raise ValueError("Unmatched forecast recount")
    weights = load("air12/weights")
    return {
        "study": "2025 development, no release. Timing uses a separate five-cycle December 2026 workload sample.",
        "units": "Fractions unless labeled per thousand. Score changes are candidate minus reference. Intervals use paired blocks.",
        "m1": runs,
        "vibe": cycles,
        "echo_trials": cases,
        "recount": audit,
        "weather_correlations": load("paired12/review/variability"),
        "balloons": load("air12/report"),
        "balloon_weight_check": {k: v for k, v in weights.items() if k != "params"},
        "nearby_echo": load("nearby/report"),
        "time_and_location_control": load("context/report"),
        "examples": load("context/examples/report"),
        "sha256": hashes,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    content = (
        json.dumps(results(a.root), sort_keys=True, allow_nan=False, indent=1) + "\n"
    )
    a.dest.write_text(content)
    LOG.info("Summary %s", digest(a.dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
