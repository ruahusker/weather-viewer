"""Join blind cloud and radar tests and check the exact artifact before publication."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from . import echo_background as model
from .echo_blend import ANCHOR, CORE_WEIGHT, DECAY, RADAR_POWER
from .echo_examples import COAST, EAST
from .echo_scores import (
    DETAIL,
    FILES,
    PARENT,
    combined_signature,
    receipt,
    save,
    source_files,
)
from .storm_cases import sha
from .storm_features import ECHO_KEYS, STORM_LEADS

LOG = logging.getLogger(__name__)
# These locations and times were set before downloading the verifying scans.
ROSTER = "206359e93ce62d367847baa8c5155d625f83f2b4e51c31e1ffbfed8e6a26eb76"
POOLED_ROSTERS = {
    "v2a": "e8bdae43fd8dfab110e9cebf66ab7923c7a722c6fae62cc4e9564e1c2c3037d3",
    "v2b": "c4bd75ee9fb84460e20de3979589847b3663df2ffb298f37fecbc027c0df8258",
}


def verify_replay(report: dict, parent: str) -> None:
    """Tie the new dates to the original observation-only rolling replay."""
    records = report["cohorts"]
    if (
        [r["sample"] for r in records] != list(POOLED_ROSTERS)
        or len(report["receipt"]) != 64
        or report["context"] != combined_signature(records, "context")
        or report["hash"] != combined_signature(records, "hash")
        or len({r["context"] for r in records}) != 2
        or report["first_issue"] != min(r["first_issue"] for r in records)
        or report["last_valid"] != max(r["last_valid"] for r in records)
        or report["days"] != sum(r["days"] for r in records)
        or report["rows"] != sum(r["rows"] for r in records)
        or not max(r["days"] for r in records) <= report["calendar_days"] <= 347
        or report["dates_by_lead"] != np.sum([r["dates_by_lead"] for r in records], axis=0).tolist()
    ):
        raise ValueError("Incomplete paired evaluation")
    for record in records:
        proof = record["replay"]
        if (
            proof["base"] != parent
            or proof["calendar"] != POOLED_ROSTERS[record["sample"]]
            or proof["parent_context"] != report["selection"]["dev"]["context"]
            or proof["parent_context"] == record["context"]
            or proof["selection"] is not False
            or proof["trained_until"] > proof["start"]
            or not proof["start"] <= record["first_issue"] < record["last_valid"] < proof["end"]
            or len(record["context"]) != 64
            or len(record["dates_by_lead"]) != 12
            or min(record["dates_by_lead"]) < 18
            or record["days"] != sum(record["dates_by_lead"])
            or not 250 <= record["days"] <= 347
        ):
            raise ValueError("Unverified alternate replay")


def validate(report: dict, parent: str, files: dict) -> None:
    """Check the chronology, independent skill and safety of the matched input recipe."""
    selection = report["selection"]
    verify_replay(report, parent)
    if (
        report["parent"] != parent
        or selection["parent"] != parent
        or report["files"] != files
        or selection["files"] != files
        or selection["version"] != model.VERSION
        or selection["pilot"]
        or selection["dependencies"] != source_files()
        or selection["detail"] != list(DETAIL)
        or selection["reserved"] != list(COAST)
        or selection["train"]["rows"] < 10_000_000
        or selection["reliability"]["weeks"] < 40
        or report["decay"] != DECAY
        or report["core_weight"] != CORE_WEIGHT
        or report["radar_power"] != RADAR_POWER
        or report["anchor"] != ANCHOR
        or report["leads"] != list(STORM_LEADS)
        or report["first_issue"] <= selection["dev"]["last_valid"]
        or selection["dev"]["context"] != selection["train"]["context"]
        or len(report["dates_by_lead"]) != 12
        or min(report["dates_by_lead"]) < 18
        or report["days"] != sum(report["dates_by_lead"])
        or report["days"] < 250
        or report["site_dates"] < 1000
        or len(report["atlantic"]["sites"]) < 5
        or not set(report["atlantic"]["sites"]).issubset(EAST)
        or not set(report["coastal"]["sites"]).issubset(COAST)
        or not all(member["device"] == "mps" for member in report["members"])
        or len(report["members"]) != 2
    ):
        raise ValueError("Unmatched radar-independent echo experiment")
    reference = report["existing"]["reference"]
    mix = report["existing"][f"mixed-{DECAY:.2f}"]
    for key in ECHO_KEYS:
        whole = report["summary"]["both"]["1-12"][key]["20"]
        air = report["summary"]["air"]["1-12"][key]["20"]
        cloud = report["summary"]["cloud"]["1-12"][key]["20"]
        if not (
            whole["pairs"] == air["pairs"] == cloud["pairs"] > 1_000_000
            and whole["observed"] == air["observed"] == cloud["observed"] > 1000
            and 0.4 < whole["bias"] < 1.8
            and whole["brier"] < air["brier"]
            and whole["fss_33km"] > air["fss_33km"] - 0.025
            and cloud["csi"] > 0
            and whole["forecast_edges"] > 0.1
        ):
            raise ValueError(f"Insufficient independent {key} verification")
        for group in ("1-3", "1-12"):
            a, b = reference[group][key]["20"], mix[group][key]["20"]
            if not (
                a["pairs"] == b["pairs"] > 100000
                and b["csi"] >= a["csi"] - 0.020
                and b["fss_33km"] >= a["fss_33km"] - 0.025
            ):
                raise ValueError(f"Regression on covered radar cells {key} {group}")


def assemble(folder: Path) -> None:
    """Do not use any 2026 data to select a checkpoint or a decision threshold."""
    report = json.loads((folder / "challenge.json").read_bytes())
    pair = json.loads((folder / "compare-challenge.json").read_bytes())
    selected = json.loads((folder / "selection.json").read_bytes())
    hashes = {name: sha(folder / name) for name in FILES}
    if (
        selected != report["selection"]
        or receipt(folder) != report["receipt"]
        or report["receipt"] != pair["info"]["receipt"]
        or hashes != pair["files"]
        or report["site_dates"] != pair["site_dates"]
        or any(report[k] != v for k, v in pair["info"].items())
    ):
        raise ValueError("Radar and cloud evaluations cover different inputs")
    model.read_models(folder)
    model.read_cuts(folder)
    if model.read_response(folder).tolist() != selected["reliability"]["response"]:
        raise ValueError("Wrong response calibration")
    members = []
    for file in FILES[:2]:
        network = torch.load(folder / file, weights_only=True, map_location="cpu")
        if (
            network["train"] != selected["train"]
            or network["dev"]["hash"] != selected["dev"]["hash"]
            or not np.isfinite(network["score"])
        ):
            raise ValueError("Network training receipts changed")
        members.append(
            {key: network[key] for key in ("member", "step", "steps", "device", "score")}
        )
    report.update(
        leads=list(STORM_LEADS),
        parent=sha(PARENT / "manifest.json"),
        files=hashes,
        existing=pair["results"],
        reference=pair["reference"],
        decay=pair["decay"],
        core_weight=pair["core_weight"],
        radar_power=pair["radar_power"],
        anchor=pair["anchor"],
        members=members,
    )
    LOG.info("Cloud evaluation %d/%d launches", report["days"], report["days"])
    try:
        validate(report, sha(PARENT / "manifest.json"), hashes)
    except ValueError:
        LOG.info("Cloud forecast approved=False")
        raise
    report["approved"] = True
    save(folder / "verification.json", report)
    LOG.info("Cloud forecast approved=True")
    LOG.info(
        "Approved the paired forecast on %d launches, %d site launches",
        report["days"],
        report["site_dates"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    assemble(parser.parse_args().folder)
