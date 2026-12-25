"""Evaluate the larger radar training sample without reusing previous test sites.

The training and checkpoint calendars remain fixed. Use the original development
archive to estimate cutoffs, then require consistency on two extra sites per day.
The comparison reference is the approved radar version, never the earlier
experiment that failed a release check.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from . import track_scores
from .detail_scores import SOURCE, checksums, measure, save
from .storm_cases import CONTEXT, sha
from .storm_features import ECHO_KEYS, STORM_LEADS, VERSION
from .storm_model import read_cuts
from .storm_scores import GROUPS, PARENT, calibration, eligible
from .storm_track import Tracked, restore
from .train_storm_growth import destination

LOG = logging.getLogger(__name__)
MODEL = destination(False, False, True)
ROOT = MODEL.parent / "echo_expanded"
SELECTED = ROOT / "selected"
TEST = (2,)


def reference() -> tuple[Path, dict]:
    """Identify the comparison model before scoring the fresh spatial check."""
    for folder in (track_scores.SELECTION, SOURCE):
        proof = folder / "verification.json"
        if not proof.is_file():
            continue
        report = json.loads(proof.read_bytes())
        if not report["approved"]:
            continue
        if report["parent"] != sha(PARENT / "manifest.json") or report[
            "files"
        ] != checksums(folder):
            raise ValueError("Mismatched production reference")
        return folder, report
    raise ValueError("No eligible production reference")


def evidence() -> dict:
    """Bind the source data, test split, code, architecture and prior release."""
    files = checksums(MODEL)
    selection = json.loads((MODEL / "selection.json").read_bytes())
    report = track_scores.source_info()
    if (
        selection["files"] != files
        or selection["parent"] != report["parent"]
        or selection["context"] != sha(CONTEXT)
        or set(TEST) & set(track_scores.TEST)
    ):
        raise ValueError("Inconsistent extended storm experiment")
    checkpoints = []
    for n in (1, 2):
        model = torch.load(
            MODEL / f"network-{n}.pt", weights_only=True, map_location="cpu"
        )
        sample = model["train"]
        if (
            len(sample["sources"]) != 3
            or len({s["hash"] for s in sample["sources"]}) != 3
            or any(min(s["leads"]) < 95 for s in sample["sources"])
            or sample["context"] != selection["context"]
            or model["dev"]["hash"] != selection["hash"]
            or sample["rows"] != sum(s["rows"] for s in sample["sources"])
        ):
            raise ValueError("Incomplete expanded training archive")
        checkpoints.append(sample)
    if checkpoints[0] != checkpoints[1]:
        raise ValueError("Different training samples")
    folder, prior = reference()
    return {
        **report,
        "reference": prior["files"],
        "reference_proof": sha(folder / "verification.json"),
        "verification_method": sha(Path(__file__)),
        "recipe_source": sha(Path(track_scores.__file__)),
        "fit_source": sha(Path(__file__).with_name("train_storm_growth.py")),
        "training": checkpoints[0],
        "calibrated": files,
        "evaluation_sites": list(TEST),
    }


def explore() -> None:
    """All intensity and display decisions use only the 2025 calendar."""
    if SELECTED.exists():
        raise FileExistsError(SELECTED)
    calibration(MODEL)
    identity = evidence()
    ROOT.mkdir(parents=True, exist_ok=True)
    trials = track_scores.settings(read_cuts(MODEL))
    for name, rank in track_scores.SOURCES.items():
        scores, meta = measure("development", (rank,), trials, weights=MODEL)
        if meta["context"] != identity["context"]:
            raise ValueError("Unexpected development data")
        if (
            rank == -1
            and meta["samples"][0]["hash"]
            != json.loads((MODEL / "selection.json").read_bytes())["hash"]
        ):
            raise ValueError("Radar calibration covers different dates")
        values = {key: track_scores.quality(block) for key, block in scores.items()}
        save(
            ROOT / (name + "-scores.json"),
            {**identity, "source": meta, "scores": scores, "quality": values},
        )
        LOG.info("Completed %s, %d spot checks", name, meta["cases"])


def freeze() -> None:
    """Select weights and reconstruction prior to evaluating any new radar cases."""
    if SELECTED.exists():
        raise FileExistsError(SELECTED)
    identity = evidence()
    trials = track_scores.settings(read_cuts(MODEL))
    records = [
        json.loads((ROOT / (k + "-scores.json")).read_bytes())
        for k in track_scores.SOURCES
    ]
    if any(
        set(r["scores"]) != set(trials) or any(r[k] != v for k, v in identity.items())
        for r in records
    ):
        raise ValueError("Mismatched development records")
    ranking = {}
    for name in trials:
        delta = [
            track_scores.quality(r["scores"][name])
            - track_scores.quality(r["scores"]["original"])
            for r in records
        ]
        ranking[name] = float(0.5 * np.mean(delta) + 0.5 * min(delta))
    chosen = max(ranking, key=ranking.get)
    curve, cuts = trials[chosen]
    if not isinstance(curve, Tracked) or ranking[chosen] <= 0:
        raise ValueError("No consistent gain from tracking in development")
    SELECTED.mkdir(parents=True)
    for n in (1, 2):
        shutil.copyfile(MODEL / f"network-{n}.pt", SELECTED / f"network-{n}.pt")
    np.save(SELECTED / "cutoffs.npy", cuts)
    frozen = {
        **identity,
        "detail": curve.record(),
        "recipe": chosen,
        "scores": ranking,
        "development": [r["source"] for r in records],
        "files": checksums(SELECTED),
        "last_valid": max(r["source"]["last_valid"] for r in records),
    }
    save(SELECTED / "selection.json", frozen)
    LOG.info("Frozen %s %s", chosen, sha(SELECTED / "selection.json"))


def better(report: dict, previous: dict) -> bool:
    """Require real recovery at longer leads while preserving short-range detail."""
    if track_scores.quality(report) <= track_scores.quality(previous):
        return False
    a, b = [r["7-12"]["reflectivity"]["20"]["growth"] for r in (report, previous)]
    if a["csi"] <= b["csi"] or a["fss_33km"] < b["fss_33km"]:
        return False
    for layer in ECHO_KEYS:
        current, old = (r["1-3"][layer] for r in (report, previous))
        u, v = current["spatial"], old["spatial"]
        if (
            abs(u["contrast"] - u["observed"])
            > abs(v["contrast"] - v["observed"]) + 0.15
            or u["mae"] > v["mae"] * 1.03
            or any(
                current[t]["growth"]["fss_33km"] < old[t]["growth"]["fss_33km"] - 0.015
                for t in ("20", "35")
            )
        ):
            return False
    return True


def check() -> None:
    """Replay reference and candidate at exactly the same new locations."""
    frozen = json.loads((SELECTED / "selection.json").read_bytes())
    if any(frozen[k] != v for k, v in evidence().items()) or frozen[
        "files"
    ] != checksums(SELECTED):
        raise ValueError("Frozen radar candidate changed")
    ref, old = reference()
    results = []
    for folder, which in [(ref, old), (SELECTED, frozen)]:
        curve = restore(which["detail"]) if "detail" in which else None
        trial = {"selected": (curve, read_cuts(folder), frozen["last_valid"])}
        block, meta = measure("check", TEST, trial, final=True, weights=folder)
        results.append((block["selected"], meta))
    (prior, before), (report, meta) = results
    if meta != before:
        raise ValueError("Reference and candidate were scored on different radar cases")
    approved = bool(eligible(report) and better(report, prior))
    save(
        SELECTED / "verification.json",
        {
            **meta,
            "scores": report,
            "selection": frozen,
            "parent": frozen["parent"],
            "files": frozen["files"],
            "leads": list(STORM_LEADS),
            "version": VERSION,
            "units": "dBZ",
            "detail": frozen["detail"],
            "previous": {k: prior[k] for k in GROUPS},
            "approved": approved,
        },
    )
    LOG.info("Expanded radar forecast approved %s", approved)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    actions = {"explore": explore, "freeze": freeze, "check": check}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(actions))
    actions[parser.parse_args().stage]()
