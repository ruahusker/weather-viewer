"""Choose a storm tracking curve on earlier data and verify it on new radars.

Optimizer data, selection data and evaluation scans use disjoint calendar
years. Additional radar sites at the same launch share a weather situation.
All confidence intervals therefore keep entire weeks together.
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

from .detail_scores import (
    SOURCE,
    checksums,
    measure,
    options,
    save,
    value,
)
from .storm_cases import CONTEXT, sha
from .storm_features import ECHO_KEYS, STORM_LEADS, VERSION
from .storm_model import read_cuts
from .storm_scores import GROUPS, PARENT, eligible
from .storm_track import Tracked

LOG = logging.getLogger(__name__)
ROOT = SOURCE.parent / "echo_track"
SELECTION = ROOT / "selected"
SOURCES = {"original": -1, "spatial": 0, "additional": 1}
TEST = (3, 4, 5)
# Fixed decays by forecast hour for tracking the echo envelope. Preserve
# more of the observed contrast than the potentially changing area mean.
DECAYS = (
    (0.56, 0.43, 0.34, 0.26, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.04, 0.03),
    (0.71, 0.62, 0.55, 0.48, 0.41, 0.35, 0.30, 0.26, 0.22, 0.19, 0.16, 0.14),
    (0.82, 0.75, 0.68, 0.61, 0.55, 0.50, 0.45, 0.41, 0.37, 0.33, 0.30, 0.27),
    (0.87, 0.81, 0.76, 0.71, 0.66, 0.61, 0.57, 0.53, 0.49, 0.46, 0.43, 0.40),
    (0.92, 0.88, 0.84, 0.80, 0.77, 0.74, 0.71, 0.68, 0.65, 0.62, 0.59, 0.56),
)


def settings(cuts: np.ndarray) -> dict[str, tuple[Tracked | None, np.ndarray]]:
    """Hold all network probabilities fixed throughout the comparison."""
    reference = options(cuts)["width-3-retention-1.0-adjustment-1.0"][1]
    trial = {"original": (None, cuts)}
    for index, mean in enumerate(DECAYS):
        fine = tuple(w + (1 - w) * 0.88 * np.exp(-i / 11) for i, w in enumerate(mean))
        for initiation in (0.65, 1.0):
            for j, thresholds in enumerate((cuts, reference)):
                curve = Tracked(mean, tuple(float(w) for w in fine), initiation)
                name = f"track-{index + 1}-formation-{initiation}-cuts-{j}"
                trial[name] = (curve, thresholds)
    return trial


def quality(scores: dict) -> float:
    """Reward neighborhood matches as well as realistic structure and event skill."""
    result = value(scores)
    for key in ECHO_KEYS:
        for level in ("20", "35"):
            table = scores["1-12"][key][level]
            result += (
                0.25 * table["growth"]["csi"] + 0.7 * table["growth"]["fss_33km"]
            ) / len(ECHO_KEYS)
    return float(result)


def source_info() -> dict:
    """Identify exact predictor, radar geometry, scorer and calibrated probabilities."""
    files = checksums(SOURCE)
    calibration = json.loads((SOURCE / "selection.json").read_bytes())
    if (
        files != calibration["files"]
        or sha(CONTEXT) != calibration["context"]
        or sha(PARENT / "manifest.json") != calibration["parent"]
    ):
        raise ValueError("Unexpected reference release")
    return {
        "reference": files,
        "parent": calibration["parent"],
        "context": calibration["context"],
        "method": sha(Path(__file__).with_name("storm_detail.py")),
        "tracking": sha(Path(__file__).with_name("storm_track.py")),
        "verification_method": sha(Path(__file__)),
        "dependencies": {
            f: sha(Path(__file__).with_name(f))
            for f in (
                "nexrad_locations.json",
                "storm_spatial.py",
                "storm_features.py",
                "storm_model.py",
                "storm_scores.py",
                "detail_scores.py",
                "storm_cases.py",
            )
        },
        "evaluation_sites": list(TEST),
    }


def explore(label: str) -> None:
    if label not in SOURCES:
        raise ValueError("Unknown radar development set")
    identity = source_info()
    trials = settings(read_cuts(SOURCE))
    report, meta = measure("development", (SOURCES[label],), trials)
    if meta["context"] != identity["context"]:
        raise ValueError("Incompatible inputs")
    scores = {k: quality(m) for k, m in report.items()}
    ROOT.mkdir(exist_ok=True, parents=True)
    save(
        ROOT / (label + "-scores.json"),
        {"source": meta, "scores": report, "quality": scores, **identity},
    )
    for name in sorted(scores, key=scores.get, reverse=True):
        LOG.info("%s %s %.6f", label, name, scores[name])


def freeze() -> None:
    """Select for consistency over geographically separated development sites."""
    if SELECTION.exists():
        raise FileExistsError(SELECTION)
    checks = source_info()
    trials = settings(read_cuts(SOURCE))
    records = [json.loads((ROOT / (k + "-scores.json")).read_bytes()) for k in SOURCES]
    if any(
        set(r["scores"]) != set(trials) or any(r[k] != v for k, v in checks.items())
        for r in records
    ):
        raise ValueError("Changed radar experiment")
    scores = {}
    for name in trials:
        changes = [
            quality(r["scores"][name]) - quality(r["scores"]["original"])
            for r in records
        ]
        scores[name] = float(0.5 * np.mean(changes) + 0.5 * min(changes))
    chosen = max(scores, key=scores.get)
    curve, cuts = trials[chosen]
    if curve is None or scores[chosen] <= 0:
        raise ValueError("No development gain")
    SELECTION.mkdir(parents=True)
    for i in (1, 2):
        shutil.copyfile(SOURCE / f"network-{i}.pt", SELECTION / f"network-{i}.pt")
    np.save(SELECTION / "cutoffs.npy", cuts)
    frozen = {
        **checks,
        "recipe": chosen,
        "detail": curve.record(),
        "scores": scores,
        "files": checksums(SELECTION),
        "development": [r["source"] for r in records],
        "last_valid": max(r["source"]["last_valid"] for r in records),
    }
    save(SELECTION / "selection.json", frozen)
    LOG.info("Frozen %s %s", chosen, sha(SELECTION / "selection.json"))


def improves(report: dict, prior: dict) -> bool:
    """Retain the same minimum standards as the initial radar experiment."""
    if value(report) <= value(prior):
        return False
    for layer in ECHO_KEYS:
        new, old = (r["1-3"][layer] for r in (report, prior))
        a, b = new["spatial"], old["spatial"]
        if (
            abs(a["contrast"] - a["observed"]) >= abs(b["contrast"] - b["observed"])
            or a["mae"] > b["mae"] * 1.05
            or new["20"]["growth"]["fss_33km"] < old["20"]["growth"]["fss_33km"] - 0.025
        ):
            return False
    return True


def check() -> None:
    """Use only the prespecified extra sites and the unchanged published reference."""
    frozen = json.loads((SELECTION / "selection.json").read_bytes())
    if any(frozen[k] != v for k, v in source_info().items()) or frozen[
        "files"
    ] != checksums(SELECTION):
        raise ValueError("Selection changed before verification")
    trials = {
        "original": (None, read_cuts(SOURCE)),
        "selected": (
            Tracked.load(frozen["detail"]),
            read_cuts(SELECTION),
            frozen["last_valid"],
        ),
    }
    rows, meta = measure("check", TEST, trials, final=True)
    report, prior = rows["selected"], rows["original"]
    passed = bool(eligible(report) and improves(report, prior))
    save(
        SELECTION / "verification.json",
        {
            **meta,
            "scores": report,
            "selection": frozen,
            "files": frozen["files"],
            "parent": frozen["parent"],
            "detail": frozen["detail"],
            "leads": list(STORM_LEADS),
            "version": VERSION,
            "units": "dBZ",
            "previous": {k: prior[k] for k in GROUPS},
            "approved": passed,
        },
    )
    LOG.info(
        "Measured detail improved %s, passes echo tests %s, tracking approved %s",
        improves(report, prior),
        eligible(report),
        passed,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*SOURCES, "freeze", "check"))
    action = parser.parse_args().stage
    if action in SOURCES:
        explore(action)
    elif action == "freeze":
        freeze()
    else:
        check()
