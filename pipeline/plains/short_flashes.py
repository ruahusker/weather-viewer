"""Preregister and obtain independent observation times for the 1–3 h GLM test.

Keep the original 60 h gate intact. Do not use any previously scored flash
window. At each of the original randomly chosen clocks, shift the issue by
36 hours, then obtain a new scan at issue and at each of the three leads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import requests

from . import lightning
from .coverage import ROOT
from .release import digest

FIRST = date(2026, 1, 4)
LAST = date(2026, 12, 20)
ARCHIVE = ROOT / "flash_confirmation"
LOG = logging.getLogger(__name__)


REGISTRATION = "22a677e3718d27d79cf744a3072f67ed87cf3603fd09ac02a939813df0f2d96b"
LEADS = (1, 2, 3)


def eligible(scores: dict, rules: dict) -> bool:
    """Use the thresholds filed before any of the new observations were read."""
    if set(scores) != set(rules["required_modes"]):
        return False
    for mode in scores.values():
        summary = mode["all"]
        if (
            mode["blocks"] < rules["minimum_days"]
            or not mode["interval95"][0] > 0
            or not summary["gain"] >= rules["minimum_aggregate_gain"]
            or not summary["constant_skill"] > rules["minimum_skill_vs_constant"]
            or set(mode["leads"]) != {str(h) for h in LEADS}
        ):
            return False
        for row in (summary, *mode["leads"].values()):
            if (
                row["positive"] < rules["minimum_positives"]
                or row["days"] < rules["minimum_days"]
                or not row["gain"] >= -rules["maximum_single_lead_loss"]
            ):
                return False
    return True


def verify_bundle(directory: Path, report: dict) -> None:
    """Require the frozen short-range study and the exact three tested networks."""
    frozen = plan(directory)
    registered = hashlib.sha256(json.dumps(frozen, indent=2).encode()).hexdigest()
    if (
        registered != REGISTRATION
        or report.get("version") != 1
        or report.get("registration") != registered
        or report.get("approved") is not True
        or report.get("models") != frozen["models"]
        or report.get("leads") != list(LEADS)
        or report.get("planned") != len(frozen["intervals"])
        or not 0 < report.get("intervals", 0) <= report.get("files", 0) <= report["planned"]
        or not eligible(report.get("scores", {}), frozen)
    ):
        raise ValueError("Missing independent 1–3 h flash verification")


def cases() -> list[datetime]:
    ordered = sorted(lightning.starts(FIRST, LAST))
    issues = [
        t + timedelta(hours=36)
        for j, t in enumerate(ordered)
        if not j or t - ordered[j - 1] > timedelta(hours=4)
    ]
    extra = [
        t + timedelta(hours=h)
        for t in issues
        for h in range(4)
        if (t + timedelta(hours=3)).date() < LAST
    ]
    prior = set(lightning.starts(date(2026, 1, 1), LAST))
    if prior.intersection(extra) or len(extra) != len(set(extra)):
        raise ValueError("Reused previously evaluated scan")
    return extra


def plan(models: Path) -> dict:
    return {
        "name": "forecast flash activity, hours 1–3",
        "version": 1,
        "units": "expected ln(1+N), ten minutes, 40 km",
        "models": {
            k: digest(models / (k + ".pt")) for k in ("flash", "glm", "flash_potential")
        },
        "intervals": [a.strftime("%Y%m%d%H") for a in cases()],
        "reference": "same probability with constant positive log intensity from training",
        "required_modes": ["direct", "adjusted"],
        "minimum_days": 90,
        "minimum_positives": 100,
        "minimum_aggregate_gain": 0.01,
        "maximum_single_lead_loss": 0.01,
        "minimum_skill_vs_constant": 0.0,
        "resample": "paired 3-day blocks, seed 5226, 5000 replicates",
        "require_positive_gain_lower_percentile": 2.5,
    }


def collect(models: Path) -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    descriptor = ARCHIVE / "plan.json"
    proposal = plan(models)
    if descriptor.exists():
        if json.loads(descriptor.read_text()) != proposal:
            raise ValueError("Forecast weights or evaluation plan have changed")
    else:
        if any(ARCHIVE.glob("*.npz")):
            raise ValueError("Data already present before registration")
        descriptor.write_text(json.dumps(proposal, indent=2))
    LOG.info("Frozen plan %s", digest(descriptor))
    tasks = cases()
    with requests.Session() as session:
        errors = 0
        for j, t in enumerate(tasks, 1):
            path = ARCHIVE / t.strftime("%Y%m%d%H.npz")
            if path.exists():
                lightning.load(path, t)
                continue
            try:
                found = lightning.fetch(session, t, path)
                LOG.info(
                    "%d/%d %s %s",
                    j,
                    len(tasks),
                    t,
                    "complete" if found else "incomplete",
                )
                errors = 0
            except (
                ValueError,
                OSError,
                RuntimeError,
                KeyError,
                AttributeError,
                ElementTree.ParseError,
            ) as exc:
                LOG.warning("Unavailable GLM window %s: %.150s", t, exc)
                errors += 1
                if errors >= 4:
                    raise


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    collect(parser.parse_args().models)
