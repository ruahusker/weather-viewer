"""Freeze rain recipes and a 24-hour calibration before verifying 2026 gauges."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import (
    rain_amount,
    rain_calendar,
    rain_daily,
    rain_dist_dev,
    rain_distribution,
    rain_samples,
    rain_score,
)
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)
DECISION = Path(__file__).resolve().parents[2] / "docs/fart-water-lock-20261227.json"
METHOD = "simple"
CHOSEN = "mean"
TRIALS = ("r28a", "floor", "blend", CHOSEN)
SOURCES = ("cooperative", "daily")
ALPHA = 0.05 / 4


def calibration(fit: Path) -> rain_distribution.Calibration:
    with np.load(fit, allow_pickle=False) as z:
        details = json.loads(str(z["info"]))
        if (
            details["source"] != "cooperative"
            or details["recipe"] != CHOSEN
            or details["parameters"] != vars(rain_amount.ALTERNATIVES[CHOSEN])
            or details["fit"] != sha(Path(rain_dist_dev.__file__))
            or details["implementation"] != sha(Path(rain_distribution.__file__))
        ):
            raise ValueError("The wet-day fit changed")
        value = rain_distribution.Calibration(
            METHOD,
            z[METHOD + "_center"],
            z[METHOD + "_scale"],
            z[METHOD + "_weights"],
            float(z[METHOD + "_strength"]),
        )
    return value


def decision(root: Path) -> dict:
    fit = root / "curve-mean-1.npz"
    model = calibration(fit)
    versions = [
        rain_amount,
        rain_calendar,
        rain_daily,
        rain_dist_dev,
        rain_distribution,
        rain_samples,
        rain_score,
    ]
    data = root / "development3.npz"
    with np.load(data, allow_pickle=False) as z:
        if int(z["year"]) != 2025 or tuple(z["methods"]) != tuple(
            rain_amount.ALTERNATIVES
        ):
            raise ValueError("Unexpected development table")
    return {
        "development": 2025,
        "test": 2026,
        "implementation": {
            p.name: sha(p)
            for p in [Path(__file__), *(Path(m.__file__) for m in versions)]
        },
        "source": {
            p.name: sha(p)
            for p in (
                data,
                fit,
                root / "hourly-2025.npy",
                root / "cooperative-2025/selection.json",
            )
        },
        "choices": {name: vars(rain_amount.ALTERNATIVES[name]) for name in TRIALS},
        "selected": CHOSEN,
        "wet": METHOD,
        "summary": list(rain_distribution.LABELS),
        "levels": rain_distribution.LEVELS.tolist(),
        "fit": {k: getattr(model, k).tolist() for k in ("center", "scale", "weights")},
        "strength": model.strength,
        "source_primary": "cooperative",
        "replication": "daily",
        "end_leads": list(rain_calendar.LEADS),
        "cohorts": "All finite quality-screened hourly gauge reports with the provided test leads. Pool all three complete 24 h windows. Do not fill absent observations.",
        "tests": [
            "Hourly squared error of selected expected inches vs r28a",
            "Daily squared error of selected expected inches vs r28a",
            "Daily Brier loss for at least 0.01 inch vs fixed storm-duration formula",
            "Daily absolute error for predicted median vs the r28a amount",
        ],
        "guardrails": [
            "No probability order or amount lower-bound failures before or after round trip",
            "Report hourly and daily absolute errors alongside the squared errors",
            "Report dry-day false alarms, missed rain, heavy amounts and snow, even where score gains are clear",
            "Do not substitute median for expected rainfall",
        ],
        "resampling": {
            "block_hours": 168,
            "origin": "2026-01-01T00Z",
            "draws": 5000,
            "seed": 212726,
            "two_sided_alpha": ALPHA,
        },
    }


def check(root: Path, expected: str) -> rain_distribution.Calibration:
    if sha(DECISION) != expected or json.loads(DECISION.read_bytes()) != decision(root):
        raise ValueError("Unknown water confirmation")
    return calibration(root / "curve-mean-1.npz")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    if DECISION.exists():
        raise FileExistsError(DECISION)
    write(DECISION, decision(args.root))
    check(args.root, sha(DECISION))
    LOG.info("Frozen water comparison %s", sha(DECISION))
