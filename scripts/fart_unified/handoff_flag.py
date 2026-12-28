"""Development-only sensitivity of the tracked radar model to its F03/F04 features.

Change one feature, the probability cutoffs or the trajectory weights at a
time. Keep the trajectory, weather and every other predictor fixed. A flipped
indicator is outside the training distribution. This is a diagnosis of the
radar branch before satellite blending, without changing any published map.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import storm_detail, storm_model, storm_track
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import tracked_cases as tc

LOG = logging.getLogger(__name__)
LEADS = (2, 3, 4, 5, 6)
THRESHOLDS = (5, 20, 35)
CHANGES = ("control", "flag", "cutoffs", "weight", "all")
COLUMNS = (
    "measured",
    "wet",
    "forecast",
    "hits",
    "removed",
    "added",
    "lost_hits",
    "new_hits",
)


def flip(features: np.ndarray, lead: int) -> np.ndarray:
    """Leave motion, lead, smooth decay and other predictors unchanged."""
    if (
        lead not in LEADS
        or features.ndim != 2
        or not len(features)
        or features.shape[1] != storm_model.CHANNELS
        or features.dtype != np.float16
        or not np.isfinite(features).all()
        or not (features[:, -3] == lead).all()
        or not (features[:, -2] == np.float16(np.exp(-lead / 2.5))).all()
        or not (features[:, -1] == int(lead <= 3)).all()
    ):
        raise ValueError("Unexpected radar predictors")
    changed = features.copy()
    changed[:, -1] = int(lead > 3)
    return changed


def changed_counts(target: np.ndarray, fields: list[np.ndarray]) -> np.ndarray:
    """Score the same measured cells. Count gains and losses against control."""
    if (
        target.ndim != 1
        or not fields
        or any(
            x.shape != target.shape
            or np.isinf(x).any()
            or not np.array_equal(np.isfinite(x), np.isfinite(fields[0]))
            for x in fields
        )
        or np.isinf(target).any()
    ):
        raise ValueError("Unequal radar coverage")
    ok = np.isfinite(fields[0]) & np.isfinite(target)
    obs = target[ok, None] >= THRESHOLDS
    forecasts = np.stack(fields)[:, ok, None] >= THRESHOLDS
    away = forecasts[:1] & ~forecasts
    added = ~forecasts[:1] & forecasts
    counts = np.empty((len(fields), len(THRESHOLDS), len(COLUMNS)), np.int64)
    counts[:, :, 0] = ok.sum()
    counts[:, :, 1] = obs.sum(axis=0)
    for i, values in enumerate(
        (forecasts, forecasts & obs, away, added, away & obs, added & obs), 2
    ):
        counts[:, :, i] = values.sum(axis=1)
    return counts


def contrasts(
    lead: int,
    features: np.ndarray,
    initial: np.ndarray,
    motion: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    models: list,
    cuts: np.ndarray,
    detail: storm_track.Tracked,
) -> list[np.ndarray]:
    """Evaluate the F03 versus F04 switch, holding trajectory coordinates fixed."""
    other = 4 if lead <= 3 else 3
    changed = flip(features, lead)
    p = storm_model.probabilities(models, features)
    q = storm_model.probabilities(models, changed)
    sample, local = storm_detail.transport(
        rows, cols, features[:, -8:-6], lead, initial, motion, detail.window
    )
    out = []
    for probs, gate, weight in (
        (p, lead, lead),
        (q, lead, lead),
        (p, other, lead),
        (p, lead, other),
        (q, other, other),
    ):
        raw = storm_model.forecast(probs, cuts[gate - 1], initial)
        out.append(detail.blend(raw, sample, local, weight)[:, 0])
    return out


def diagnose(root: Path) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    chosen = tc.check(tc.STORM)
    detail = storm_track.restore(chosen["detail"])
    if not isinstance(detail, storm_track.Tracked):
        raise TypeError("Unrecognized radar tracking")
    models = storm_model.read_models(tc.STORM)
    cuts = storm_model.read_cuts(tc.STORM)
    context = digest(tc.echo_scores.CONTEXT)
    sites = set()
    results = {}
    proof = hashlib.sha256()
    for day, issue, h in tc.echo_scores.schedule():
        day, issue, h = int(day), int(issue), int(h)
        if day // 10000 != 2025 or h not in LEADS:
            continue
        counts = np.zeros((len(CHANGES), len(THRESHOLDS), len(COLUMNS)), np.int64)
        number = 0
        for path in tc.sources("development", day):
            with np.load(path, allow_pickle=False) as data:
                key = day, str(data["site"])
                if (
                    key in sites
                    or int(data["lead"]) != h
                    or int(data["issue"]) != issue
                    or int(data["day"]) != day
                    or str(data["context"]) != context
                    or int(data["version"]) != storm_model.VERSION
                ):
                    raise ValueError("Different radar sample")
                sites.add(key)
                fields = contrasts(
                    h,
                    data["features"],
                    data["initial"].astype("f"),
                    data["motion"].astype("f"),
                    data["rows"],
                    data["cols"],
                    models,
                    cuts,
                    detail,
                )
                counts += changed_counts(data["target"][:, 0], fields)
            proof.update(digest(path).encode())
            number += 1
        if not number or str(day) in results:
            raise ValueError("Missing or repeated day")
        results[str(day)] = {
            "lead": h,
            "issue": issue,
            "sites": number,
            "counts": counts.tolist(),
        }
        if len(results) % 30 == 0:
            LOG.info("%d dates, %d site cases", len(results), len(sites))
    if {r["lead"] for r in results.values()} != set(LEADS):
        raise ValueError("Missing lead")
    folder = root / "unified/qc/handoff-flag"
    folder.mkdir(exist_ok=True, parents=True)
    record = {
        "columns": COLUMNS,
        "changes": CHANGES,
        "thresholds": THRESHOLDS,
        "release": tc.LOCKS[tc.STORM],
        "context": context,
        "inputs": proof.hexdigest(),
        "source": digest(Path(__file__)),
        "cases": results,
        "modules": {
            mod.__name__: digest(Path(mod.__file__))
            for mod in (storm_model, storm_track, storm_detail, tc)
        },
    }
    LOG.info(
        "2025 unchanged measurements on %d dates, %d site cases",
        len(results),
        len(sites),
    )
    return freeze(folder / "flag.json", record)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Sensitivity %s", diagnose(**vars(parser.parse_args())))
