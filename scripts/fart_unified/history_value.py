"""Can the last two *forecast* states add information beyond the final forecast?

Estimate simple occurrence rates using 2024 only. On dated 2025 samples,
score the two forecast bits, the current bit and all three together. The
distribution over measured earlier states is a diagnostic of supervision.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision, surface_scores
from scripts.fart_storm import cases
from scripts.fart_unified import arrays, daily, satellite, timing_paths, timing_skill

LOG = logging.getLogger(__name__)
PRIOR = 1024
BANDS = ("earlier", "late")
NAMES = ("climate", "current", "previous", "combined")
CONTROL = "extra"


def histogram(y: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Rows are radar, columns r29a, both in binary order from 000 to 111."""
    if y.shape != base.shape or y.ndim != 3 or len(y) != 3 or np.isinf(y).any():
        raise ValueError("Three hours required")
    valid = np.isfinite(y).all(0)
    if not np.isfinite(base[:, valid]).all():
        raise ValueError("Missing forecast")

    def order(x: np.ndarray) -> np.ndarray:
        a, b, c = x[:, valid] >= 20
        return 4 * a.astype("i4") + 2 * b + c

    return np.bincount(8 * order(y) + order(base), minlength=64).reshape(8, 8)


def table(root: Path, group: str) -> tuple:
    year = 2024 if group == CONTROL else 2025
    clips, _ = timing_skill.read(root, group)
    stamps = np.asarray(cases.launches(cases.load(root, "fit", satellite.PLANS["fit"])))
    rows = []
    for i, (t, h, y, b, _) in enumerate(clips, 1):
        if (
            arrays.training_split(t, h) != year
            or not (np.diff(h.reshape(-1, 3), axis=1) == 1).all()
        ):
            raise ValueError("Incorrect date or lead")
        separate = daily.distant(t + h, stamps).reshape(-1, 3).all(1)
        for j, start in enumerate(range(0, len(h), 3)):
            region = slice(start, start + 3)
            rows.append(
                (
                    (t, int(h[start + 2]), int(separate[j])),
                    histogram(y[region], b[region]),
                )
            )
        if not i % 50:
            LOG.info("%s %d", group, i)
    clocks, boxes = zip(*rows, strict=True)
    if len(clocks) != {"fit": 2688, "extra": 1344, "triplets": 2835}[group]:
        raise ValueError("Different period")
    return np.array(clocks), np.stack(boxes)


def forecast(training: np.ndarray) -> np.ndarray:
    if (
        training.shape != (8, 8)
        or (training < 0).any()
        or not np.isfinite(training).all()
    ):
        raise ValueError("Expected complete 2024 counts")
    total = training.sum(0)
    yes = training[1::2].sum(0)

    def rate(code: np.ndarray) -> np.ndarray:
        den = np.bincount(code, weights=total)
        if (den == 0).any():
            raise ValueError("Unsupported prior")
        return (np.bincount(code, weights=yes) / den)[code]

    keys = np.arange(8)
    current = rate(keys % 2)
    previous = rate(keys // 2)
    combined = (yes + PRIOR * current) / (total + PRIOR)
    return np.stack((np.full(8, yes.sum() / total.sum()), current, previous, combined))


def evaluate(clock: np.ndarray, counts: np.ndarray, probabilities: np.ndarray) -> dict:
    if (
        counts.shape != (len(clock), 8, 8)
        or probabilities.shape != (4, 8)
        or not np.all((probabilities >= 0) & (probabilities <= 1))
        or not len(clock)
        or (counts < 0).any()
    ):
        raise ValueError("Inconsistent score matrix")
    n = counts.sum(1)
    wet = counts[:, 1::2].sum(1)
    scores = n @ (probabilities**2).T + wet @ (1 - 2 * probabilities).T
    weeks = surface_scores.records(clock, draws=8000)
    a = late_decision.combine(np.column_stack((n.sum(1), scores)), *weeks)
    if (a[:, 0] <= 0).any():
        raise ValueError("No measured area")
    v = a[:, 1:] / a[:, :1]
    change = v[:, 3] - v[:, 1]
    b = counts.sum(0).reshape(4, 2, 4, 2)
    # Collapse only endpoints. The earlier radar states remain a label.
    observed = b.sum((1, 3)).T
    occ = b[:, :, :, 1].sum((0, 1))
    hits = b[:, 1, :, 1].sum(0)
    return {
        "weeks": weeks[1].shape[1],
        "examples": len(clock),
        "n": int(a[0, 0]),
        "yes": int(wet.sum()),
        "brier": dict(zip(NAMES, v[0].tolist(), strict=True)),
        "combined_minus_current": [
            float(change[0]),
            *surface_scores.bounds(change[1:]),
        ],
        "by_prediction": observed.tolist(),
        "predicted_wet": occ.tolist(),
        "correct_wet": hits.tolist(),
        "counts": b.reshape(8, 8).tolist(),
    }


def run(root: Path) -> None:
    clock, fit = table(root, CONTROL)
    out = {
        "source": digest(Path(__file__)),
        "maps": timing_paths.CENTER,
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                timing_skill,
                timing_paths,
                arrays,
                daily,
                surface_scores,
                late_decision,
            )
        },
        "training": 2024,
        "prior": PRIOR,
        "names": NAMES,
        "labels": timing_paths.LABELS,
        "calibration": {},
    }
    predictors = {}
    for j, k in enumerate(BANDS):
        subset = fit[(clock[:, 1] >= 36) == j].sum(0)
        predictors[k] = forecast(subset)
        out["calibration"][k] = {
            "counts": subset.tolist(),
            "rates": predictors[k].tolist(),
        }
    for g in ("fit", "triplets"):
        keys, data = table(root, g)
        t, h, far = keys.T
        stamp = t + h if g == "triplets" else t
        for name in [g, "separated"] if g == "triplets" else [g]:
            out[name] = {}
            for j, k in enumerate(BANDS):
                ok = (h >= 36) == j
                if name == "separated":
                    ok &= far.astype(bool)
                out[name][k] = evaluate(stamp[ok], data[ok], predictors[k])
    path = root / "unified/transition-training/audit"
    path.mkdir(exist_ok=True, parents=True)
    LOG.info("History comparison %s", freeze(path / "forecast-history.json", out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
