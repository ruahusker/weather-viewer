"""Diagnostic skill of 15 km forecast rankings on paired 2025 radar.

Use common radar coverage. The ordered scores take no radar inputs.
Matching the area of a measured event only fixes a diagnostic operating
point. It is never available to select a threshold at forecast time.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import storm_fit as fit
from scripts.fart_moisture import storm_labels as labels
from scripts.fart_moisture import storm_response as response
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive

LOG = logging.getLogger(__name__)
AREAS = np.array([0.10, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0])
THRESHOLDS = np.array(
    [
        0.01,
        0.025,
        0.05,
        0.075,
        0.1,
        0.125,
        0.15,
        0.175,
        0.20,
        0.25,
        0.30,
        0.35,
        0.40,
        0.50,
    ]
)


def ranked(
    x: np.ndarray, y: np.ndarray, n: np.ndarray, areas: np.ndarray
) -> np.ndarray:
    """Precision, CSI and score needed for each forecast-to-observed area ratio.

    A tied score bucket contributes proportional hits, independent of site order.
    """
    if (
        x.shape != y.shape
        or x.shape != n.shape
        or x.ndim != 1
        or not np.isfinite(x + y + n).all()
        or np.any((n < 0) | (y < 0) | (y > n))
        or y.sum() <= 0
        or areas.min() <= 0
    ):
        raise ValueError("Invalid assessment")
    use = n > 0
    score = x[use]
    truth = y[use]
    count = n[use]
    i = np.argsort(-score, kind="stable")
    steps = np.flatnonzero(np.r_[score[i][1:] != score[i][:-1], True])
    hits = np.r_[0, np.cumsum(truth[i], dtype=float)[steps]]
    totals = np.r_[0, np.cumsum(count[i], dtype=float)[steps]]
    amount = np.minimum(areas * hits[-1], totals[-1])
    matched = np.interp(amount, totals, hits)
    cutoff = score[i][steps[np.searchsorted(totals, amount) - 1]]
    return np.stack(
        [matched / amount, matched / (amount + hits[-1] - matched), cutoff], axis=-1
    )


def thresholds(x: np.ndarray, y: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Direct contingency tables at fixed probability thresholds."""
    j = np.searchsorted(THRESHOLDS, x, side="right")

    def cdf(v: np.ndarray) -> np.ndarray:
        by = np.bincount(j, weights=v, minlength=len(THRESHOLDS) + 1)
        return np.cumsum(by[::-1])[::-1][1:]

    k = cdf(y)
    r = cdf(n)
    return np.stack([k, r, np.full_like(k, y.sum()), np.full_like(k, n.sum())], axis=1)


def projected(folder: Path, d: dict) -> dict:
    f = response.models(folder / "fitted-1.npz")
    groups = fit.group(d["valid"])
    outputs = {}
    for name in fit.MODES:
        values = np.empty((len(groups), 3), dtype="f")
        for g in range(fit.K):
            ids = np.flatnonzero(groups == g)
            for j in range(0, len(ids), 100000):
                w = ids[j : j + 100000]
                values[w] = f[name, g].forecast(d["x"][w])
        outputs[name] = values
    return outputs


def evaluate(data: dict, scores: dict, output: Path, files: dict) -> None:
    k, n = fit.targets(data["y"])
    if not scores or output.exists():
        raise ValueError("Require a new report")
    between = []
    fixed = []
    for onset in range(3):
        for lim in (24, 36, 48, 60):
            use = (data["lead"] >= lim) if lim == 36 else (data["lead"] == lim)
            a = k[use, onset]
            b = n[use, onset]
            between.append(
                [ranked(v[use, onset], a, b, AREAS) for v in scores.values()]
            )
            fixed.append([thresholds(v[use, onset], a, b) for v in scores.values()])
    archive(
        output,
        areas=AREAS,
        thresholds=THRESHOLDS,
        rank=np.reshape(between, (3, 4, len(scores), len(AREAS), 3)),
        counts=np.reshape(fixed, (3, 4, len(scores), len(THRESHOLDS), 4)),
        methods=list(scores),
        proof=list(files.values()),
        code=sha(Path(__file__)),
    )
    LOG.info("Recorded %d rows, %s", len(k), sha(output))


def run(root: Path, output: Path) -> None:
    path = root / "joint-0-1"
    if sha(path / "manifest.json") != response.COHORT:
        raise ValueError("Missing full development roster")
    d = fit.load(path)
    result = projected(root, d)
    x = d["x"]
    for name in ("p20", "p35", "q20", "near20", "anchor20", "pop", "amount"):
        a = x[:, labels.COLUMNS.index(name)].astype("f")
        result[name] = np.broadcast_to(a[:, None], (len(a), 3))
    evaluate(
        d, result, output, {"models": response.RECEIPT, "training": response.COHORT}
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.root, args.output)
