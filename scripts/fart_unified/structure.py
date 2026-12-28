"""Measure echo clustering at comparable scene coverage on development days.

For a wet radar pixel with at least 90% neighborhood coverage, estimate the
wet fraction among OTHER measured pixels nearby. Subtract the expectation
with the same scene count randomly placed. Compare forecasts and radar over
the same frequency distribution of wet-area classes, by issue week.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import displacement as d
from scripts.fart_unified import arrays, quality, transfer

LOG = logging.getLogger(__name__)
EDGES = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.01)
WIDTHS = (3, 5, 11, 21, 33)
METHODS = ("observed", "r29a", "matched-fixed")


def terms(y: np.ndarray, b: np.ndarray, m: np.ndarray) -> tuple:
    if not y.shape == b.shape == m.shape or y.ndim != 2:
        raise ValueError("Different maps")
    valid = np.isfinite(y)
    choices = np.stack([valid & (v >= 20) for v in (y, b, m)])
    n = valid.sum()
    wet = choices.sum((1, 2))
    rows = np.zeros((len(WIDTHS), 3, 4), "d")
    if n < 2:
        return np.zeros(3, "i"), rows
    bins = np.searchsorted(EDGES[1:], wet / n, side="right")
    for k, size in enumerate(WIDTHS):
        area = d.box(valid, size)
        measured = valid & (area >= 0.90 * size * size)
        for j, a in enumerate(choices):
            ix = measured & a
            if not ix.any():
                continue
            observed = (d.box(a, size)[ix].astype("d") - 1.0) / (area[ix] - 1.0)
            baseline = (wet[j] - 1.0) / (n - 1.0)
            mass = len(observed)
            rows[k, j] = mass, observed.sum(), mass * baseline, mass / n
    return bins, rows


def one(job: tuple) -> tuple:
    root, group, pin, t = job
    cv2.setNumThreads(1)
    source = transfer.Fixed(root, group, pin)
    s, h, b, m, _ = source.get(t)
    targets = arrays.receipt(root, group, "outcomes", arrays.OUTCOMES[group])
    _, y = arrays.read_file(
        root / "unified" / group / "outcomes", targets, t, "y", (s, h)
    )
    result = np.zeros((2, len(WIDTHS), len(EDGES) - 1, 3, 4), "d")
    for u, truth, base, candidate in zip(h, y, b, m, strict=True):
        bins, table = terms(truth, base, candidate)
        for j, x in enumerate(bins):
            result[int(u >= 36), :, x, j] += table[:, j]
    return result


def summarize(x: np.ndarray, t: np.ndarray) -> dict:
    """Direct standardization to the common, fixed number of wet centers per bin."""
    raw = quality.boot(t // 168, x.reshape(len(t), -1)).reshape(-1, *x.shape[1:])
    reports = {}
    for i, size in enumerate(WIDTHS):
        u = raw[:, i]
        count = u[..., 0]
        weight = np.min(count[0], axis=-1)
        valid = weight > 0
        if not valid.any():
            raise ValueError("No common wet scenes")
        availability = np.all(count > 0, axis=-1) * weight[None]
        scale = availability.sum(1)
        ok = scale > 0
        rates = u[..., 1:3] / np.maximum(1, count[..., None])
        normalized = (rates * availability[..., None, None]).sum(1)[ok] / scale[
            ok, None, None
        ]
        freq = normalized[..., 0]
        extra = freq - normalized[..., 1]
        reports[str(3 * size)] = {
            "centers": int(weight.sum()),
            "draws": int(ok.sum() - 1),
            "wet_neighbor": quality.summary(freq),
            "excess": quality.summary(extra),
            "excess_delta": quality.summary(extra - extra[:, 0:1]),
            "raw": u[0].round(6).tolist(),
        }
    return reports


def run(root: Path, group: str, pin: str, workers: int) -> None:
    source = transfer.Fixed(root, group, pin)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = np.stack(
            list(pool.map(one, [(root, group, pin, t) for t in source.issues]))
        )
    result = {
        "maps": pin,
        "labels": arrays.OUTCOMES[group],
        "methods": METHODS,
        "edges": EDGES,
        "source": digest(Path(__file__)),
        "group": group,
    }
    for i, name in enumerate(("earlier", "late")):
        result[name] = summarize(rows[:, i], np.array(source.issues))
    LOG.info("%s structure %s", group, freeze(source.folder / "neighbors.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("extra", "fit"))
    p.add_argument("--pin", required=True)
    p.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    a = p.parse_args()
    run(a.root, a.group, a.pin, a.workers)
