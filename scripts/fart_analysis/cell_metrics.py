"""Match individual radar cores one-to-one on the same measured 3 km grid.

A peak needs three or more active cells in a 3 by 3 box. Suppress duplicate
maxima less than 12 km apart. Keep core centers at least two pixels inside
the common support, preventing no-data edges from inventing either partner.
Matching maximizes the count then minimizes distance, in that order.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

LEVELS = (25, 35, 40)
RADII = (12, 24, 48)
FIELDS = ("forecast", "observed", "hit", "distance", "penalty", "denominator", "any")


def peaks(values: np.ndarray, valid: np.ndarray, level: float) -> np.ndarray:
    if (
        values.shape != valid.shape
        or values.ndim != 2
        or valid.dtype != bool
        or not np.isfinite(values[valid]).all()
    ):
        raise ValueError("Common radar support required")
    active = valid & (values >= level)
    if not active.any():
        return np.empty((0, 2), "d")
    inner = cv2.erode(
        valid.astype("u1"),
        np.ones((5, 5), "u1"),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    enough = (
        cv2.boxFilter(
            active.astype("u1"),
            cv2.CV_32F,
            (3, 3),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        >= 3
    )
    weights = np.where(valid, np.maximum(0, values - (level - 8)), 0).astype("f")
    field = cv2.GaussianBlur(weights, (5, 5), 0.8)
    field[~(active & enough & (inner != 0))] = -1
    mx = cv2.dilate(field, np.ones((5, 5), "u1"))
    y, x = np.nonzero((field >= 0) & (field == mx))
    # A connected plateau yields one maximum, including the uniform-field case.
    if len(y) > 1:
        mask = np.zeros_like(inner)
        mask[y, x] = 1
        count, labels, _, centers = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        if count - 1 < len(y):
            target = labels[y, x]
            d2 = (y - centers[target, 1]) ** 2 + (x - centers[target, 0]) ** 2
            order = np.lexsort((x, y, d2, target))
            _, idx = np.unique(target[order], return_index=True)
            use = order[idx]
            y, x = y[use], x[use]
    order = np.lexsort((x, y, -values[y, x], -field[y, x]))
    take = np.ones(len(y), bool)
    for j in order:
        if take[j]:
            take[(x - x[j]) ** 2 + (y - y[j]) ** 2 < 16] = False
            take[j] = True
    return np.column_stack((y[take], x[take])).astype("d") * 3.0


def match(prediction: np.ndarray, truth: np.ndarray, radius: float) -> np.ndarray:
    """Rows hold coordinates in km. Include an explicit missed-object cost."""
    a, b = len(prediction), len(truth)
    if (
        radius <= 0
        or prediction.shape != (a, 2)
        or truth.shape != (b, 2)
        or not (np.isfinite(prediction).all() and np.isfinite(truth).all())
    ):
        raise ValueError("Invalid storm centers")
    distances = cdist(prediction, truth)
    penalty = (min(a, b) + 1) * radius
    rows, cols = linear_sum_assignment(
        np.where(distances <= radius, distances, penalty)
    )
    chosen = distances[rows, cols]
    hits = chosen[chosen <= radius]
    n = len(hits)
    total = hits.sum()
    # Cost of each unmatched object is half a radius. A missed storm plus
    # a false one costs as much as one pair at the allowed distance.
    return np.array(
        [
            a,
            b,
            n,
            total,
            total + radius * 0.5 * (a + b - 2 * n),
            0.5 * (a + b),
            int(a + b > 0),
        ],
        "d",
    )


def evaluate(y: np.ndarray, maps: np.ndarray) -> np.ndarray:
    valid = np.isfinite(y)
    out = np.empty((len(maps), len(LEVELS), len(RADII), len(FIELDS)), "d")
    for k, threshold in enumerate(LEVELS):
        observed = peaks(y, valid, threshold)
        for i, x in enumerate(maps):
            issued = peaks(x, valid, threshold)
            for j, radius in enumerate(RADII):
                out[i, k, j] = match(issued, observed, radius)
    return out


def scores(totals: np.ndarray) -> dict:
    from scripts.fart_moisture.metrics import ratio

    a, b, n, d, c, e, _wet = np.moveaxis(totals, -1, 0)
    return {
        "csi": ratio(n, a + b - n),
        "pod": ratio(n, b),
        "far": ratio(a - n, a),
        "matched_km": ratio(d, n),
        "cost_km": ratio(c, e),
    }
