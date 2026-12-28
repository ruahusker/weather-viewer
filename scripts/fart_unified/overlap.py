"""Control wet coverage on overlapping 99 km squares without block boundaries.

Solve continuous local dBZ offsets for a set of overlapping targets on the
forecast grid. A logistic transform preserves all 5 and 35 dBZ decisions.
Never pass radar availability or verifying observations to these routines.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.special import expit

from scripts.fart_storm.render import smooth

WIDTH = 33
SLOPE = 7.5
SOFT = 1.2
ITERATIONS = 4
RULES = {
    "location": (0.0, 3.5),
    "light": (0.12, 3.5),
    "quarter": (0.25, 3.5),
    "strong": (0.40, 3.5),
    "amount": (0.12, 0.0),
    "gentle": (0.12, 1.5),
}


def total(x: np.ndarray) -> np.ndarray:
    """Zero padding keeps the other side of the map out of coastal counts."""
    if x.ndim != 3 or x.shape[1:] != (128, 128) or not 0 < len(x) <= 512:
        raise ValueError("Expect single-hour batches")
    return np.stack(
        [
            cv2.boxFilter(
                v,
                cv2.CV_32F,
                (WIDTH, WIDTH),
                normalize=False,
                borderType=cv2.BORDER_CONSTANT,
            )
            for v in x.astype("f", copy=False)
        ]
    )


def odds(x: np.ndarray) -> np.ndarray:
    p = x.clip(0.0001, 0.9999)
    return np.log(p) - np.log1p(-p)


def fraction(local: np.ndarray, q: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Spread the fitted 96 km head residual over moving 99 km regions."""
    if (
        q.shape != (len(local), 4, 4)
        or valid.shape != local.shape
        or valid.dtype != bool
    ):
        raise ValueError("Different supports")

    def sums(z: np.ndarray) -> np.ndarray:
        return z.reshape(-1, 4, 32, 4, 32).sum((2, 4), dtype="f")

    def enlarge(z: np.ndarray) -> np.ndarray:
        return np.stack(
            [cv2.resize(a, (128, 128), interpolation=cv2.INTER_LINEAR) for a in z]
        )

    weight = sums(valid)
    old = sums(local * valid) / weight.clip(min=1)
    diff = (odds(q.astype("f")) - odds(old)).clip(-1.0, 1.0)
    residual = enlarge(diff * weight) / enlarge(weight).clip(min=1.0)
    prior = total(local * valid) / total(valid).clip(min=1.0)
    return expit(odds(prior) + residual)


def adjust(
    x: np.ndarray,
    valid: np.ndarray,
    lead: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    key: str,
) -> np.ndarray:
    if (
        key not in RULES
        or valid.shape != x.shape
        or x.shape != p.shape
        or lead.shape != (len(x),)
        or valid.dtype != bool
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or not np.all((q >= 0) & (q <= 1))
        or not np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Bad coverage input")
    amount, rank = RULES[key]
    time = smooth((lead.astype("f") - 15) / 6)[:, None, None]
    mobile = valid & (x >= 5) & (x < 35) & (time > 0)
    avail = total(mobile)
    area = total(valid)
    n = total(valid & (x >= 20))
    target = fraction(p, q, valid)
    population = target * area * smooth((target - 0.055) / 0.095)
    # Limit intensity correction where the forecast offers few admissible
    # cells. The realized hard counts are checked separately in evaluation.
    delta = amount * time * (population - n)
    delta = delta.clip(-total(mobile & (x >= 20)), total(mobile & (x < 20)))
    logit = odds(p.astype("f"))
    local = logit - total(logit * valid) / area.clip(min=1.0)
    score = SLOPE * odds((x - 5.0) / 30.0)
    corrected = score + time * rank * local.clip(-1.5, 1.5)
    initial = expit(score / SOFT)
    for _ in range(ITERATIONS):
        v = expit(corrected / SOFT)
        change = total(mobile * (v - initial))
        gradient = total(mobile * v * (1.0 - v)) / SOFT
        offset = (delta - change) / (gradient + 0.0025 * avail + 0.25)
        corrected += 0.65 * offset.clip(-2.0, 2.0)
    final = score + (corrected - score).clip(-5.0, 5.0)
    dbz = (5.0 + 30.0 * expit(final / SLOPE)).clip(5.0, 34.9999)
    new = np.where(mobile & (np.abs(final - score) > 1.0e-5), dbz, x).astype("f")
    if (
        not np.isfinite(new).all()
        or not np.array_equal(new >= 5, x >= 5)
        or not np.array_equal(new >= 35, x >= 35)
        or not np.array_equal(new[~mobile], x[~mobile])
    ):
        raise ValueError("Protected field changed")
    return new
