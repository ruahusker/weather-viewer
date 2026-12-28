"""Private local coverage and bounded-distance pressure-wind placement.

Only r29a and the same-launch gentle alternative and pressure winds are read.
Keep the proposed wet-count adjustment separate from the conservative
movement. Require complete sampled neighborhoods even at the edge of a site.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit

from scripts.fart_unified import lagged, transport, wind_archive

COUNT_WIDTH = 33
HISTORY_WIDTH = 11
RADIUS = 11
PASSES = 2
START = 36
GAIN = 0.25
FREE = 0.002
LIMIT = 3.0
SOFT = 1.2
KEYS = ("count", "still", "wind", "recent", "rank")
RANKERS = ("still", "wind", "recent")
# A match consults preferences out to two radii. Subsequent rounds also
# consult whether the competing endpoints were used in earlier rounds.
HALO = 2 * RADIUS * PASSES


def sums(field: np.ndarray, width: int) -> np.ndarray:
    return cv2.boxFilter(
        field.astype("f", copy=False),
        cv2.CV_32F,
        (width, width),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )


def limit(base: np.ndarray, gentle: np.ndarray, mask: np.ndarray, h: int) -> np.ndarray:
    """Damp strong local increases without a sharp change at the target."""
    if (
        mask.ndim != 2
        or base.shape != mask.shape
        or gentle.shape != mask.shape
        or base.dtype != np.float32
        or gentle.dtype != np.float32
        or mask.dtype != bool
        or not (13 <= h <= 60)
        or not np.isfinite(base).all()
        or not np.isfinite(gentle).all()
        or np.any(
            (gentle != base) & ((base >= 35) | (gentle >= 35) | ~mask | (h <= 15))
        )
    ):
        raise ValueError("Invalid parent maps")
    mobile = mask & (base < 20) & (gentle > base) & (gentle > 5) & (gentle < 35)
    if h <= 15 or not np.any(mobile & (gentle >= 20)):
        return gentle.copy()
    added = (gentle >= 20).astype("f") - (base >= 20).astype("f")
    excess = np.maximum(
        0, sums(added * mask, COUNT_WIDTH) - FREE * sums(mask, COUNT_WIDTH)
    )
    target = -GAIN * excess
    avail = sums(mobile, COUNT_WIDTH)
    allowed = np.where(mobile, np.minimum(LIMIT, gentle - np.maximum(5.0, base)), 0.0)
    offset = np.zeros_like(gentle)
    initial = expit((gentle - 20.0) / SOFT)
    for _ in range(3):
        probability = expit((gentle + offset - 20.0) / SOFT)
        fraction = sums(mobile * (probability - initial), COUNT_WIDTH)
        slope = sums(mobile * probability * (1.0 - probability) / SOFT, COUNT_WIDTH)
        change = (target - fraction) / (slope + 0.0025 * avail + 0.25)
        offset = np.clip(offset + 0.65 * change.clip(-2.0, 2.0), -allowed, 0.0)
    out = np.maximum(gentle + offset, np.minimum(gentle, np.maximum(base, 5.0))).astype(
        "f"
    )
    if (
        not np.array_equal(out >= 5, gentle >= 5)
        or np.any(out > gentle)
        or np.any((out != gentle) & ~mobile)
        or np.any(gentle - out > LIMIT + 1e-5)
    ):
        raise ValueError("Expansion guard changed a protected value")
    return out


def history(prior: np.ndarray, mask: np.ndarray, v: np.ndarray, m: np.ndarray) -> tuple:
    """Use one common upwind footprint for all ranks, without edge imputation."""
    if (
        prior.shape != (2, 128, 128)
        or prior.dtype != np.uint8
        or mask.shape != (128, 128)
        or mask.dtype != bool
        or np.any((prior != lagged.UNKNOWN) != mask[None])
    ):
        raise ValueError("Need two earlier forecasts on matching geography")
    speed, valid = wind_archive.expand(v, m)
    tracks = transport.departure(speed, valid)
    z = np.stack([mask, mask & (prior[0] >= 80), mask & (prior[1] >= 80)], -1)
    count = sums(z, HISTORY_WIDTH)
    one, two = [
        cv2.remap(count, p, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        for p in tracks
    ]
    n = HISTORY_WIDTH**2
    ok = mask & (prior[0] >= 80)
    for field in (count, one, two):
        ok &= field[..., 0] == n
    # Chronological frames are t-2 and t-1. Back trajectories are t-1 and t-2.
    rates = {
        "still": (count[..., 1] + 2 * count[..., 2]) / (3 * n),
        "wind": two[..., 1] / n,
        "recent": (two[..., 1] + 2 * one[..., 2]) / (3 * n),
    }
    return ok, {k: np.where(ok, a, 0.0).astype("f") for k, a in rates.items()}


def matching(wet: np.ndarray, dry: np.ndarray, score: np.ndarray) -> tuple:
    """Disjoint mutually preferred links. Distance is in 3 km grid cells."""
    if (
        score.ndim != 2
        or wet.shape != score.shape
        or dry.shape != score.shape
        or wet.dtype != bool
        or dry.dtype != bool
        or np.any(wet & dry)
        or not np.isfinite(score).all()
    ):
        raise ValueError("Disjoint source and destination masks required")
    a, b = np.argwhere(wet), np.argwhere(dry)
    empty = np.empty(0, dtype=np.intp)
    if not len(a) or not len(b):
        return empty, empty
    links = cKDTree(a).sparse_distance_matrix(cKDTree(b), RADIUS, output_type="ndarray")
    i, j = links["i"], links["j"]
    x, y = np.flatnonzero(wet), np.flatnonzero(dry)
    gain = score.ravel()[y[j]] - score.ravel()[x[i]]
    valid = gain > 0
    priority = gain[valid] / (1 + links["v"][valid])
    i, j = i[valid], j[valid]
    # The row-major ordering used for ties is translation invariant.
    order = np.lexsort((j, i, -priority))
    i, j = i[order], j[order]
    use = np.zeros(len(i), bool)
    accepted = np.zeros(len(i), bool)
    for _ in range(PASSES):
        if not len(i):
            break
        candidates = np.flatnonzero(~use)
        if not len(candidates):
            break
        prefer_i = np.full(len(x), len(i), np.intp)
        prefer_j = np.full(len(y), len(i), np.intp)
        np.minimum.at(prefer_i, i[candidates], candidates)
        np.minimum.at(prefer_j, j[candidates], candidates)
        mutual = candidates[
            (prefer_i[i[candidates]] == candidates)
            & (prefer_j[j[candidates]] == candidates)
        ]
        # Each pass reserves the two endpoints, even if their swapped values
        # could form another improving pair later.
        if not len(mutual):
            break
        accepted[mutual] = True
        used_i = np.zeros(len(x), bool)
        used_j = np.zeros(len(y), bool)
        used_i[i[mutual]] = True
        used_j[j[mutual]] = True
        use |= used_i[i] | used_j[j]
    if not len(i):
        return empty, empty
    return x[i[accepted]], y[j[accepted]]


def exchange(x: np.ndarray, ok: np.ndarray, rate: np.ndarray) -> tuple:
    if (
        x.ndim != 2
        or ok.shape != x.shape
        or rate.shape != x.shape
        or x.dtype != np.float32
        or ok.dtype != bool
        or not np.isfinite(x).all()
        or not np.all((rate >= 0) & (rate <= 1))
    ):
        raise ValueError("Invalid steering probabilities")
    eligible = ok & (x >= 5) & (x < 35)
    wet = eligible & (x >= 20)
    dry = eligible & (x < 20)
    a, b = matching(wet, dry, rate + (x - 5.0) / 30.0)
    out = x.copy()
    out.flat[a] = x.ravel()[b]
    out.flat[b] = x.ravel()[a]
    rows, cols = np.divmod(a, x.shape[1])
    r, c = np.divmod(b, x.shape[1])
    d2 = (r - rows) ** 2 + (c - cols) ** 2
    if (
        np.any(d2 > RADIUS**2)
        or np.any(d2 == 0)
        or len(np.unique(a)) != len(a)
        or len(np.unique(b)) != len(b)
        or np.any((out != x) & ~eligible)
        or np.count_nonzero(out >= 20) != np.count_nonzero(x >= 20)
    ):
        raise ValueError("Moved too far or changed the budget")
    return out, np.array(
        [eligible.sum(), wet.sum(), len(a), np.sqrt(d2).sum(), d2.sum()], dtype="d"
    )
