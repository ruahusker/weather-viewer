"""Integrate observed radar events over the real 6 km footprints for fitting only.

All outputs are unnormalized area fractions. Their respective denominators
exclude missing data. A prior scan is a training label, never an input.
"""

from __future__ import annotations

import cv2
import numpy as np

from scripts.fart_storm import signals, weather

NAMES = (
    "covered",
    "weak_or_more",
    "wet",
    "core",
    "excess",
    "fixed_clear",
    "fixed_weak",
    "fixed_wet",
    "fixed_start",
    "fixed_grow",
    "fixed_keep",
    "flow_clear",
    "flow_weak",
    "flow_wet",
    "flow_start",
    "flow_grow",
    "flow_keep",
)
Y, X = np.indices((128, 128), dtype="f")
KERNEL = np.array([0.25, 0.5, 0.25], "f")


def footprints(a: np.ndarray, at: tuple[int, int]) -> np.ndarray:
    """Exact overlap of aligned 3 km pixels with each 6 km square."""
    if a.shape[:2] != (128, 128):
        raise ValueError("Wrong measurement shape")
    area = cv2.sepFilter2D(
        a.astype("f"), -1, KERNEL, KERNEL, borderType=cv2.BORDER_CONSTANT
    )
    return area[weather.lattice(at)]


def coarse_positions(at: tuple[int, int]) -> np.ndarray:
    # Center of native cell 0 on the fine tile lies at index 0 or index 1.
    # Keep float32 even when the origin came from an int64 NumPy archive.
    r, c = map(int, at)
    return np.stack(((X - (1 - c % 2)) * 0.5, (Y - (1 - r % 2)) * 0.5), axis=-1)


def contributions(
    a: np.ndarray, b: np.ndarray, motion: np.ndarray, at: tuple[int, int]
) -> tuple:
    """Disjoint clear, weak, and active prior state crossed with current wetness."""
    valid = np.isfinite(a)
    classes = np.stack((a < 5, (a >= 5) & (a < 20), a >= 20), -1) * valid[..., None]
    delta = cv2.remap(
        motion,
        coarse_positions(at),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    origin = np.stack((X, Y), axis=-1) - 2 * delta
    advected = signals.remap(classes, origin)
    entries = []
    for weights in (classes, advected):
        eligible = weights * np.isfinite(b)[..., None]
        entries.append(
            np.concatenate((eligible, eligible * (b >= 20)[..., None]), axis=-1)
        )
    return tuple(entries)


def make(y: np.ndarray, flow: np.ndarray, at: tuple[int, int]) -> np.ndarray:
    if (
        y.shape != (3, 128, 128)
        or flow.shape != (3, 64, 64, 2)
        or not np.isfinite(flow).all()
        or np.isinf(y).any()
    ):
        raise ValueError("Invalid triplet")
    out = np.zeros((3, 64, 64, len(NAMES)), dtype="f")
    for k, a in enumerate(y):
        ok = np.isfinite(a)
        wet = ok & (a >= 20.0)
        excess = np.where(wet, np.clip((a - 20.0) / 25, 0.0, 1.0), 0.0)
        events = np.stack((ok, ok & (a >= 5), wet, ok & (a >= 35), excess), axis=-1)
        if k:
            here, along = contributions(y[k - 1], a, flow[k], at)
            events = np.concatenate((events, here, along), axis=-1)
        out[k, ..., : events.shape[-1]] = footprints(events, at)
    if not np.isfinite(out).all() or out.min() < 0 or out.max() > 1:
        raise ValueError("Invalid event fractions")
    return out
