"""Spatial calibration for the Pacific echo decoder, independent of the publisher.

Use only the four native exceedance forecasts and transported observations
available at launch. A broad area of cloud and an organized rain core can have
different relationships to their local surroundings. The two corrections are
fit together and nested, without introducing artificial texture or new cells.
"""

from __future__ import annotations

import cv2
import numpy as np

VERSION = "r38-contrast-1"
CHANNELS = 6


def features(raw: np.ndarray, evidence: np.ndarray) -> np.ndarray:
    """Location, organization and storm intensity at two physical scales."""
    if (
        raw.shape[-3] != 4
        or evidence.shape != raw.shape[:-3] + raw.shape[-2:]
        or evidence.dtype != np.int8
        or not np.isfinite(raw).all()
        or raw.min() < 0
        or raw.max() > 1
    ):
        raise ValueError("Invalid Pacific placement inputs")
    e = evidence.astype("f") / 40
    supported = raw / (raw + (1 - raw) * np.exp(-np.expand_dims(e, -3)))
    a, b, c, d = np.moveaxis(supported, -3, 0)
    signal = 5 * a + 15 * b + 15 * c + 10 * d
    height, width = signal.shape[-2:]

    def smooth(value: np.ndarray, n: int) -> np.ndarray:
        out = np.empty_like(value, dtype="f")
        for src, dest in zip(
            value.reshape(-1, height, width),
            out.reshape(-1, height, width),
            strict=True,
        ):
            cv2.blur(src, (n, n), dst=dest, borderType=cv2.BORDER_REPLICATE)
        return out

    def relative(n: int) -> np.ndarray:
        mean = smooth(signal, n)
        var = (smooth(signal * signal, n) - mean * mean).clip(0)
        # At least 1 dBZ of variation is needed for a full spatial cue.
        return ((signal - mean) / np.sqrt(1 + var)).clip(-3, 3)

    light, moderate, strong = np.moveaxis(raw[..., :3, :, :], -3, 0)
    rain = smooth(moderate, 33)
    weak = smooth(light, 33)
    heavy = smooth(strong, 33)
    wet = (rain * 2).clip(0, 2)
    # Conditional fractions. Floors suppress amplification over dry ocean.
    support = (rain / (0.05 + weak)).clip(0, 1)
    cores = (heavy / (0.03 + rain)).clip(0, 1)
    return np.stack(
        [e, relative(9), relative(33), wet, 2 * support, 4 * cores], axis=-3
    ).astype("f")


def coefficients(weights: tuple) -> np.ndarray:
    w = np.asarray(weights, dtype="f")
    if (
        w.shape not in ((2, CHANNELS), (4, CHANNELS + 1), (4, CHANNELS + 2))
        or not np.isfinite(w).all()
        or np.abs(w).max() > 3
    ):
        raise ValueError("Invalid spatial calibration")
    if len(w) == 4 and ((w[:, CHANNELS:] < 0).any() or (w[:, CHANNELS] > 1).any()):
        raise ValueError("Invalid spatial partition")
    return w


def allocate(raw: np.ndarray, evidence: np.ndarray, weights: tuple) -> np.ndarray:
    """Adjust local event odds with frozen data-fit weights, preserving order."""
    w = coefficients(weights)
    f = features(raw, evidence)
    offset = np.einsum("...cyx,kc->...kyx", f, w[:, :CHANNELS], optimize=False)
    if len(w) == 4:
        from scipy.special import ndtr

        # Use a spatial quantile for the boundary and embedded peaks. The
        # intermediate events can keep their independently calibrated odds.
        rank = ndtr(f[..., 2:3, :, :]).clip(1e-5, 1 - 1e-5)
        frac = w[:, CHANNELS, None, None]
        offset = (1 - frac) * offset + frac * np.log(rank / (1 - rank))
    else:
        offset = offset.repeat(2, axis=-3)
    factor = np.exp(-offset.clip(-6, 6))
    p = raw / (raw + (1 - raw) * factor)
    if w.shape[1] == CHANNELS + 2:
        # A peak in weak cloud should not outrank a real rain band simply
        # because it stands out on a quiet day. Suppress local minima with
        # a one-sided factor bounded by unity before nesting the events.
        p *= rank ** w[:, CHANNELS + 1, None, None]
    return np.minimum.accumulate(p, axis=-3).astype("f")
