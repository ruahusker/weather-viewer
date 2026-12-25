"""Preserve supported storm cores while adding satellite-driven initiation and decay.

Here radar is the tracked forecast at the valid hour. It can form new echoes
or become clear. The constraint never holds the observed launch scan fixed.
"""

from __future__ import annotations

import numpy as np

from .echo_domain import smoothstep


def preserve(
    radar: np.ndarray,
    blended: np.ndarray,
    confidence: np.ndarray,
    h: int,
    contrast: np.ndarray,
    *,
    rise: float,
    detail: float,
    start: float,
) -> np.ndarray:
    """Keep radar-predicted cores, with cloud evidence for breaks in weak echoes.

    No part of the forecast operates on a radar site ID or antenna radius.
    The satellite contrast comes from measured local temperature anomalies,
    motion and cooling. A continuous gain avoids plateaus at a fixed dBZ.
    """
    if (
        radar.shape != confidence.shape
        or radar.shape != blended.shape
        or contrast.shape != (len(radar),)
        or not 1 <= h <= 12
        or not 0 <= rise <= 1
        or not 0 <= detail <= 12
        or not 0 <= start < 20
        or not np.isfinite(contrast).all()
        or (np.abs(contrast) > 1).any()
    ):
        raise ValueError("Inconsistent radar and cloud fields")
    valid = np.isfinite(radar)
    r = np.where(valid, np.maximum(0, radar), 0)
    v = np.maximum(blended, 0)
    # Taper the influence of cloud texture to zero in clear air and at
    # strong cores. Large decreases are still possible in the radar model.
    shoulder = smoothstep(r / 12) * smoothstep((33 - r) / 12)
    signal = np.maximum(0, r + detail * contrast[:, None] * shoulder)
    lower = signal * smoothstep((signal - start) / (20 - start))
    upper = r + rise * np.maximum(0, v - r)
    combined = np.maximum(lower, np.minimum(v, upper))
    weight = np.where(valid, confidence, 0) * float(smoothstep((h - 1) / 3))
    result = v + (combined - v) * weight
    result[:, 1] = np.minimum(result[:, 0], result[:, 1])
    return np.around(np.where(result >= 5, result, -32), 2)


def anchor(
    radar: np.ndarray,
    blended: np.ndarray,
    confidence: np.ndarray,
    h: int,
    drop: float,
    rise: float,
    *,
    first: int = 1,
) -> np.ndarray:
    """Bound how far an independent estimate can shift a supported radar forecast.

    Retain the full satellite forecast wherever there is no radar history.
    Let the cloud forecast break up weak, diffuse returns in the interior.
    As the lead increases preserve strong predicted cores when the satellite
    signal fades and limit large intensifications unsupported by radar.
    """
    if (
        radar.shape != confidence.shape
        or radar.shape != blended.shape
        or not 1 <= h <= 12
        or not 0 <= drop <= 75
        or not 0 <= rise <= 75
        or not 0 <= first < 8
    ):
        raise ValueError("Incompatible storm constraints")
    r = np.where(np.isfinite(radar), np.maximum(0, radar), 0)
    trust = np.where(np.isfinite(radar), confidence, 0)
    x = np.maximum(blended, 0)
    strength = smoothstep((r - 6) / 14)
    # Both limits vanish at the range boundary. With no radar support
    # the complete weather and satellite prediction passes through unchanged.
    lower = strength * np.maximum(0, r - drop)
    bound = np.clip(x, lower, r + rise)
    amount = float(smoothstep((h - first) / 3))
    out = x + (bound - x) * (trust * amount)
    out[:, 1] = np.minimum(out[:, 1], out[:, 0])
    return np.around(np.where(out >= 5, out, -32), 2)
