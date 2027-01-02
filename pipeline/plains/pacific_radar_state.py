"""Prepare a causal regional radar state for the 24 km water evolution test.

Pool calibrated reflectivity categories and a separate confidence over each
cell. A radar that didn't report has zero confidence. Distance and age affect
the weight of an observation, never its reported intensity. Neighboring
antennas share the same pixels without changing any storm's azimuth.
"""

from __future__ import annotations

import math

import numpy as np

from . import pacific_imagery as geo
from . import pacific_transport as tr

VERSION = "r38-radar-state-1"
LEVELS = (5, 20, 35, 45)
STRIDE = 8
SHAPE = (geo.HEIGHT // STRIDE, geo.WIDTH // STRIDE)
N = len(LEVELS) + 1


def accumulate(
    z: np.ndarray, y0: int, x0: int, age: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return flat cell indices and confidence-weighted intensity fractions."""
    h, w = z.shape
    if (
        h != w
        or not 0 <= age <= 1200
        or y0 < 0
        or x0 < 0
        or y0 + h > geo.HEIGHT
        or x0 + w > geo.WIDTH
    ):
        raise ValueError("Bad launch coverage")
    yy, xx = np.indices(z.shape)
    radius = np.hypot(yy - h // 2, xx - w // 2) * geo.STEP / 1000
    use = (z > -100) & (radius < 186)
    # A broad raised cosine reduces influence near and far from the antenna.
    r = radius[use]
    central = np.sin(np.minimum(r / 24, 1) * np.pi / 2) ** 2
    taper = np.cos(np.maximum(0, (r - 96) / 90) * np.pi / 2) ** 2
    confidence = central * taper * math.exp(-age / 1800)
    idx = ((yy[use] + y0) // STRIDE) * SHAPE[1] + (xx[use] + x0) // STRIDE
    obs = z[use]
    return idx, np.stack([confidence] + [confidence * (obs >= k) for k in LEVELS])


def state(radar: tr.LaunchRadar, issue: int) -> np.ndarray:
    """Analyze the current and preceding scans independently, in that order."""
    radar.validate(issue)
    out = np.zeros((2, N, *SHAPE), "f")
    for j, h in enumerate((1, 0)):
        n = int(np.prod(SHAPE))
        totals = np.zeros((N, n))
        for site, (y, x) in enumerate(radar.positions):
            second = radar.seconds[h, site]
            if not second:
                continue
            age = (issue + h - 1) * 3600 - second
            idx, measured = accumulate(
                radar.frames[h, site], int(y) - geo.NORTH, int(x) - geo.WEST, age
            )
            for k, values in enumerate(measured):
                totals[k] += np.bincount(idx, weights=values, minlength=n)
        # A cell with partial scan support gets just that fraction of the
        # analysis increment. Saturate overlapping coverage at one cell.
        out[j, 0] = np.minimum(totals[0] / STRIDE**2, 1).reshape(SHAPE)
        out[j, 1:] = (totals[1:] / totals[0].clip(1e-8)).reshape(N - 1, *SHAPE)
    return out.reshape(-1, *SHAPE)
