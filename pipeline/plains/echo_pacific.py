"""Offline test of the western sampling boundary for simulated reflectivity.

Retain the normal cloud-motion trajectories. Extend the *input* grid using
more pixels from the same two GOES-19 C13/C09 full-disk scans. Neither the
published footprint nor the verified continental forecast is changed here.
"""

from __future__ import annotations

import numpy as np

from . import echo_environment as env
from . import extended_grid as grid
from .sensors import PAD

# 18 cells per 20-minute step, for at most 36 steps, plus the cloud filters.
# The published grid is already surrounded by PAD cells. Keep the additional
# width divisible by four to align the optical-flow and trajectory lattices.
WEST = 720
EXTRA = WEST - PAD
OVERLAP = 160
HEIGHT = grid.HEIGHT + 2 * PAD


def strip_coordinates() -> tuple[np.ndarray, np.ndarray]:
    """Centers for the new strip only, in the existing native cell coordinates."""
    x = grid.LEFT + grid.SPACING * (np.arange(-WEST, -PAD) + 0.5)
    y = grid.TOP - grid.SPACING * (np.arange(-PAD, grid.HEIGHT + PAD) + 0.5)
    return grid.transform(True).transform(*np.meshgrid(x, y))


def sample(
    original: np.ndarray,
    points: np.ndarray,
    supplemental: np.ndarray,
) -> np.ndarray:
    """Fill the unmeasured fraction of a western upstream sample.

    The original features are already tapered to zero at the satellite edge.
    Add only the missing fraction. Do not reinterpret absent measurements as
    zero-temperature clouds or borrow features from another part of the map.
    """
    if (
        points.shape != (len(original), 2)
        or original.shape != (len(points), env.SKY)
        or supplemental.shape != (HEIGHT, EXTRA + OVERLAP, env.SKY)
        or not np.isfinite(points).all()
        or not np.isfinite(original).all()
    ):
        raise ValueError("Invalid Pacific cloud sample")
    # The original 36-cell taper is defined by Clouds. Keep the contribution
    # continuous even if some measurements are missing within that taper.
    x = points[:, 0]
    use = (x < 36) & (original[:, -1] < 1) & (x > -EXTRA - 1)
    if not np.any(use):
        return original
    translated = points[use].astype("f", copy=True)
    translated[:, 0] += EXTRA
    added = env.sample(supplemental, translated)
    if not np.isfinite(added).all():
        raise ValueError("Non-finite extra Pacific cell")
    end = np.clip((36 - x[use]) / 6, 0, 1)
    gain = (1 - original[use, -1]).clip(0, 1) * end * end * (3 - 2 * end)
    updated = original.copy()
    updated[use] += gain[:, None] * added
    return updated


class Pacific:
    """Build a western supplement from identical, time-matched scan pairs."""

    def __init__(self, strip: np.ndarray, normal: np.ndarray) -> None:
        if (
            strip.shape != (2, 2, HEIGHT, EXTRA)
            or normal.shape != (2, 2, HEIGHT, grid.WIDTH + 2 * PAD)
            or np.isinf(strip).any()
        ):
            raise ValueError("Incorrect Pacific strip geometry")
        # Reuse the measured overlap for gradients and motion. No extrapolated
        # or fabricated pixels are introduced at the old sector boundary.
        pair = np.concatenate((strip, normal[..., :OVERLAP]), axis=3)
        self.fields = env.Clouds(*pair, minutes=20).fields

    def upstream(self, current: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Read targets in the original frame's padded upstream coordinates."""
        return sample(current, points, self.fields)
