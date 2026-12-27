"""Reconstruct a balloon-like profile between forecast standard levels.

The layer interpolator learns deviations from log-pressure interpolation.
Its constraints keep the surface and every mandatory level unchanged. All
arithmetic for the operational map and point profile is shared NumPy code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from .products import LEVELS

PRESSURES = np.r_[1000:699:-25, 650:199:-50].astype(np.float32)
MANDATORY = np.array([int(np.flatnonzero(PRESSURES == p)[0]) for p in LEVELS])
MIDDLE = np.setdiff1d(np.arange(len(PRESSURES)), MANDATORY)
ABOVE = np.searchsorted(-np.array(LEVELS), -PRESSURES)
LOWER = np.maximum(ABOVE - 1, 0)
SCALES = np.array([2.0, 3.0, 5.0, 5.0], np.float32)
RD = 287.05
GRAVITY = 9.80665


def station_pressure(t: np.ndarray, d: np.ndarray, mslp: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """Estimate station pressure (hPa) from surface °C, sea-level hPa and local USGS height."""
    vap = 6.112 * np.exp(17.67 * d / (d + 243.5))
    mean_tv = (273.15 + t + heights * 0.00325) / (1 - 0.378 * vap / mslp)
    return mslp * np.exp(-GRAVITY * heights / (RD * mean_tv))


def surface_anchor(field: np.ndarray, heights: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Reconcile the surface estimate with the forecast pressure-level heights."""
    t, d = ((field[:, i] - 32) / 1.8 for i in (0, 1))
    pressure = station_pressure(t, d, 1000 + field[:, 6], heights)
    ground = np.column_stack((pressure, t, d, field[:, 2:4] / 1.150779448, heights)).astype(np.float32)
    limit_pressure(ground, upper)
    return ground


def limit_pressure(ground: np.ndarray, upper: np.ndarray) -> None:
    """Align the pressure mask and ground anchor after a change in layer heights."""
    pressure, heights = ground[:, 0], ground[:, 5]
    # Keep the inferred station pressure on the correct side of every
    # pressure surface, including where 925 or 850 mb intersects terrain.
    for j, mb in enumerate(LEVELS[:3]):
        pressure = np.where(
            upper[:, j, 4] <= heights, np.minimum(pressure, mb), np.maximum(pressure, mb + 0.01)
        )
    ground[:, 0] = pressure


def predictors(
    ground: np.ndarray, upper: np.ndarray, valid: np.ndarray, *,
    original_dew500: np.ndarray | None = None,
) -> np.ndarray:
    """Time, location-independent parcel state and the eight learned anchors."""
    angle = valid * (2 * np.pi / (24 * 365.2425))
    day = np.clip(np.cos((valid % 24 + 2) * np.pi / 12) / np.cos(np.pi / 6), -1, 1)
    z = ground[:, 5]
    above = np.asarray(LEVELS)[None] < ground[:, :1]
    # The high-level dewpoint can be missing in the measured archive.
    # Supply a consistent dry value and an explicit availability flag.
    levels = np.where(above[..., None], upper, ground[:, None, 1:])
    if original_dew500 is not None:
        # Keep the learned residuals for every variable on their trained
        # inputs. The post-calibration adjustment enters log-pressure
        # interpolation only, between the 700 and 400 hPa moisture anchors.
        k = LEVELS.index(500)
        if original_dew500.shape != (len(ground),):
            raise ValueError("Unmatched 500 hPa anchor")
        np.copyto(levels[:, k, 1], original_dew500, where=above[:, k])
    valid_dew = np.isfinite(levels[..., 1])
    levels[..., 1] = np.where(valid_dew, levels[..., 0] - levels[..., 1], 18.0)
    height = (levels[..., 4] - z[:, None]) * 0.001
    lapse = ((ground[:, 1:2] - levels[..., 0]) / np.maximum(height, 0.25)).clip(-22, 15)
    return np.column_stack(
        (
            ground,
            np.sin(angle),
            np.cos(angle),
            day,
            ground[:, 1] - ground[:, 2],
            np.hypot(ground[:, 3], ground[:, 4]),
            levels.reshape(len(levels), -1),
            valid_dew,
            above,
            lapse[:, :4],
        )
    ).astype(np.float32)


def linear(ground: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log-pressure interpolation with locally shrinking limits at the terrain."""
    surface = ground[:, :1]
    aloft = upper[:, ABOVE]
    low_p = np.minimum(surface, np.array((1100, *LEVELS), np.float32)[ABOVE])
    high_p = np.array(LEVELS, np.float32)[ABOVE]
    lower = np.where((low_p == surface)[..., None], ground[:, None, 1:], upper[:, LOWER])
    ratio = np.log(low_p / PRESSURES) / np.maximum(np.log(low_p / high_p), 0.00001)
    f = ratio.clip(0, 1)
    state = lower + f[..., None] * (aloft - lower)
    state[:, MANDATORY] = upper
    state[PRESSURES >= surface] = np.nan
    return state, 4 * f[:, MIDDLE] * (1 - f[:, MIDDLE])


def _block_profile(
    ground: np.ndarray, upper: np.ndarray, correction: np.ndarray
) -> np.ndarray:
    """Interpolate a map block in pressure order, keeping adjacent cells contiguous.

    This evaluates the same log-pressure ramp as linear(). The parcel
    integrators read one level at a time. Avoid expanding both bounding
    profiles to all 23 levels and calculating corrections for the anchors.
    """
    state = np.empty((len(PRESSURES), 5, len(ground)), dtype=np.float32)
    state[MANDATORY] = upper.transpose(1, 2, 0)
    surface, local = ground[:, 0], ground[:, 1:].T
    bottom = (1100, *LEVELS)
    for i, j in enumerate(MIDDLE):
        k = ABOVE[j]
        high = state[MANDATORY[k]]
        low_p = np.minimum(surface, np.float32(bottom[k]))
        low = np.where(low_p == surface, local, state[MANDATORY[LOWER[j]]])
        span = np.maximum(np.log(low_p / np.float32(LEVELS[k])), 0.00001)
        f = (np.log(low_p / PRESSURES[j]) / span).clip(0, 1)
        state[j] = low + f * (high - low)
        state[j, :4] += correction[:, i].T * (4 * f * (1 - f))
    state[:, 1] = np.minimum(state[:, 1], state[:, 0])
    result = state.transpose(2, 0, 1)
    result[surface[:, None] <= PRESSURES] = np.nan
    return result


@dataclass
class Interpolator:
    """Compact network portable to API workers with no ML runtime."""

    center: np.ndarray
    scale: np.ndarray
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    w3: np.ndarray
    b3: np.ndarray
    mix: np.ndarray
    cutoff: int

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.savez(out, **vars(self))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Interpolator:
        with np.load(path, allow_pickle=False) as src:
            fields = dict(src)
        if not all(np.isfinite(v).all() for v in fields.values()):
            raise ValueError("Non-finite vertical interpolation coefficients")
        fields["cutoff"] = int(fields["cutoff"])
        result = cls(**fields)
        if (
            np.any(result.scale <= 0)
            or result.mix.shape != (len(MIDDLE), 4)
            or np.any(result.mix < 0)
            or np.any(result.mix > 1)
        ):
            raise ValueError("Invalid coefficient range")
        return result

    def estimate(self, x: np.ndarray) -> np.ndarray:
        v = ((x - self.center) / self.scale).clip(-6, 6)
        a = v @ self.w1 + self.b1
        b = (a * expit(a)) @ self.w2 + self.b2
        u = (b * expit(b)) @ self.w3 + self.b3
        return u.reshape(-1, len(MIDDLE), 4).clip(-4, 4) * SCALES * self.mix

    def profile(
        self, ground: np.ndarray, upper: np.ndarray, valid: np.ndarray, *,
        original_dew500: np.ndarray | None = None,
    ) -> np.ndarray:
        y = self.estimate(predictors(ground, upper, valid, original_dew500=original_dew500))
        if len(ground) >= 512 and ground.dtype == upper.dtype == y.dtype == np.float32:
            return _block_profile(ground, upper, y)
        baseline, ramp = linear(ground, upper)
        baseline[:, MIDDLE, :4] += y * ramp[..., None]
        baseline[..., 1] = np.minimum(baseline[..., 1], baseline[..., 0])
        return baseline
