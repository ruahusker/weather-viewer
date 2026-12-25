"""Track measured storm bands while FART predicts their changes in intensity.

The neural forecast accounts for recent radar evolution and the surrounding
weather. The trajectory provides a local reference for that prediction. Distinct
weights for the mean and the within-band differences allow organised bands
to retain small gaps and cores while the neural estimate adjusts the envelope.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np

from .storm_detail import Recipe, transport
from .storm_features import ECHO_KEYS, STORM_LEADS

METHOD = "bounded-advection-v2"


@dataclass(frozen=True)
class Tracked:
    """Weight of a tracked radar sample and its local background by lead hour."""

    mean: tuple[float, ...]
    fine: tuple[float, ...]
    growth: float
    window: int = 3

    def __post_init__(self) -> None:
        if (
            type(self.window) is not int
            or self.window not in (3, 5)
            or not 0 <= self.growth <= 1
            or len(self.mean) != len(STORM_LEADS)
            or len(self.fine) != len(STORM_LEADS)
            or any(
                not 0 <= a < b <= 1 for a, b in zip(self.mean, self.fine, strict=True)
            )
            or any(
                new > old
                for curve in (self.mean, self.fine)
                for old, new in itertools.pairwise(curve)
            )
        ):
            raise ValueError("Invalid radar tracking settings")

    def record(self) -> dict:
        return {"method": METHOD, **asdict(self)}

    @classmethod
    def load(cls, detail: dict) -> Tracked:
        if detail.get("method") != METHOD or set(detail) != {
            "method",
            "mean",
            "fine",
            "growth",
            "window",
        }:
            raise ValueError("Unknown echo tracking method")
        return cls(
            tuple(map(float, detail["mean"])),
            tuple(map(float, detail["fine"])),
            float(detail["growth"]),
            detail["window"],
        )

    def apply(
        self,
        y: np.ndarray,
        x: np.ndarray,
        delta: np.ndarray,
        h: int,
        initial: np.ndarray,
        motion: np.ndarray,
        field: np.ndarray,
    ) -> np.ndarray:
        sampled, local = transport(y, x, delta, h, initial, motion, self.window)
        return self.blend(field, sampled, local, h)

    def blend(
        self, field: np.ndarray, sampled: np.ndarray, local: np.ndarray, h: int
    ) -> np.ndarray:
        """Anchor organised echoes and let new ones form away from existing bands."""
        if (
            h not in STORM_LEADS
            or field.ndim != 2
            or field.shape[1] != len(ECHO_KEYS)
            or sampled.shape != field.shape
            or local.shape != field.shape
        ):
            raise ValueError("Inconsistent tracked fields")
        out = field.copy()
        a, b = self.mean[h - 1], self.fine[h - 1]
        for k in range(len(ECHO_KEYS)):
            ok = (
                np.isfinite(field[:, k])
                & np.isfinite(sampled[:, k])
                & np.isfinite(local[:, k])
            )
            target = np.maximum(field[ok, k], 0)
            source = sampled[ok, k]
            background = local[ok, k]
            # Use a single observed trajectory, without iterative interpolation
            # or flattening individual cores into the mean of nearby returns.
            signal = a * (background - target) + b * (source - background)
            # If the incoming air is clear, a concentrated new echo must be
            # possible even at the first lead. Avoid enhancing small differences
            # at an existing edge or expanding the radar footprint.
            support = (1 - np.maximum(background, source) / 10).clip(0, 1)
            formation = ((target - 10) / 15).clip(0, 1)
            result = target + signal * (1 - self.growth * support * formation)
            result = np.clip(result, 0, np.minimum(75, np.maximum(source, target)))
            out[ok, k] = np.where(result >= 5, result, -32)
        both = np.isfinite(out[:, :2]).all(1)
        out[both, 1] = np.minimum(out[both, 1], out[both, 0])
        np.rint(out * 100, out=out)
        return out / 100


def restore(detail: dict) -> Tracked | Recipe:
    """Read the explicitly chosen version without changing earlier releases."""
    if detail.get("method") == METHOD:
        return Tracked.load(detail)
    return Recipe.load(detail)
