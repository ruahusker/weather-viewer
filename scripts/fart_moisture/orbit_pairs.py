"""Match hourly ATMS and FART estimates to the next three balloon flights."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.observations import LEVELS
from pipeline.plains.products import rh
from pipeline.plains.records import upper_history
from scripts.fart_moisture.microwave_pairs import Sample, column, time_location
from scripts.fart_moisture.orbit_projection import Air, above
from scripts.fart_moisture.orbit_swaths import METHODS

LAYERS = (500, 700)


def humidity(profile: np.ndarray, k: int) -> np.ndarray:
    return rh(profile[..., k, 0], profile[..., k, 1]) * 0.01


def measured(profile: np.ndarray, z: np.ndarray, k: int) -> np.ndarray:
    """Balloon humidity needs a measured temperature, dew point and height."""
    level = profile[..., k, :]
    return (level[..., 4] > z) & np.isfinite(level[..., [0, 1, 4]]).all(-1)


def limited_dewpoint(
    t: np.ndarray,
    d: np.ndarray,
    desired: np.ndarray,
    eligible: np.ndarray,
    limit: float = 6.0,
) -> np.ndarray:
    """Invert water-relative saturation with the same constants used by FART."""
    if (
        not 0 < limit <= 10
        or not np.isfinite(desired[eligible]).all()
        or np.any(eligible & ((desired < 0) | (desired > 1)))
        or not np.isfinite(t).all()
        or not np.isfinite(d).all()
    ):
        raise ValueError("Invalid humidity or temperature")
    ratio = np.log(np.clip(desired, 0.002, 1)) / 17.625 + t / (243.04 + t)
    lifted = 243.04 * ratio / (1 - ratio)
    delta = np.clip(lifted - d, -limit, limit)
    return np.where(eligible, np.minimum(t, d + delta), d).astype(d.dtype)


def outcomes(air: Air) -> np.ndarray:
    valid = air.t[:, None] + air.lead
    if valid.min() <= air.t.min() or np.any(valid % 12) or (air.lead < 2).any():
        raise ValueError("Only future balloon flights may be scored")
    start, end = int(valid.min()), int(valid.max())
    flight = upper_history(start, end)[(valid - start) // 12]
    if flight.shape != air.original.shape:
        raise ValueError("Mismatched soundings")
    return flight


def features(
    air: np.ndarray,
    spread: np.ndarray,
    positions: np.ndarray,
    lead: np.ndarray,
    issue: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Common prior, station environment and valid-layer flag for each source."""
    prior = humidity(air, k)
    eligible = above(air, positions[:, 2])[..., k]
    when = issue + lead
    place = time_location(when, positions)
    env = column(air, positions[:, 2])
    duration = np.broadcast_to(lead[:, None], prior.shape)
    basis = np.stack((duration, np.exp(-duration / 6)), axis=-1)
    x = np.concatenate((place, env, spread[..., k, :], basis), axis=-1)
    return np.where(eligible, prior, 0), np.where(eligible[..., None], x, 0), eligible


@dataclass
class Pairs:
    air: Air
    truth: np.ndarray
    obs: np.ndarray

    @classmethod
    def read(cls, root: Path, year: int) -> Pairs:
        air = Air.read(root, year)
        air.verify()
        obs = air.swaths(root)
        return cls(air, outcomes(air), obs)

    def sample(self, level: int, anchor: int, method: str) -> Sample:
        if level not in LAYERS or method not in METHODS[1:] or anchor not in range(3):
            raise ValueError("Unsupported humidity experiment")
        a = self.air
        k = LEVELS.index(level)
        prior, x, eligible = features(
            a.original[:, anchor],
            a.spread[:, anchor],
            a.positions,
            a.lead[:, anchor],
            a.t,
            k,
        )
        truth = self.truth[:, anchor]
        actual = measured(truth, a.positions[:, 2], k)
        response = np.where(eligible & actual, humidity(truth, k), np.nan)
        first, other = (
            np.where(eligible[..., None], self.obs[:, anchor, j], 0)
            for j in (0, METHODS.index(method))
        )
        return Sample(a.t, response, prior, x, first, other)
