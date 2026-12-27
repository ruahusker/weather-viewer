"""FART probability of at least 0.01 inch in the previous 24 forecast hours.

Inputs are the existing observation-trained hourly networks. The auxiliary
liquid estimate is used only to score occurrence. No amount, phase, snowfall,
instantaneous probability or other forecast is overwritten.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from .history_buffer import HistoryBuffer

PRODUCT = "pop_24h"
DECISION = "c36cfa81de8be5d246327dce299dbb94e29ff752a850d0aeed500021b49ac336"
FIRST, LAST = 24, 60
BLOCK = 65536


def water(
    h: int,
    wet: np.ndarray,
    tenth: np.ndarray,
    half: np.ndarray,
    q_tenth: np.ndarray,
    q_half: np.ndarray,
    lower: np.ndarray,
) -> np.ndarray:
    """Match the 2025 calibration input in inches. Probabilities are fractions."""
    if not 1 <= h <= LAST or any(
        v.shape != wet.shape for v in (tenth, half, q_tenth, q_half, lower)
    ):
        raise ValueError("Unknown hourly precipitation inputs")
    # Prevent small roundoff in the distribution tails from making negative water.
    if (
        not np.isfinite(wet + tenth + half + q_tenth + q_half + lower).all()
        or np.any((wet < 0) | (wet > 1) | (half < 0) | (half > tenth) | (tenth > wet))
        or np.any((q_half < 0) | (q_half > q_tenth) | (q_tenth > 1.00001) | (lower < 0))
    ):
        raise ValueError("Invalid hourly precipitation distribution")
    t = np.minimum(wet, tenth + 0.8 * (q_tenth - tenth))
    f = np.minimum(t, half + 0.5 * (q_half - half))
    late = np.float32(min(max((h - 6) / 48.0, 0), 1))
    t = np.minimum(wet, t * (1.04 + 0.12 * late))
    f = np.minimum(t, f * 1.06)
    lo = 0.01 * wet + 0.09 * t + 0.40 * f
    hi = 0.01 * (1 - wet) + 0.10 * (wet - t) + 0.50 * (t - f) + 8 * f
    return np.clip(1.375 * lower, lo, hi).astype("f", copy=False)


@dataclass(frozen=True)
class Probability:
    """The wet threshold of the pinned logit fit with four predictors."""

    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def __post_init__(self) -> None:
        if (
            self.center.shape != (4,)
            or self.scale.shape != (4,)
            or self.weights.shape != (5,)
            or not all(
                np.isfinite(v).all() and v.dtype == np.float32
                for v in (self.center, self.scale, self.weights)
            )
            or self.scale.min() <= 0
        ):
            raise ValueError("Invalid probability fit")

    @classmethod
    def load(cls, path: Path) -> Probability:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != DECISION:
            raise ValueError("Unknown 24 hour rainfall calibration")
        data = json.loads(raw)
        fit = data["fit"]
        if (
            data["development"] != 2025
            or data["wet"] != "simple"
            or data["selected"] != "mean"
            or abs(data["levels"][0] - 0.01) > 1e-7
            or data["end_leads"] != [24, 42, 60]
        ):
            raise ValueError("Wrong rain threshold or horizon")
        return cls(
            np.array(fit["center"], "f"),
            np.array(fit["scale"], "f"),
            np.asarray(fit["weights"], "f")[:, 0].copy(),
        )

    def raw(
        self, h: int, total: np.ndarray, peak: np.ndarray, amount: np.ndarray
    ) -> np.ndarray:
        """Match the held-out model before enforcing cross-product consistency."""
        if (
            not FIRST <= h <= LAST
            or peak.shape != total.shape
            or amount.shape != total.shape
            or not np.isfinite(total + peak + amount).all()
            or np.any(
                (peak < 0)
                | (peak > 1)
                | (total < peak - 1e-5)
                | (total > 24.0001)
                | (amount < 0)
                | (amount > 192.001)
            )
        ):
            raise ValueError("Invalid 24 hour history")
        wet = np.log1p(total * 3.0)
        water24 = np.log1p(amount * 20.0)
        high = np.log1p(peak * 7.0)
        end = np.float32((h - 42.0) / 18.0)
        logit = np.full_like(total, self.weights[0], dtype=np.float32)
        for i, x in enumerate((wet, water24, high, end)):
            logit += (
                np.clip((x - self.center[i]) / self.scale[i], -8.0, 8.0)
                * self.weights[i + 1]
            )
        # Training uses the hourly sum as a conservative empirical cap. A
        # daily total can reach the event through many smaller hourly amounts.
        return np.clip(expit(logit), peak, np.minimum(1.0, total))

    def forecast(
        self,
        h: int,
        total: np.ndarray,
        peak: np.ndarray,
        amount: np.ndarray,
        six: np.ndarray,
        heavy: np.ndarray,
    ) -> np.ndarray:
        """Never undercut a wet six-hour period or a half-inch daily event."""
        if (
            six.shape != peak.shape
            or heavy.shape != peak.shape
            or not np.isfinite(six + heavy).all()
            or np.any(
                (six < 0) | (six > 1) | (heavy < 0) | (heavy > 1) | (six < peak - 1e-5)
            )
        ):
            raise ValueError("Invalid shorter or heavier event")
        return np.maximum(self.raw(h, total, peak, amount), np.maximum(six, heavy))


class Rolling:
    """File-backed history. Use F01–60 and emit trailing windows F24–60."""

    def __init__(self, model: Probability, scratch: Path) -> None:
        self.model = model
        self.next_hour = 1
        self.past: deque[np.ndarray] = deque(maxlen=24)
        self.buffer = HistoryBuffer(scratch, 24)

    def append(
        self,
        h: int,
        wet: np.ndarray,
        auxiliary: np.ndarray,
        fields: dict[str, np.ndarray],
    ) -> np.ndarray | None:
        """Input wet is a fraction. Other displayed chances and output are percent."""
        if (
            h != self.next_hour
            or h > LAST
            or wet.ndim != 1
            or not len(wet)
            or wet.dtype != np.float32
            or auxiliary.shape != wet.shape
            or not np.isfinite(wet + auxiliary).all()
            or np.any((wet < 0) | (wet > 1) | (auxiliary < 0) | (auxiliary > 8.00001))
        ):
            raise ValueError("Missing or invalid wet-day inputs")
        six = fields.get("pop_6h")
        heavy = fields.get("liquid_ge05")
        for key, v, required in (
            ("pop_6h", six, h >= 6),
            ("liquid_ge05", heavy, h >= FIRST),
        ):
            if required and (
                v is None
                or v.shape != wet.shape
                or not np.isfinite(v).all()
                or np.any((v < 0) | (v > 100))
            ):
                raise ValueError(f"Invalid {key}")
        row = np.empty((3, len(wet)), dtype=np.float32)
        row[0] = wet
        row[1] = auxiliary
        row[2] = six if six is not None else 0.0
        self.past.append(self.buffer.put(row))
        self.next_hour += 1
        if h < FIRST:
            return None
        if len(self.past) != 24 or heavy is None:
            raise ValueError("Incomplete probability window")
        output = np.empty_like(wet)
        for start in range(0, len(wet), BLOCK):
            a = slice(start, start + BLOCK)
            first = self.past[0]
            total = first[0, a].copy()
            peak = total.copy()
            amount = first[1, a].copy()
            six_peak = self.past[5][2, a].copy()
            for i, old in enumerate(self.past):
                if i == 0:
                    continue
                total += old[0, a]
                amount += old[1, a]
                np.maximum(peak, old[0, a], out=peak)
                if i > 5:
                    np.maximum(six_peak, old[2, a], out=six_peak)
            score = 100.0 * self.model.forecast(
                h, total, peak, amount, six_peak / 100.0, heavy[a] / 100.0
            )
            # Preserve exact equality at a 0.01 percent rounding boundary.
            output[a] = np.maximum(score, np.maximum(six_peak, heavy[a]))
        return output
