"""Median ASOS ceiling, right-censored at 12,000 ft including clear skies.

A small categorical network is trained on earlier station observations.
Only the corresponding surface forecast and static elevation enter the
predictor. A clear report is a censored category, never a 12,000 ft deck.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

VERSION = 1
CAP = 12000
HEIGHTS = np.array(
    [
        *range(0, 1100, 100),
        1200,
        1500,
        1800,
        2000,
        2500,
        3000,
        3500,
        4000,
        5000,
        6000,
        7000,
        8000,
        9000,
        10000,
        11000,
        12000,
    ],
    dtype=np.float32,
)
CUTS = (HEIGHTS[:-1] + HEIGHTS[1:]) / 2
N_INPUTS = 25
SHAPES = ((N_INPUTS, 32), (32,), (32, 24), (24,), (24, len(HEIGHTS)), (len(HEIGHTS),))


def features(
    valid: int | np.ndarray,
    lead: int | np.ndarray,
    weather: np.ndarray,
    elevation: np.ndarray,
) -> np.ndarray:
    """Use forecast-relative features which are also available at prediction time."""
    w = weather.astype(np.float32, copy=False)
    if w.ndim != 2 or w.shape[1] != 18 or len(elevation) != len(w):
        raise ValueError("Expected the full surface forecast at each cell")
    stamp = np.broadcast_to(valid, (len(w),))
    h = np.broadcast_to(lead, (len(w),)).astype(np.float32)
    day = (stamp % 24) * (np.pi / 12)
    year = stamp * (2 * np.pi / (365.2425 * 24))
    x = w[:, [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]].copy()
    # Transform small event probabilities to give the near-zero tail resolution.
    x[:, 9:] = np.sqrt(np.maximum(x[:, 9:], 0.0))
    return np.column_stack(
        (
            x,
            w[:, 0] - w[:, 1],
            np.clip(w[:, 0] - w[:, 1], 0, 9),
            np.sin(day),
            np.cos(day),
            np.sin(year),
            np.cos(year),
            h,
            np.log1p(h),
            np.exp(-h / 4),
            elevation,
        )
    ).astype(np.float32)


def category(ceiling_ft: np.ndarray) -> np.ndarray:
    """Return the nearest report bin in feet, preserving right censoring."""
    return np.searchsorted(CUTS, ceiling_ft, side="right")


def median(probabilities: np.ndarray) -> np.ndarray:
    """The lowest height where the cumulative probability reaches one half."""
    if probabilities.ndim != 2 or probabilities.shape[1] != len(HEIGHTS):
        raise ValueError("Invalid ceiling distribution")
    return HEIGHTS[np.argmax(np.cumsum(probabilities, axis=1) >= 0.5, axis=1)]


@dataclass
class Ceiling:
    """NumPy weights for a single independent model generation."""

    center: np.ndarray
    scale: np.ndarray
    weights: tuple[np.ndarray, ...]
    cutoff: int

    def check_replay(self, meta: dict, report: dict) -> None:
        """Require independently scored forecasts from this exact surface model."""
        src = report["replay"]
        train, selection = report["history"], report["selection"]
        if (
            report["model"] != meta["files"]["ceiling.npz"]
            or report["cap_ft"] != CAP
            or not report["independent"]
            or not report["eligible"]
            or not report["development_eligible"]
            or src["selection"]
            or train["selection"]
            or not selection["selection"]
            or train["trained_until"] > train["start"]
            or train["end"] > selection["start"]
            or not selection["start"] < self.cutoff <= selection["end"] <= src["start"]
            or src["trained_until"] > src["start"]
            or not src["start"] <= report["first"] < report["last"] < src["end"]
            or src["members"] != [meta["files"][f] for f in meta["members"]]
            or src["calibration"] != meta["files"]["calibration.npz"]
            or src["terrain"] != meta["files"]["terrain.npy"]
            or any(src[k] != meta[k] for k in ("inventory", "projection", "softness"))
        ):
            raise ValueError(
                "Ceiling weights or independent verification do not match the forecast"
            )
        for lag in ("1-3", "4-12", "13-24", "25-48", "49-60"):
            row = report["groups"][lag]
            if (
                row["pairs"] < 1000
                or not 0 <= row["mae_ft"] < row["persistence_ft"]
                or not 0 <= row["all_mae_ft"] < row["clear_only_ft"]
            ):
                raise ValueError("Insufficient independent ceiling skill")

    def check(self) -> None:
        if (
            self.center.shape != (N_INPUTS,)
            or self.scale.shape != (N_INPUTS,)
            or tuple(w.shape for w in self.weights) != SHAPES
            or any(
                not np.isfinite(v).all()
                for v in (self.center, self.scale, *self.weights)
            )
            or np.any(self.scale <= 0)
            or self.cutoff <= 0
        ):
            raise ValueError("Invalid ASOS ceiling model")

    def save(self, path: Path) -> None:
        self.check()
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as out:
            np.savez(
                out,
                version=VERSION,
                heights=HEIGHTS,
                cutoff=self.cutoff,
                center=self.center,
                scale=self.scale,
                **{f"w{i}": w for i, w in enumerate(self.weights)},
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Ceiling:
        with np.load(path, allow_pickle=False) as d:
            if int(d["version"]) != VERSION or not np.array_equal(
                d["heights"], HEIGHTS
            ):
                raise ValueError("Incompatible ceiling bins")
            result = cls(
                d["center"],
                d["scale"],
                tuple(d[f"w{i}"] for i in range(len(SHAPES))),
                int(d["cutoff"]),
            )
        result.check()
        return result

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Probability mass in each observed height bin, including clear at the top."""
        a, b, c, d, e, f = self.weights
        xn = np.clip((x - self.center) / self.scale, -6, 6)
        first = np.tanh(xn @ a + b)
        logits = np.tanh(first @ c + d) @ e + f
        mass = np.exp(logits - logits.max(1, keepdims=True))
        return mass / mass.sum(1, keepdims=True)

    def forecast(
        self, valid: int, h: int, weather: np.ndarray, elevation: np.ndarray
    ) -> np.ndarray:
        if valid - h < self.cutoff:
            raise ValueError("Ceiling model not available for this issue")
        result = np.empty(len(weather), np.float32)
        for j in range(0, len(weather), 32768):
            sl = slice(j, j + 32768)
            x = features(valid, h, weather[sl], elevation[sl])
            result[sl] = median(self.predict(x))
        return result
