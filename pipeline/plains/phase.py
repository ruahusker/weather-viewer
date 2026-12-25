"""Occurrence and type of falling precipitation from direct METAR reports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from .freezing import WIDTH, design
from .pointio import point_rows

VERSION = 1
NAMES = ("rain", "snow", "mix")
FILE = "phases.u16"
MINIMUM = 100  # per thousand
SHAPES = ((3, WIDTH + 1), (WIDTH, 48), (48,), (48, 32), (32,), (32, 3), (3,), (3,))
ECHO_SHAPES = ((75,), (75,), (75, 48), (48,), (48, 32), (32,), (32, 1), (1,), (3,))


@dataclass
class EchoEffect:
    """Compare the same forecast with the observed radar and with neutral inputs."""

    arrays: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        for data, shape in zip(self.arrays, ECHO_SHAPES, strict=True):
            if data.shape != shape or not np.isfinite(data).all():
                raise ValueError("Invalid precipitation radar network")
        gain = self.arrays[-1]
        if (self.arrays[1] <= 0).any() or ((gain < 0) | (gain > 1)).any():
            raise ValueError("Invalid precipitation radar scale")

    @property
    def gains(self) -> np.ndarray:
        return self.arrays[-1]

    def difference(self, data: np.ndarray) -> np.ndarray:
        center, scale, w1, b1, w2, b2, w3, b3, _ = self.arrays
        out = np.empty(len(data), np.float32)

        def head(x: np.ndarray) -> np.ndarray:
            x = x * expit(x)
            x = x @ w2 + b2
            x = x * expit(x)
            return (x @ w3 + b3).ravel()

        for i in range(0, len(data), 8192):
            rows = slice(i, i + 8192)
            batch = ((data[rows] - center) / scale).clip(-6, 6)
            # Training uses paired inputs with and without all 38 radar features.
            prior = batch[:, :-38] @ w1[:-38] + b1
            observed = prior + batch[:, -38:] @ w1[-38:]
            out[rows] = (head(observed) - head(prior)).clip(-4, 4)
        return out

    @staticmethod
    def adjust(p: np.ndarray, change: np.ndarray) -> np.ndarray:
        """Change only the probability of a report. Preserve conditional type odds."""
        original = p.sum(1)
        wet = expit(logit(original.clip(1e-6, 1 - 1e-6)) + change)
        ratio = np.divide(wet, original, out=np.ones_like(wet), where=(original > 0) & (change != 0))
        return p * ratio[:, None]

    def apply(
        self, p: np.ndarray, h: int, now: int, base: np.ndarray, initial: np.ndarray, image: np.ndarray
    ) -> int:
        """Update supported cells in place for the first three hours only."""
        from .fusion import INITIAL, features

        if not 1 <= h <= len(self.gains) or not self.gains[h - 1]:
            return 0
        raw = image[h - 1]
        cells = np.flatnonzero(np.isfinite(raw).all(1))
        for start in range(0, len(cells), 8192):
            idx = cells[start : start + 8192]
            inputs = features(
                "radar",
                base[idx],
                initial[idx][:, INITIAL],
                raw[idx],
                np.full(len(idx), now + h),
                np.full(len(idx), h, np.float32),
            )
            p[idx] = self.adjust(p[idx], self.gains[h - 1] * self.difference(inputs))
        return len(cells)


def probabilities(logits: np.ndarray) -> np.ndarray:
    """First determine whether a type is reported, then split its probability."""
    wet, mix, snow = expit(logits).T
    pure = wet * (1 - mix)
    return np.column_stack((pure * (1 - snow), pure * snow, wet * mix))


def encode(p: np.ndarray) -> np.ndarray:
    """Round cumulative thresholds so the reported sum stays at or below 100%."""
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p.sum(1) > 1.00001).any()
    ):
        raise ValueError("Invalid precipitation phase probabilities")
    cumulative = np.rint(p.cumsum(1) * 1000)
    return np.diff(cumulative, axis=1, prepend=0).astype("<u2")


def category(codes: np.ndarray) -> np.ndarray:
    """Require a majority conditional on a report. Display low odds separately."""
    total = codes.sum(-1)
    mode = codes.argmax(-1) + 1
    clear = codes.max(-1) * 2 > total
    return np.where(total < MINIMUM, 0, np.where(clear, mode, 4)).astype(np.float32)


def lookup(
    folder: Path, cells: int, idx: int, lead: int | None = None, horizon: int = 48,
    *, updating: bool = False,
) -> np.ndarray:
    """Rain/drizzle, snow, and freezing or mixed precipitation, in percent."""
    if not 0 <= idx < cells:
        raise ValueError("Invalid precipitation type cell")
    file = folder / FILE
    size = file.stat().st_size
    required = horizon * cells * 3 * 2
    if size < required or (size != required and not updating):
        raise ValueError("Incomplete precipitation type grids")
    if lead is not None and not 1 <= lead <= horizon:
        raise ValueError("Invalid precipitation type hour")
    hours = range(horizon) if lead is None else range(lead - 1, lead)
    raw = point_rows(file, cells, idx, hours, 3, "<u2")
    if lead is not None:
        raw = raw[0]
    if (raw.sum(-1) > 1000).any():
        raise ValueError("Inconsistent precipitation phase probabilities")
    return raw.astype(float) / 10


@dataclass
class Phase:
    arrays: tuple[np.ndarray, ...]
    info: dict
    echo: EchoEffect | None = None

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            radar = {} if self.echo is None else {f"echo_{i}": a for i, a in enumerate(self.echo.arrays)}
            np.savez(f, *self.arrays, version=VERSION, info=json.dumps(self.info, allow_nan=False), **radar)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Phase:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != VERSION:
                raise ValueError("Unknown precipitation phase model")
            arrays = tuple(data[f"arr_{k}"] for k in range(len(SHAPES)))
            if any(
                a.shape != shape or not np.isfinite(a).all()
                for a, shape in zip(arrays, SHAPES, strict=True)
            ):
                raise ValueError("Invalid precipitation phase model")
            if not np.all((arrays[-1] >= 0) & (arrays[-1] <= 1)):
                raise ValueError("Invalid precipitation response weights")
            info = json.loads(str(data["info"]))
            echo = None
            if info.get("radar"):
                echo = EchoEffect(tuple(data[f"echo_{i}"] for i in range(len(ECHO_SHAPES))))
                if not echo.gains.any() or echo.gains.tolist() != info["radar"]["gains"]:
                    raise ValueError("Inconsistent precipitation radar gains")
            elif "echo_0" in data:
                raise ValueError("Missing precipitation radar calibration")
            return cls(arrays, info, echo)

    def logits(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A logistic forecast with bounded neural corrections, independently gated."""
        base, w1, b1, w2, b2, w3, b3, _ = self.arrays
        a = x @ w1 + b1
        a = a * expit(a)
        b = a @ w2 + b2
        b = b * expit(b)
        raw = x @ base[:, 1:].T + base[:, 0]
        return raw, (b @ w3 + b3).clip(-3, 3)

    def predict(self, features: np.ndarray) -> np.ndarray:
        out = np.empty((len(features), 3), np.float32)
        for i in range(0, len(features), 8192):
            batch = slice(i, i + 8192)
            raw, change = self.logits(design(features[batch]))
            out[batch] = probabilities(raw + change * self.arrays[-1])
        return out
