"""Snow water equivalent from FART depth and observed seasonal bulk density.

This describes the pack already on the ground. Falling snow ratios and
hourly QPF do not measure the density of compacted snow.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

VERSION = 1
SHAPES = ((8, 12), (12,), (12,), (1,))


def features(
    valid: int | np.ndarray, depth: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """Longitude, latitude, terrain, pack depth and annual cycle at validity."""
    if depth.ndim != 1 or points.shape != (len(depth), 3):
        raise ValueError("Invalid snow water coordinates")
    angle = np.asarray(valid, dtype=np.float64) * (2 * np.pi / (365.2425 * 24))
    wave = np.broadcast_to(angle % (2 * np.pi), depth.shape)
    return np.column_stack(
        (
            (points[:, 0] + 96) / 20,
            (points[:, 1] - 40) / 10,
            np.clip(points[:, 2], 0, 3500) / 1500,
            np.log1p(depth.clip(0, 80)) / 2,
            np.sin(wave),
            np.cos(wave),
            np.sin(2 * wave),
            np.cos(2 * wave),
        )
    ).astype(np.float32)


@dataclass(frozen=True)
class SnowWater:
    """Predict the water/depth ratio from matched GHCN-Daily measurements."""

    weights: tuple[np.ndarray, ...]
    cutoff: int
    baseline: float

    def check_replay(self, meta: dict, report: dict) -> None:
        """Require the exact snow and surface forecasts used for verification."""
        src = report["replay"]
        fit = report["selection"]
        files = meta["files"]
        if (
            "snow_depth" not in meta.get("snow", ())
            or fit["model"] != files["water.npz"]
            or not fit["cutoff"] == self.cutoff < src["start"] < src["end"]
            or fit["fitted"] < 10000
            or not 0 <= fit["mae"] < fit["constant"]
            or src["issues"] < 100
            or src["members"] != [files[k] for k in meta["members"]]
            or src["calibration"] != files["calibration.npz"]
            or src["terrain"] != files["terrain.npy"]
            or src["snow"] != files["snow.pt"]
        ):
            raise ValueError("Incompatible snow water verification")
        for mode in ("sparse", "full"):
            group = report[mode]
            if group["all"]["n"] != src["reports"]:
                raise ValueError("Unexpected snow water replay count")
            for key in ("all", "snow", "early", "middle", "late"):
                row = group[key]
                if row["snowy"] < 1000 or any(
                    not 0 <= row["model"][metric] < row[reference][metric]
                    for reference in ("fixed", "historical")
                    for metric in ("mae", "rmse")
                ):
                    raise ValueError("Insufficient independent snow water skill")

    def check(self) -> None:
        if not 0 < self.baseline < 1 or self.cutoff <= 0:
            raise ValueError("Invalid snow water training period or reference")
        if tuple(a.shape for a in self.weights) != SHAPES or any(
            not np.isfinite(a).all() or a.dtype != np.float32 for a in self.weights
        ):
            raise ValueError("Invalid snow water network")

    def save(self, path: Path) -> None:
        self.check()
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as output:
            np.savez(
                output,
                *self.weights,
                cutoff=self.cutoff,
                baseline=self.baseline,
                version=VERSION,
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> SnowWater:
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != VERSION:
                raise ValueError("Incompatible snow water weights")
            net = cls(
                tuple(data[f"arr_{i}"] for i in range(len(SHAPES))),
                int(data["cutoff"]),
                float(data["baseline"]),
            )
        net.check()
        return net

    def predict(
        self, valid: int | np.ndarray, depth: np.ndarray, points: np.ndarray
    ) -> np.ndarray:
        """Return inches of water with zero mass where the snowpack is absent."""
        if np.any(np.asarray(valid) <= self.cutoff):
            raise ValueError("Snow water estimate is within its fitting period")
        if (
            depth.ndim != 1
            or points.shape != (len(depth), 3)
            or (not np.isfinite(depth).all() or np.any(depth < 0))
        ):
            raise ValueError("Invalid snowpack input")
        samples = np.flatnonzero(depth > 0)
        output = np.zeros(len(depth), dtype=np.float32)
        a, b, c, d = self.weights
        times = np.broadcast_to(valid, depth.shape)
        for i in range(0, len(samples), 32768):
            keep = samples[i : i + 32768]
            x = features(times[keep], depth[keep], points[keep])
            density = expit(np.tanh(x @ a + b) @ c + d)
            output[keep] = depth[keep] * density
        if not np.isfinite(output).all():
            raise ValueError("Non-finite snow water estimate")
        return output
