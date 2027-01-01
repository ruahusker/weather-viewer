"""Learned frontal displacement from IR, water vapor and the private column.

A two-scale observation experiment for r38. The older scans are measured
3 and 6 hours before launch. Only training code accesses later measurements.
The model interpolates five back trajectories with a bounded correction.
It estimates two spectral tendencies separately from displacement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

VERSION = "r38-front-a"
PATHS = 5
INPUTS = 42
FIRST = (40, 64)
SIZE = (240, 144)
IND = (slice(40, 280), slice(64, 208))
LEADS = tuple(range(3, 19, 3))


def block(n: int, m: int, step: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(n, m, 3, stride=step, padding=1, bias=False),
        nn.BatchNorm2d(m),
        nn.SiLU(),
    )


class FrontNet(nn.Module):
    """Estimate how much to trust each trajectory at the local forecast time."""

    def __init__(self) -> None:
        super().__init__()
        self.low = nn.Sequential(block(INPUTS, 24), block(24, 24))
        self.main = nn.Sequential(block(24, 32, 2), block(32, 32))
        self.context = nn.Sequential(block(32, 48, 2), block(48, 48))
        self.combine = nn.Sequential(block(80, 32), block(32, 32))
        self.top = nn.Sequential(block(56, 24), nn.Conv2d(24, 9, 1))

    def forward(self, x: Tensor) -> Tensor:
        a = self.low(x)
        b = self.main(a)
        c = self.context(b)
        d = self.combine(
            torch.cat([F.interpolate(c, scale_factor=2, mode="nearest"), b], 1)
        )
        return self.top(
            torch.cat([F.interpolate(d, scale_factor=2, mode="nearest"), a], 1)
        )


def mix(z: Tensor, leads: Tensor, paths: Tensor) -> tuple[Tensor, ...]:
    """Return displacement in 12 km cells and bounded IR/WV growth."""
    if z.shape[-2:] != paths.shape[-2:]:
        z = F.interpolate(
            z, size=paths.shape[-2:], mode="bilinear", align_corners=False
        )
    z = F.avg_pool2d(z, 5, 1, 2, count_include_pad=False)
    w = z[:, :PATHS].softmax(1)
    h = leads[:, None, None, None].to(z.dtype)
    path = (w[:, :, None] * paths).sum(1)
    corr = z[:, 5:7].tanh() * (0.30 * h)
    growth = z[:, 7:9].tanh() * (1.0 - (-h / 6.0).exp()) * 1.4
    return path + corr, growth, w, corr


def load(file: Path) -> FrontNet:
    ck = torch.load(file, weights_only=True, map_location="cpu")
    if ck["version"] != VERSION:
        raise ValueError("Unexpected front model")
    model = FrontNet()
    model.load_state_dict(ck["model"])
    return model.eval()


def reduce(a: np.ndarray, n: int) -> np.ndarray:
    """Exact block means for channels-first measurements."""
    h, w = a.shape[-2:]
    return a.reshape(*a.shape[:-2], h // n, n, w // n, n).mean(
        (-1, -3), dtype=np.float32
    )


def down(raw: np.ndarray, n: int) -> np.ndarray:
    coverage = reduce((raw > 0).astype("f"), n)
    bt = reduce(raw.astype("f"), n)
    return np.where(coverage >= 0.72, (bt / coverage.clip(0.1)).round(), 0).astype(
        "uint8"
    )


def normalized(raw: np.ndarray) -> np.ndarray:
    t = 190 + (raw.astype("f") - 1) * 0.55
    return np.where(
        raw > 0,
        (t - np.array([273, 253], dtype="f")[:, None, None])
        / np.array([18, 12], dtype="f")[:, None, None],
        0.0,
    )


def estimate(
    old: np.ndarray, new: np.ndarray, lag: float
) -> tuple[np.ndarray, np.ndarray]:
    """Broad frontal displacement. Track smoothed cloud structures over hours."""
    import cv2

    from . import pacific_transport as tr

    if not 2.6 < lag < 6.4:
        raise ValueError("Invalid older thermal image")
    if (old > 0).mean() < 0.3:
        return np.zeros((2, tr.HEIGHT, tr.WIDTH), "f"), np.zeros(
            (tr.HEIGHT, tr.WIDTH), "f"
        )

    def channel(a: np.ndarray) -> np.ndarray:
        tt = normalized(a)
        return tr.smooth(
            (127 + 37 * tt[0] + 21 * tt[1]).clip(0, 255).astype("uint8"), 1.75
        )

    a, b = channel(new), channel(old)

    def optical(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return cv2.calcOpticalFlowFarneback(
            x, y, None, 0.5, 6, 29, 5, 7, 1.5, 0
        ).transpose(2, 0, 1)

    f = optical(a, b)
    r = optical(b, a)
    yy, xx = np.indices(a.shape, dtype="f")
    x, y = xx + f[0], yy + f[1]
    delta = tr.sample(r, x, y, edge=False) + f
    diff = a.astype("f") - tr.sample(b.astype("f"), x, y)
    activity = np.abs(a.astype("f") - tr.smooth(a.astype("f"), 7))
    ok = (new > 0).all(0) & (
        tr.sample((old > 0).all(0).astype("f"), x, y, edge=False) > 0.97
    )
    weight = ok * np.exp(
        -0.5 * ((diff / 40.0) ** 2 + (delta**2).sum(0) / (4 * lag) ** 2)
    )
    weight *= np.minimum(1.0, tr.smooth(activity, 6) / 6.0)
    den = reduce(tr.smooth(weight, 7), 2)
    v = (
        np.stack([reduce(tr.smooth(-z * weight, 7), 2) for z in f])
        * (2 / lag)
        / den.clip(0.09)
    )
    return tr.bounded(v, 40.0), (den / 0.57).clip(0, 1)


def frontal_paths(scene, previous: dict, goes: dict) -> tuple[np.ndarray, np.ndarray]:
    """Transport the frontal-motion innovation with a longer decay time."""
    from . import pacific_transport as tr

    if int(previous["issue"]) != scene.issue or not np.array_equal(
        previous["lags"], [3, 6]
    ):
        raise ValueError("Wrong history")
    src = down(goes["data"][:2], 2)
    ends = previous["ends"]
    old = previous["data"]
    col, row = tr.grid()[:2]
    paths = [scene.paths[:, j] for j in range(3)]
    confidence = []
    for i, lag in enumerate([3, 6]):
        sec = (scene.issue - lag) * 3600 - ends[i]
        if np.any((ends[i] > 0) & ((sec < 0) | (sec > 720))) or (
            (old[i] > 0).any() and ends[i, 0] == 0
        ):
            raise ValueError("Older GOES time mismatch")
        elapsed = (
            (goes["clocks"][0, 0] - ends[i, 0]) / 3600 if ends[i, 0] else float(lag)
        )
        v, trust = estimate(old[i], src, elapsed)
        confidence.append(trust)
        residual = tr.bounded(v - scene.velocity[0, 0], 27) * trust
        frames = [np.zeros_like(residual)]
        last = scene.velocity[0, 0] + residual
        for h in range(1, 19):
            # Compare the motion to the underlying cloud-steering layer.
            main = scene.velocity[h, 0]
            residual = tr.sample(residual, col - main[0] / 4, row - main[1] / 4)
            current = main + math.exp(-h / 12) * residual
            frames.append(tr.trace(frames[-1], (last + current) * 0.5))
            last = current
        paths.append(np.stack(frames))
    return np.stack(paths, 1), np.stack(confidence)


@dataclass(frozen=True)
class Forcing:
    """Predictor packet with no verifying data. Attributes use a common 12 km frame."""

    source: np.ndarray
    paths: np.ndarray
    confidence: np.ndarray
    scene: object

    @classmethod
    def build(cls, scene, history: dict, goes: dict) -> Forcing:
        displacement, confidence = frontal_paths(scene, history, goes)
        return cls(down(goes["data"][:2], 4), displacement / 4, confidence, scene)

    def features(self, h: int) -> np.ndarray:
        from . import pacific_transport as tr
        from .pacific_bands import Target

        source = normalized(self.source)
        col, row = tr.grid()[:2]
        xx, yy = col[IND], row[IND]
        a = self.paths[(h, slice(None), slice(None), *IND)]
        pieces = []
        for dx, dy in a:
            pieces.append(tr.sample(source, xx + dx, yy + dy))
        # Advected contrasts and relative shifts of the slower and faster layers.
        x, y = xx + a[0, 0], yy + a[0, 1]
        pieces += [source[(slice(None), *IND)], tr.sample(self.confidence, x, y)]
        pieces.append(((a[1:] - a[:1]) / 15.0).reshape(8, *xx.shape))
        t = Target(xx, yy, xx, yy)
        # Target.low reads only the requested 12 km positions.
        env = self.scene.low(h, t)
        pieces.append(
            env[
                [
                    0,
                    1,
                    2,
                    3,
                    8,
                    10,
                    14,
                    15,
                    17,
                    18,
                    19,
                    20,
                    22,
                    26,
                    33,
                    34,
                    35,
                    45,
                    46,
                    47,
                ]
            ]
        )
        fields = np.concatenate(pieces)
        if fields.shape != (INPUTS, *SIZE) or not np.isfinite(fields).all():
            raise ValueError("Unexpected front channels")
        return np.rint(reduce(fields, 2) * 30).clip(-127, 127).astype("int8")

    @torch.inference_mode()
    def predict(self, model: FrontNet) -> tuple[np.ndarray, np.ndarray]:
        from . import pacific_transport as tr

        features = np.stack([self.features(h) for h in range(1, 19)])
        x = torch.from_numpy(features).float() / 30
        z = model(x)
        a = torch.from_numpy(
            self.paths[(slice(1, None), slice(None), slice(None), *IND)]
        ).float()
        p, g, _, _ = mix(z, torch.arange(1, 19), a)
        paths = self.paths[:, 0].copy()
        growth = np.zeros_like(paths)
        paths[(slice(1, None), slice(None), *IND)] = p.numpy()
        growth[(slice(1, None), slice(None), *IND)] = g.numpy()
        # Smoothly return to the original outer back trajectory beyond the map.
        col, row = tr.grid()[:2]
        w = np.minimum.reduce([col - 64, 207 - col, row - 40, 279 - row]).clip(0, 4) / 4
        return (self.paths[:, 0] + w * (paths - self.paths[:, 0])) * 4, growth * w
