"""A small physics-only initiation detector with controlled spatial context.

All arms have the same width, depth and number of parameters. The only
changes are the available channels, dilation, and optional ranking loss.
Training examples and final verification share no launch year.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_unified import lift_data as data

ARMS = ("clock", "point", "tail", "lift", "local", "likelihood")
MODES = (*ARMS, "rotated")
SEEDS = (63277, 63281, 63299)
CHANNELS = data.CLOCK + data.WIND + data.FORCING + data.TERRAIN
WIDTH = 24
RANK = 0.025
SAMPLES = 64
WEIGHTS = (0.5, 0.3, 0.2)
BIAS = (-4.0, -4.4, -3.0)
LABELS = ("unsupported", "onset", "all")


def inputs(x: np.ndarray, arm: str) -> np.ndarray:
    """Current values with only backward-looking same-issue changes."""
    if arm not in MODES or x.ndim != 4 or x.shape[1:] != (32, 32, data.TOTAL):
        raise ValueError("Invalid input arm")
    start = data.CLOCK + data.WIND
    index = start + data.FORCING * (0 if arm == "point" else 1)
    out = np.zeros((*x.shape[:3], CHANNELS), dtype=x.dtype)
    out[..., : data.CLOCK] = x[..., : data.CLOCK]
    if arm != "clock":
        out[..., data.CLOCK : start] = x[..., data.CLOCK : start]
        out[..., start : start + data.FORCING] = x[..., index : index + data.FORCING]
    if arm in ("lift", "local", "likelihood", "rotated"):
        j = data.TOTAL - data.TERRAIN * (1 if arm == "rotated" else 2)
        out[..., -data.TERRAIN :] = x[..., j : j + data.TERRAIN]
    return out


def split(t: np.ndarray, fold: int) -> tuple:
    month = t.astype("datetime64[h]").astype("datetime64[M]")
    if (
        t.ndim != 1
        or fold not in range(len(SEEDS))
        or (month.astype("datetime64[Y]") != np.datetime64("2024")).any()
        or len(np.unique(month)) != 12
        or len(np.unique(t)) != 12
        or not np.all(np.unique(t, return_counts=True)[1] == data.N)
    ):
        raise ValueError("Need twelve complete monthly 2024 launches")
    hold = month.astype("i8") % 3 == fold
    return np.flatnonzero(~hold), np.flatnonzero(hold)


class Detector(nn.Module):
    def __init__(self, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unregistered native detector")
        self.start = nn.Conv2d(CHANNELS, WIDTH, 1)
        rates = (1, 1, 1) if arm == "local" else (1, 2, 4)
        self.blocks = nn.ModuleList(
            nn.Conv2d(WIDTH, WIDTH, 3, padding=r, dilation=r) for r in rates
        )
        self.dropout = nn.Dropout2d(0.08)
        self.head = nn.Conv2d(WIDTH, len(LABELS), 1)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.copy_(torch.tensor(BIAS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (CHANNELS, 32, 32):
            raise ValueError("Expected a batch of 12 km maps")
        h = self.start(x)
        for layer in self.blocks:
            h = h + self.dropout(F.silu(layer(F.silu(h))))
        return self.head(F.silu(h))


def pairs(y: np.ndarray, rng: np.random.Generator) -> tuple:
    """Sample within one site and valid hour in proportion to measured counts.

    Each task samples a uniform wet pixel and a uniform clear pixel with
    replacement. Missing targets and single-state scenes get zero weight.
    """
    if (
        y.ndim != 4
        or y.shape[1:] != (32, 32, 6)
        or y.dtype != np.uint8
        or (y[..., 1::2] > y[..., ::2]).any()
        or (y > 16).any()
    ):
        raise ValueError("Need 4 by 4 measured counts")
    n = len(y)
    wet = y[..., 1::2]
    clear = y[..., ::2] - wet
    pools = np.stack((wet, clear), -1).reshape(n, 1024, 3, 2).transpose(0, 2, 3, 1)
    cumulative = pools.reshape(n * 6, 1024).cumsum(axis=1, dtype="i4")
    totals = cumulative[:, -1]
    ok = (totals.reshape(n, 3, 2) > 0).all(2)
    ids = np.zeros((n * 6, SAMPLES), dtype="i8")
    u = rng.random(ids.shape)
    for i in np.flatnonzero(totals > 0):
        ids[i] = np.searchsorted(cumulative[i], u[i] * totals[i], side="right")
    return ids.reshape(n, 3, 2, SAMPLES), ok.astype("f")


def counts(
    z: torch.Tensor, y: torch.Tensor, idx: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """Per-scene sufficient statistics. Count likelihood over measured pixels."""
    if (
        z.shape != (len(y), 3, 32, 32)
        or y.shape != (len(z), 6, 32, 32)
        or idx.shape != (len(z), 3, 2, SAMPLES)
        or valid.shape != z.shape[:2]
    ):
        raise ValueError("Unaligned logits and counts")
    n = y[:, ::2]
    wet = y[:, 1::2]
    p = z.sigmoid()
    loss = F.softplus(z) * n - wet * z
    err = (1.0 - p).square() * wet + p.square() * (n - wet)
    flat = z.flatten(2)
    a, b = flat.gather(2, idx[:, :, 0]), flat.gather(2, idx[:, :, 1])
    rank = F.softplus(b - a).mean(2) * valid
    return torch.stack(
        [n.sum((2, 3)), loss.sum((2, 3)), err.sum((2, 3)), valid, rank], 2
    )


def objective(totals: torch.Tensor, arm: str) -> torch.Tensor:
    weight = RANK if arm != "likelihood" else 0.0
    n, loss, _, eligible, rank = totals.sum(0).unbind(1)
    loss = loss / n.clamp(min=1) + weight * rank / eligible.clamp(min=1)
    return sum(v * w for v, w in zip(loss.unbind(0), WEIGHTS, strict=True))


def selection(stats: np.ndarray, h: np.ndarray) -> dict:
    if (
        stats.shape != (len(h), 3, 5)
        or not np.isfinite(stats).all()
        or not ((h >= 13) & (h <= 60)).all()
    ):
        raise ValueError("Incorrect selection rows")
    result = {}
    score = 0.0
    for band, part, w in (("earlier", h < 36, 0.3), ("late", h >= 36, 0.7)):
        n, loss, err, count, rank = stats[part].sum(0, dtype="d").T
        if np.any(n <= 0) or np.any(count <= 0):
            raise ValueError("Missing scoring scenes")
        result[band] = {
            "brier": (err / n).tolist(),
            "nll": (loss / n).tolist(),
            "ranking": (rank / count).tolist(),
        }
        score += w * np.dot(WEIGHTS, loss / n + RANK * rank / count)
    return {**result, "objective": float(score)}
