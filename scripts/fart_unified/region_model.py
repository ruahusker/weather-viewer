"""Separate mesoscale coverage from relative placement at a fixed forecast hour.

Targets are measured direct radar counts. No measurement masks are passed to
the model. Training evaluates 11- and 33-cell squares on the 3 km lattice at
every fourth center. The independent report still uses every eligible center.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_unified import features, forecast, risk

SIDE = 32
CELLS = 8
COUNT = (SIDE // CELLS) ** 2
PIXELS = CELLS**2
INPUT = (
    *risk.COLUMNS,
    features.WX.index("steer_x"),
    features.WX.index("steer_y"),
    features.WX.index("change_pressure"),
    features.WX.index("elevation"),
)
GEO = 8
CONTEXT = len(INPUT) + len(forecast.NAMES) + 1
TOTAL = CONTEXT + GEO
VARIANTS = ("plain", "rank", "scale", "wide", "terrain", "both")
SEEDS = (36607, 36629, 36637)
WIDTH = 24
SHIFTS = (1, 8, 11, 26, 33, 51)


def weather(x: np.ndarray, p: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if (
        x.shape[:3] != (len(p), 32, 32)
        or valid.shape != (len(p), 128, 128)
        or valid.dtype != bool
        or p.shape[1:] != (32, 32, len(forecast.NAMES))
    ):
        raise ValueError("Invalid geographic grid")
    forecast.check(p)
    a = risk.pool(valid)
    out = np.concatenate([p, a[..., None], x[..., INPUT]], -1)
    if not np.isfinite(out).all() or out.shape[-1] != CONTEXT:
        raise ValueError("Bad weather channels")
    return out.astype("f2")


def targets(y: np.ndarray) -> np.ndarray:
    """Compress the three possible target states into one byte per pixel."""
    if y.shape[1:] != (128, 128) or np.isinf(y).any():
        raise ValueError("Invalid reflectivity")
    return np.where(np.isfinite(y), 1 + (y >= 20).astype("u1"), 0).astype("u1")


def tiles(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3 or x.shape[1:] != (SIDE, SIDE):
        raise ValueError("Grid required")
    d = SIDE // CELLS
    return x.reshape(-1, d, CELLS, d, CELLS).transpose(2, 3).reshape(-1, COUNT, PIXELS)


def grouped(x: torch.Tensor) -> torch.Tensor:
    return tiles(x).sum(-1).reshape(-1, SIDE // CELLS, SIDE // CELLS)


def odds(p: torch.Tensor) -> torch.Tensor:
    v = p.clamp(0.0002, 0.9998)
    return v.log() - torch.log1p(-v)


def priors(x: torch.Tensor) -> tuple:
    # Separate point and 96 km wet-coverage priors.
    p = x[:, 1]
    available = x[:, len(forecast.NAMES)]
    mass = grouped(available)
    q = grouped(p * available) / mass.clamp_min(0.01)
    return odds(p), odds(q)


class Rank(nn.Module):
    """Two forecasts share context. Their final scores can be calibrated separately."""

    def __init__(self, variant: str) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("Unexpected forecast arm")
        self.variant = variant
        self.use_terrain = variant in ("terrain", "both")
        scale = (1, 2, 3) if variant in ("wide", "both") else (1, 1, 1)
        self.input = nn.Conv2d(TOTAL, WIDTH, 1)
        self.blocks = nn.ModuleList(
            [nn.Conv2d(WIDTH, WIDTH, 3, padding=d, dilation=d) for d in scale]
        )
        self.out = nn.Conv2d(WIDTH, 2, 1)
        self.drop = nn.Dropout2d(0.06)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> tuple:
        if x.ndim != 4 or x.shape[1:] != (TOTAL, SIDE, SIDE):
            raise ValueError("Unaligned forecasts")
        point, region = priors(x)
        if not self.use_terrain:
            x = torch.cat((x[:, :CONTEXT], torch.zeros_like(x[:, CONTEXT:])), 1)
        a = F.silu(self.input(x))
        for conv in self.blocks:
            a = a + self.drop(F.silu(conv(a)))
        scores = self.out(a)
        area = x[:, len(forecast.NAMES)]
        z = grouped(scores[:, 1] * area) / grouped(area).clamp_min(0.01)
        return point + 2 * torch.tanh(scores[:, 0]), region + 2 * torch.tanh(z)


def pair_loss(
    z: torch.Tensor, counts: torch.Tensor, hits: torch.Tensor, offset: int
) -> torch.Tensor:
    """Pair one wet and one clear measurement in the same issue/hour/96 km square.

    Across minibatches cycle through distinct directions. Use the measured
    counts in each 12 km block, so missing cells cannot be ranked as quiet.
    """
    if not 0 < offset < PIXELS:
        raise ValueError("Choose a distinct cell")
    logits = tiles(z)
    h = tiles(hits)
    quiet = tiles(counts - hits)
    a = logits - torch.roll(logits, offset, -1)
    weight = h * torch.roll(quiet, offset, -1)
    other = quiet * torch.roll(h, offset, -1)
    return (F.softplus(-a) * weight + F.softplus(a) * other).sum() / (
        weight + other
    ).sum().clamp_min(1)


def patches(x: torch.Tensor, width: int) -> torch.Tensor:
    if x.ndim != 4 or x.shape[2:] != (128, 128) or width not in (11, 33):
        raise ValueError("Expected 33 or 99 km windows")
    a = width // 2
    # First center at 2, last at 126, with constant-zero padding outside.
    tmp = F.pad(x, (a - 2, a + 2, 0, 0))
    tmp = F.avg_pool2d(tmp, (1, width), stride=(1, 4))
    tmp = F.pad(tmp, (0, 0, a - 2, a + 2))
    return F.avg_pool2d(tmp, (width, 1), stride=(4, 1))


def sums(
    p: torch.Tensor, valid: torch.Tensor, wet: torch.Tensor, width: int
) -> torch.Tensor:
    """FSS numerator/denominator. Ignore windows with less than 90% observations."""
    if (
        p.shape != (len(wet), 32, 32)
        or valid.shape != wet.shape
        or wet.shape[1:] != (128, 128)
    ):
        raise ValueError("Bad FSS shapes")
    high = F.interpolate(p[:, None], scale_factor=4, mode="nearest")[:, 0]
    mass, forecast_frac, obs_frac = patches(
        torch.stack((valid, valid * high, wet), 1), width
    ).unbind(1)
    include = ((mass >= 0.90) & (valid[:, 2::4, 2::4] > 0)).float()
    w = include / mass.clamp_min(0.9).square()
    return torch.stack(
        [
            (2 * w * forecast_frac * obs_frac).sum((1, 2)),
            (w * (forecast_frac.square() + obs_frac.square())).sum((1, 2)),
        ],
        1,
    )


def window_loss(
    p: torch.Tensor, valid: torch.Tensor, wet: torch.Tensor, width: int
) -> torch.Tensor:
    c, s = sums(p, valid, wet, width).sum(0)
    return 1.0 - c / s.clamp_min(1.0e-6)


def compact(y: torch.Tensor) -> tuple:
    if y.ndim != 3 or y.shape[1:] != (128, 128):
        raise ValueError("Expected native target")
    mask = (y > 0).float()
    event = (y > 1).float()
    n, h = F.avg_pool2d(torch.stack((mask, event), 1), 4, 4).unbind(1)
    return mask, event, n * 16, h * 16


def objective(output: tuple, y: torch.Tensor, variant: str, shift: int) -> torch.Tensor:
    z, r = output
    if variant not in VARIANTS:
        raise ValueError("Unregistered loss")
    mask, event, area, hits = compact(y)
    total = area.sum().clamp_min(1)
    point = (area * F.softplus(z) - hits * z).sum() / total
    count = (grouped(area) * F.softplus(r) - grouped(hits) * r).sum() / total
    result = point + 0.5 * count
    if variant != "plain":
        result = result + 0.025 * pair_loss(z, area, hits, shift)
    if variant not in ("plain", "rank"):
        p = z.sigmoid()
        result = result + 0.025 * (
            window_loss(p, mask, event, 11) + window_loss(p, mask, event, 33)
        )
    return result


def stats(output: tuple, y: torch.Tensor) -> torch.Tensor:
    z, r = output
    mask, event, n, h = compact(y)
    point = z.sigmoid()
    region = r.sigmoid()
    a = grouped(n)
    b = grouped(h)
    results = torch.stack(
        [
            v.sum((1, 2))
            for v in [
                n,
                h,
                point * n,
                (point.square() * n + (1 - 2 * point) * h),
                a * (region - b / a.clamp_min(1)).square(),
            ]
        ],
        1,
    )
    return torch.cat(
        [results, sums(point, mask, event, 11), sums(point, mask, event, 33)], 1
    )
