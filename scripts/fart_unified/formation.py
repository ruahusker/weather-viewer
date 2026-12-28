"""Forecast the support for new echoes before the frozen FART generator.

No map intensities or radar targets enter the head. It only sees the
forecast atmosphere, matched three-head probabilities, and the fraction
where the pre-existing physical dry envelope equals zero. Pulse targets
are trained separately from rain presence. All cases in a launch share
the same calibration fold.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_unified import features, forecast, patches, risk

SEEDS = (55643, 55661, 55667)
ARMS = ("weather", "point", "mean", "tail")
MODES = (*ARMS, "rotated")
TARGETS = ("no_support", "onset", "wet")
WX = (
    "pop",
    "rate",
    "thunder",
    "p20",
    "p35",
    "depression",
    "shear",
    "unstable",
    "rh700",
    "rh850",
    "rh500",
    "omega700",
    "change_pop",
    "change_rate",
    "change_dew",
    "change_rh850",
    "change_rh700",
    "change_omega700",
    "lead",
    "local_sin",
    "local_cos",
)
INPUT = tuple(features.WX.index(k) for k in WX)
BASE = len(WX) + 2 + len(forecast.NAMES)
AUX = patches.WIDTH + len(patches.DRIVERS) * 2
WIDTH = BASE + AUX


def base(x: np.ndarray, p: np.ndarray, dry: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n = len(x)
    if (
        p.shape != (n, 32, 32, len(forecast.NAMES))
        or x.shape[:3] != (n, 32, 32)
        or dry.shape != mask.shape
        or mask.shape != (n, 128, 128)
        or dry.dtype != bool
        or mask.dtype != bool
    ):
        raise ValueError("Mismatched native forecast inputs")
    forecast.check(p)
    area = risk.pool(mask)
    blocked = risk.pool(dry & mask) / np.maximum(area, 0.01)
    v = np.concatenate((p, blocked[..., None], area[..., None], x[..., INPUT]), -1)
    if v.shape[-1] != BASE or not np.isfinite(v).all():
        raise ValueError("Invalid pre-generator weather")
    return v.astype("f2")


def change(x: np.ndarray) -> np.ndarray:
    """Take present and trailing features without using the next forecast."""
    if (
        x.ndim != 6
        or x.shape[1:] != (5, 3, 32, 32, patches.WIDTH)
        or not np.isfinite(x).all()
    ):
        raise ValueError("Five physical states required")
    n = len(x) * 3
    current = x[:, 2:].astype("f")
    previous = x[:, :3].astype("f")
    m = len(patches.DRIVERS)
    sel = np.r_[0:m, m : 2 * m]
    shared = (current[..., -1:] > 0) & (previous[..., -1:] > 0)
    z = np.concatenate(
        (current, np.where(shared, current[..., sel] - previous[..., sel], 0.0)), -1
    )
    return z.reshape(n, 3, 32, 32, AUX).astype("f2")


def join(core: np.ndarray, summaries: np.ndarray, arm: str) -> np.ndarray:
    if (
        arm not in MODES
        or summaries.shape != (len(core), 3, 32, 32, AUX)
        or core.shape[1:] != (32, 32, BASE)
    ):
        raise ValueError("Unmatched experiment")
    part = summaries[:, 0]
    if arm == "weather":
        part = np.zeros_like(part)
    elif arm == "rotated":
        # Swap complete histories wherever both footprints have physical support.
        a = summaries[:, 2]
        rev = a[:, ::-1, ::-1]
        ok = (a[..., patches.WIDTH - 1] > 0) & (rev[..., patches.WIDTH - 1] > 0)
        part = np.where(ok[..., None], rev, a)
    else:
        part = summaries[:, patches.VARIANTS.index(arm)]
    return np.concatenate((core, part), -1)


def supervision(
    y: np.ndarray, dry: np.ndarray, mask: np.ndarray, h: np.ndarray, s: np.ndarray
) -> np.ndarray:
    """Counts in 4 × 4 squares. Unseen and non-consecutive rows never mean clear."""
    if (
        y.shape != dry.shape
        or mask.shape != dry.shape
        or y.shape != (len(h), 128, 128)
        or np.isinf(y).any()
        or dry.dtype != bool
        or mask.dtype != bool
        or len(h) % 3 != 0
        or s.shape != h.shape
        or not np.all(np.diff(h.reshape(-1, 3), axis=1) == 1)
        or not (s.reshape(-1, 3) == s[::3, None]).all()
    ):
        raise ValueError("Unaligned three-hour supervision")
    ok = np.isfinite(y) & mask
    wet = ok & (y >= 20)
    closed = ok & dry
    start = np.zeros_like(ok)
    start[1:] = closed[1:] & ok[:-1] & ~wet[:-1]
    start[::3] = False
    groups = [closed, start, ok]
    counts = [risk.pool(v) * 16 for a in groups for v in (a, a & wet)]
    return np.stack(counts, -1).astype("u1")


def logit(p: torch.Tensor) -> torch.Tensor:
    q = p.clamp(0.001, 0.999)
    return q.log() - torch.log1p(-q)


class Support(nn.Module):
    """Bounded odds residuals share a small 36 km neighborhood."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(WIDTH, 24, 1),
            nn.SiLU(),
            nn.Conv2d(24, 16, 3, padding=1),
            nn.SiLU(),
            nn.Dropout2d(0.08),
            nn.Conv2d(16, len(TARGETS), 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != WIDTH:
            raise ValueError("Incomplete channels")
        prior = logit(x[:, 1:2])
        return prior + 1.6 * torch.tanh(self.body(x))


def loss(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if z.shape != y[:, ::2].shape or y.shape[1] != len(TARGETS) * 2:
        raise ValueError("Bad training target")
    n, hits = y[:, ::2], y[:, 1::2]
    area = n.sum((0, 2, 3)).clamp_min(1)
    bce = (n * F.softplus(z) - hits * z).sum((0, 2, 3)) / area
    return 0.60 * bce[0] + 0.25 * bce[1] + 0.15 * bce[2]


def totals(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    p = z.sigmoid()
    n, hits = y[:, ::2], y[:, 1::2]
    error = n * p.square() + (1 - 2 * p) * hits
    return torch.stack([v.sum((2, 3)) for v in (n, hits, n * p, error)], -1)


def modify(
    p: np.ndarray, wet: np.ndarray, dry: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Conservative confidence update at 12 km. Adjust only where dry support occurs."""
    forecast.check(p)
    if (
        wet.shape != p.shape[:-1]
        or p.shape[1:3] != (32, 32)
        or mask.shape != dry.shape
        or mask.shape != (len(p), 128, 128)
        or mask.dtype != bool
        or dry.dtype != bool
        or not np.all((wet >= 0) & (wet <= 1))
    ):
        raise ValueError("Invalid formation guidance")
    out = p.astype("f")
    frac = risk.pool(dry & mask) / np.maximum(risk.pool(mask), 0.01)
    out[..., 1] += 0.5 * frac * (wet - out[..., 1])
    out[..., 1] = np.clip(out[..., 1], out[..., 2], out[..., 0])
    forecast.check(out)
    return out
