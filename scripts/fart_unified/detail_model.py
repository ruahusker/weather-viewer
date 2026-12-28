"""Lightweight recovery of native echo detail from earlier FART forecasts.

The only numerical inputs are two original same-launch 3 km forecasts and
the clock. Radar states are loss targets. The predicted endpoint marginal is
shared by the one- and two-hour joint distributions. Inference needs no
realized prior state.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_unified import lagged

ARMS = ("coarse", "detail")
STRIDE = 4
WIDTH = 32
CLOCK = 5
SUMMARY = 11
SUBPIXELS = 4 * STRIDE**2
N = SUMMARY + CLOCK + SUBPIXELS
OUTPUTS = 5


def clock(t: np.ndarray, lead: np.ndarray) -> np.ndarray:
    """Valid time of day, annual phase and forecast horizon."""
    if (
        t.shape != lead.shape
        or lead.ndim != 1
        or not np.issubdtype(t.dtype, np.integer)
        or not np.issubdtype(lead.dtype, np.integer)
        or not ((lead >= 15) & (lead <= 60)).all()
    ):
        raise ValueError("Expected integer F15–60 times")
    valid = t + lead
    date = valid.astype("datetime64[h]")
    year = date.astype("datetime64[Y]")
    start = year.astype("datetime64[h]").astype("i8")
    stop = (year + 1).astype("datetime64[h]").astype("i8")
    phase = 2 * np.pi * (valid - start) / (stop - start)
    daily = 2 * np.pi * (valid % 24) / 24
    return np.stack(
        (lead / 30 - 1, np.cos(daily), np.sin(daily), np.cos(phase), np.sin(phase)), 1
    ).astype("f")


def features(x: torch.Tensor, when: torch.Tensor, arm: str) -> torch.Tensor:
    if (
        arm not in ARMS
        or x.ndim != 4
        or x.shape[1:] != (2, 128, 128)
        or when.shape != (len(x), CLOCK)
        or x.dtype != torch.float32
        or when.dtype != torch.float32
    ):
        raise ValueError("Need two paired forecasts and a clock")
    known = x != lagged.UNKNOWN
    intensity = torch.where(known, x, 0.0)
    dbz = (intensity / 160.0).clamp(max=1.5)
    wet = (intensity >= 80).float()
    values = torch.cat(
        (
            known[:, :1].float(),
            dbz,
            (intensity >= 20).float(),
            wet,
            (intensity >= 140).float(),
        ),
        1,
    )
    mean = F.avg_pool2d(values, STRIDE)
    maximum = F.max_pool2d(dbz, STRIDE)
    clock_grid = when[:, :, None, None].expand(-1, -1, 32, 32)
    detail = F.pixel_unshuffle(torch.cat((dbz, wet), 1), STRIDE)
    detail = detail.reshape(len(x), 4, STRIDE**2, 32, 32)
    anomaly = detail - detail.mean(2, keepdim=True)
    anomaly = anomaly.reshape(len(x), SUBPIXELS, 32, 32)
    if arm == "coarse":
        anomaly = torch.zeros_like(anomaly)
    return torch.cat((mean, maximum, clock_grid, anomaly), 1)


class Joint(nn.Module):
    """Two forecasts and one endpoint, with 180 km of local context."""

    def __init__(self, arm: str):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown control")
        self.arm = arm
        self.start = nn.Conv2d(N, WIDTH, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.SiLU(), nn.Conv2d(WIDTH, WIDTH, 3, padding=d, dilation=d))
            for d in (1, 2, 3, 1)
        )
        self.head = nn.Conv2d(WIDTH, OUTPUTS * STRIDE**2, 1)
        # Infrequent wet endpoints, with a common initialization for all offsets.
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.reshape(OUTPUTS, -1).copy_(
                torch.tensor([-3.2, -3.6, -4.0, -0.8, -0.2])[:, None]
            )

    def forward(self, prior: torch.Tensor, when: torch.Tensor) -> torch.Tensor:
        y = self.start(features(prior, when, self.arm))
        for block in self.blocks:
            y = y + block(y)
        return F.pixel_shuffle(self.head(F.silu(y)), STRIDE)


def marginals(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """P(current), P(earlier), P(both), in lag order 2, 1."""
    if z.ndim != 4 or z.shape[1] != OUTPUTS:
        raise ValueError("Bad state logits")
    current, if_clear, if_wet = z.sigmoid().split((1, 2, 2), 1)
    both = current * if_wet
    return current, (1 - current) * if_clear + both, both


def objective(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Censored direct endpoint likelihood plus conditional earlier observations."""
    if z.ndim != 4 or z.shape[1] != OUTPUTS or y.shape != (len(z), 3, *z.shape[2:]):
        raise ValueError("Misaligned training states")
    end = y[:, 2:3]
    earlier = y[:, :2]
    support = (end > 0).float()
    pair = support * (earlier > 0).float()
    loss = F.binary_cross_entropy_with_logits(
        z[:, :1], (end == 2).float(), reduction="none"
    )
    conditional = torch.where(end == 2, z[:, 3:5], z[:, 1:3])
    joint = F.binary_cross_entropy_with_logits(
        conditional, (earlier == 2).float(), reduction="none"
    )
    return (loss * support).sum() / support.sum().clamp(min=1) + 0.5 * (
        joint * pair
    ).sum() / pair.sum().clamp(min=1)
