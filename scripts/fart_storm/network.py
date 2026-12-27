"""Learn development, continuation, transport and conditional intensity.

Two learned transition tables distinguish a change over a fixed pixel from
change along the forecast steering wind. At inference both previous states
are probability distributions inferred from weather. No radar teacher input.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_storm import signals, targets

# Columns 0:4 hold current 20, weak given <20, strong given >=20, excess.
# Then two transition heads, each with three previous state logits and
# three conditional wet logits given clear, weak or active earlier echoes.
OUTPUT = 16
NAMES = (
    "p5",
    "p20",
    "p35",
    "strength",
    "fixed_start",
    "fixed_growth",
    "fixed_continuation",
    "fixed_exit",
    "flow_start",
    "flow_growth",
    "flow_continuation",
    "flow_exit",
    "local_from_clear",
    "local_from_weak",
    "local_keep",
    "along_from_clear",
    "along_from_weak",
    "along_keep",
    "direct",
)
TRANSITIONS = (4, 10)
PRIOR = (
    -2.95,
    -2.55,
    -2.1,
    -0.8,
    0.0,
    -2.6,
    -2.9,
    -3.7,
    -1.65,
    -0.3,
    0.0,
    -2.6,
    -2.9,
    -3.9,
    -1.6,
    -0.15,
)


def stack(n: int, m: int, kernel: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(n, m, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(m),
        nn.SiLU(),
    )


class Block(nn.Module):
    def __init__(self, width: int, drop: float = 0.0) -> None:
        super().__init__()
        self.layer = nn.Sequential(
            stack(width, width),
            nn.Dropout2d(drop),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )
        nn.init.constant_(self.layer[-1].weight, 0.4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.layer(x))


class Development(nn.Module):
    """Dense multi-scale predictor. Subsample only after the native branch."""

    def __init__(
        self, physics: bool = True, width: int = 24, drop: float = 0.08
    ) -> None:
        super().__init__()
        self.physics = physics
        self.native = nn.Sequential(stack(signals.WIDTH, width, 1), Block(width))
        self.near = nn.Sequential(
            nn.AvgPool2d(2), stack(width, width + 8), Block(width + 8, drop)
        )
        self.wide = nn.Sequential(
            nn.AvgPool2d(2),
            stack(width + 8, width + 16),
            Block(width + 16, drop),
            Block(width + 16, drop),
        )
        self.fuse = nn.Sequential(
            stack(3 * width + 24, width, 1),
            Block(width, drop),
            nn.Conv2d(width, OUTPUT, 1),
        )
        nn.init.normal_(self.fuse[-1].weight, std=0.04)
        nn.init.zeros_(self.fuse[-1].bias)
        self.register_buffer("bias", torch.tensor(PRIOR)[None, :, None, None])
        active = torch.ones(signals.WIDTH)
        if not physics:
            active[signals.WIDTH_WX :] = 0.0
        self.register_buffer("active", active[None, :, None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            x.ndim != 4
            or x.shape[1] != signals.WIDTH
            or x.shape[-1] % 4
            or x.shape[-2] % 4
        ):
            raise ValueError("Invalid native grid")
        z = self.native(x * self.active)
        low = self.near(z)
        broad = self.wide(low)
        size = z.shape[2:]
        up = [
            F.interpolate(a, size=size, mode="bilinear", align_corners=False)
            for a in (low, broad)
        ]
        return self.bias + self.fuse(torch.cat([z, *up], dim=1))


def tables(raw: torch.Tensor) -> tuple:
    """Return earlier state and probability of >=20 dBZ given that state."""
    return tuple(
        (torch.softmax(raw[:, i : i + 3], dim=1), torch.sigmoid(raw[:, i + 3 : i + 6]))
        for i in TRANSITIONS
    )


def prediction(raw: torch.Tensor) -> torch.Tensor:
    direct, weak, strong, intensity = torch.sigmoid(raw[:, :4]).unbind(dim=1)
    now = []
    events = []
    rates = []
    for prev, cond in tables(raw):
        joint = prev * cond
        now.append(joint.sum(dim=1))
        events.extend(joint.unbind(dim=1))
        events.append(prev[:, 2] * (1.0 - cond[:, 2]))
        rates.extend(cond.unbind(dim=1))
    p = 0.50 * direct + 0.25 * (now[0] + now[1])
    return torch.stack(
        [
            p + (1.0 - p) * weak,
            p,
            p * strong,
            20.0 + 25.0 * intensity,
            *events,
            *rates,
            direct,
        ],
        dim=1,
    )


def binary(
    logit: torch.Tensor, area: torch.Tensor, positive: torch.Tensor
) -> torch.Tensor:
    """Cross entropy of fractional labels, including fractional measurement support."""
    return area * F.softplus(logit) - positive * logit


def loss(raw: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if (
        y.shape[1] != len(targets.NAMES)
        or raw.shape[1] != OUTPUT
        or raw.shape[0] != y.shape[0]
        or raw.shape[2:] != y.shape[2:]
    ):
        raise ValueError("Unmatched targets")
    ok, weak, wet, core, excess = y[:, :5].unbind(dim=1)
    occurrence = binary(raw[:, 0], ok, wet)
    lower = binary(raw[:, 1], ok - wet, weak - wet)
    upper = binary(raw[:, 2], wet, core)
    intensity = binary(raw[:, 3], wet, excess)
    total = occurrence + 0.45 * lower + 0.85 * upper + 0.55 * intensity
    # Proper area-weighted training keeps clear cases, with no dependence
    # on the old support or occurrence of an echo in a given sequence.
    for j, i in enumerate(TRANSITIONS):
        k = 5 + j * 6
        prev = y[:, k : k + 3]
        state = -(prev * F.log_softmax(raw[:, i : i + 3], dim=1)).sum(dim=1)
        hit = binary(raw[:, i + 3 : i + 6], prev, y[:, k + 3 : k + 6]).sum(dim=1)
        total = total + 0.32 * state + 0.76 * hit
    return total.sum() / ok.sum().clamp_min(1.0)


def parameters(net: nn.Module) -> int:
    return sum(math.prod(t.shape) for t in net.parameters() if t.requires_grad)
