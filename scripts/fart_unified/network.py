"""A single forecast with a shared spatial encoder and overlapping storm specialists."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_unified import arrays, features, local

SWITCHES = ((4.0, 8.0), (15.0, 21.0))
RANGES = ("short", "middle", "long")
OUTPUTS = ("clear", "weak", "wet", "strong", "organized", "develop", "persist")
SOURCES = ("weather", "sky", "observed", "radar", "surface", "satellite")
WX = len(features.WX)
LAND = WX + len(features.SURF)
SKY = LAND + len(features.ABI)
TOTAL = len(arrays.CHANNELS)
N = len(OUTPUTS)


def sensor_mask(name: str) -> np.ndarray:
    """Equal parameter counts across ablations. Never change width or example order."""
    if name not in SOURCES:
        raise ValueError("Unspecified ablation")
    mask = np.zeros(TOTAL, "f")
    mask[:WX] = 1
    if name in ("surface", "sky", "observed"):
        mask[WX:LAND] = 1
    if name in ("satellite", "sky", "observed"):
        mask[LAND:SKY] = 1
    if name in ("radar", "observed"):
        mask[SKY:] = 1
    return mask


def routing(lead: torch.Tensor) -> torch.Tensor:
    """Smooth probability transitions with zero slope at each overlap endpoint."""
    first, last = [
        ((lead.float() - start) / (end - start)).clamp(0, 1) for start, end in SWITCHES
    ]
    first = first * first * (3 - 2 * first)
    last = last * last * (3 - 2 * last)
    return torch.stack((1 - first, first - last, last), -1)


def layer(width: int, n: int, k: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(width, n, k, padding=k // 2, bias=False), nn.BatchNorm2d(n), nn.SiLU()
    )


class Residual(nn.Module):
    def __init__(self, n: int) -> None:
        super().__init__()
        self.op = nn.Sequential(
            layer(n, n, 3),
            nn.Dropout2d(0.05),
            nn.Conv2d(n, n, 3, padding=1, bias=False),
            nn.BatchNorm2d(n),
        )
        nn.init.constant_(self.op[-1].weight, 0.4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.op(x))


class Storm(nn.Module):
    """Weather at 12 km, mesoscale context at 24 and 48 km, then probability maps."""

    def __init__(
        self, heads: int = 3, source: str = "observed", width: int = 32
    ) -> None:
        super().__init__()
        if heads not in (1, 3) or width % 2:
            raise ValueError("Invalid architecture")
        self.heads = heads
        self.source = source
        self.width = width
        self.register_buffer(
            "mask", torch.from_numpy(sensor_mask(source))[None, :, None, None]
        )
        self.front = nn.Sequential(layer(TOTAL, width, 1), Residual(width))
        self.middle = nn.Sequential(
            nn.AvgPool2d(2), layer(width, width, 3), Residual(width)
        )
        self.wide = nn.Sequential(
            nn.AvgPool2d(2), layer(width, width, 3), Residual(width)
        )
        self.decoder = nn.Sequential(layer(3 * width, width, 1), Residual(width))
        latent = width // 2 * 3
        self.features = layer(width, latent, 1)
        self.output = nn.Conv2d(latent, heads * N, 1, groups=heads)
        with torch.no_grad():
            self.output.bias.copy_(
                torch.tensor([0.0, -1.7, -3.1, -4.6, -2.1, -2.7, -1.0]).repeat(heads)
            )

    def forward(
        self, x: torch.Tensor, lead: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            x.ndim != 4
            or x.shape[1] != TOTAL
            or lead.shape != (x.shape[0],)
            or x.shape[2] % 4
            or x.shape[3] % 4
        ):
            raise ValueError(
                "Expected aligned atmospheric maps and one lead per example"
            )
        a = self.front(x * self.mask)
        b = self.middle(a)
        c = self.wide(b)
        combined = torch.cat(
            [
                a,
                F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False),
                F.interpolate(c, scale_factor=4, mode="bilinear", align_corners=False),
            ],
            1,
        )
        raw = self.output(self.features(self.decoder(combined)))
        gates = routing(lead) if self.heads == 3 else torch.ones_like(lead[:, None])
        # Map the contiguous channels of each specialist to its own distribution.
        batch, _, h, w = raw.shape
        raw = raw.reshape(batch, self.heads, N, h, w)
        each = torch.cat([raw[:, :, :4].softmax(2), raw[:, :, 4:].sigmoid()], 2)
        p = (each * gates[:, :, None, None, None]).sum(1)
        return p, each


def exceedance(p: torch.Tensor) -> torch.Tensor:
    return torch.stack([p[:, 1:4].sum(1), p[:, 2:4].sum(1), p[:, 3]], 1)


def labels(y: torch.Tensor, x: torch.Tensor) -> tuple:
    """Radar class fractions and conditional development in a 36 km square.

    A square is eligible above 75% measured coverage. The state at launch is
    computed from low sweeps independently of the future composite. Radar
    history is used to define the auxiliary targets of every arm identically.
    """
    count = y.float() / 16.0
    mass = count.sum(1, keepdim=True)
    wet = count[:, 2:4].sum(1, keepdim=True)
    neighborhood = F.avg_pool2d(
        torch.cat(
            (
                mass,
                wet,
                x[:, SKY : SKY + 1],
                x[
                    :,
                    SKY + local.CHANNELS.index("echo20") : SKY
                    + local.CHANNELS.index("echo20")
                    + 1,
                ],
            ),
            1,
        ),
        3,
        1,
        1,
    )
    coverage, area, known, old = neighborhood.split(1, dim=1)
    ok = (coverage >= 0.75).float()
    now = (area >= coverage * 0.1).float()
    history = (known >= 0.75).float()
    existing = (old >= known * 0.1).float()
    return (
        count,
        mass,
        now,
        torch.cat((ok, ok * history * (1 - existing), ok * history * existing), dim=1),
    )


def objective(
    p: torch.Tensor,
    parts: torch.Tensor,
    x: torch.Tensor,
    lead: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    target, weight, now, eligible = labels(y, x)
    probs = p[:, :4].clamp_min(1.0e-6)
    likelihood = -(target * probs.log()).sum(1)
    if parts.shape[1] > 1:
        each = -(target[:, None] * parts[:, :, :4].clamp_min(1.0e-6).log()).sum(2)
        # Gentle overlap training for both experts. The combined forecast remains primary.
        auxiliary = (each * routing(lead)[:, :, None, None]).sum(1)
        likelihood = 0.8 * likelihood + 0.2 * auxiliary
    q = p[:, 4:].clamp(1.0e-6, 1 - 1.0e-6)
    event = -(eligible * (now * q.log() + (1 - now) * (1 - q).log())).sum(1)
    loss = (likelihood + 0.14 * event).sum((1, 2))
    emphasize = 1 + 0.35 * (lead >= 36).float()
    return (loss * emphasize).sum() / (
        weight[:, 0].sum((1, 2)) * emphasize
    ).sum().clamp_min(1.0)


def stats(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per case proper scores for model selection. Minimize measured-area mean."""
    count = y.float() / 16
    weight = count.sum(1)
    q = exceedance(p)
    events = torch.stack([count[:, 1:].sum(1), count[:, 2:].sum(1), count[:, 3]], 1)
    brier = (q * q * weight[:, None] + (1 - 2 * q) * events).sum((2, 3))
    ce = -(count * p[:, :4].clamp_min(1.0e-6).log()).sum((1, 2, 3))
    return torch.cat([weight.sum((1, 2))[:, None], brier, ce[:, None]], 1)
