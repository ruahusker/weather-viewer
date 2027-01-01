"""Predict the evolution of Pacific water-vapor and infrared imagery.

Only measured GOES brightness temperatures and their optical flow enter this
network. The three outputs are sensor forecasts, never radar observations.
Grid rows increase northward and motion is in the same satellite image axes.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

WEST = (slice(32, 160), slice(24, 168))
OBS = (0, 2, 4)  # C08, C10, C13
MEAN = (236.0, 245.0, 253.0, 250.0, 273.0, 271.0)
STD = (8.0, 10.0, 12.0, 12.0, 18.0, 18.0)
# Score where the forecast has upstream context, including open water.
VIEW = (slice(8, -8), slice(44, -6))
VERSION = "r38-goes-12-v1"


def brightness(raw: Tensor) -> Tensor:
    """Normalize uint8 CMI, treating zero as unavailable, never as a cold cloud."""
    bt = 190.0 + (raw.float() - 1) * 0.55
    mean = bt.new_tensor(MEAN)[None, :, None, None]
    scale = bt.new_tensor(STD)[None, :, None, None]
    return torch.where(raw > 0, ((bt - mean) / scale).clamp(-6, 6), 0.0)


def velocity(raw: Tensor) -> Tensor:
    """Confidence-weighted cloud motion in 21 km grid cells per hour."""
    motion = torch.where(raw[:, :8] > 0, (raw[:, :8].float() - 128) * (85 / 127), 0.0)
    confidence = ((raw[:, 8:9].float() - 1) / 254).clamp(0, 1)
    # Cloud-top motion and the lower WV channel carry more weight here.
    drift = (
        motion[:, :2] + motion[:, 2:4] + 2 * motion[:, 4:6] + 3 * motion[:, 6:8]
    ) / 7
    numerator = F.avg_pool2d(drift * confidence, 9, 1, 4)
    weight = F.avg_pool2d(confidence, 9, 1, 4)
    return (numerator / weight.clamp_min(0.07)).clamp(-40, 40) * (3.6 / 21)


def trace(x: Tensor, uv: Tensor, hours: float) -> Tensor:
    """Back-trace through the spatially varying flow, sampling the source once."""
    b, _, h, w = x.shape
    ys = torch.linspace(-1, 1, h, device=x.device)
    xs = torch.linspace(-1, 1, w, device=x.device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([xx, yy], 2)[None].expand(b, -1, -1, -1)
    n = max(1, math.ceil(abs(hours) / 2))
    dxy = (
        uv
        * uv.new_tensor([2 / (w - 1), 2 / (h - 1)])[None, :, None, None]
        * (hours / n)
    )
    for _ in range(n):
        delta = F.grid_sample(dxy, grid, align_corners=True, padding_mode="border")
        grid = grid - delta.permute(0, 2, 3, 1)
    return F.grid_sample(x, grid, align_corners=True, padding_mode="zeros")


def fields(ir: Tensor, flow: Tensor, clock: Tensor) -> Tensor:
    """Construct a direct persistence and transport baseline plus measured context."""
    ir_n = brightness(ir)
    seed = ir_n[:, OBS]
    motion = velocity(flow)
    turns = torch.where(
        flow[:, :8] > 0, (flow[:, :8].float() - 128) * (85 / 127 / 25), 0.0
    )
    conf = ((flow[:, 8:9].float() - 1) / 254).clamp(0, 1)
    extra = clock[..., None, None].expand(-1, -1, *seed.shape[-2:])
    return torch.cat(
        [
            seed,
            trace(seed, motion, 12),
            trace(seed, motion, 6),
            ir_n[:, (1, 3, 5)],
            turns,
            conf,
            extra,
        ],
        1,
    )


def block(c: int, d: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c, d, 3, stride, padding=dilation, dilation=dilation, bias=False),
        nn.GroupNorm(4, d),
        nn.SiLU(),
    )


class CloudEvolution(nn.Module):
    """Estimate 12 h brightness and the probability of cold and dry signatures."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Sequential(block(24, 24, 2), block(24, 24))
        self.b = nn.Sequential(block(24, 32, 2), block(32, 32))
        self.c = nn.Sequential(
            block(32, 48, 2), block(48, 48, dilation=2), block(48, 48, dilation=3)
        )
        self.d = nn.Sequential(block(80, 32), block(32, 32))
        self.e = nn.Sequential(block(56, 24), block(24, 24), nn.Conv2d(24, 5, 1))

    def forward(self, x: Tensor) -> Tensor:
        a = self.a(x)
        b = self.b(a)
        c = self.c(b)
        d = self.d(
            torch.cat([F.interpolate(c, size=b.shape[-2:], mode="nearest"), b], 1)
        )
        e = self.e(
            torch.cat([F.interpolate(d, size=a.shape[-2:], mode="nearest"), a], 1)
        )
        return F.interpolate(e, size=x.shape[-2:], mode="bilinear", align_corners=False)


def load(path: Path) -> CloudEvolution:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["version"] != VERSION:
        raise ValueError("Wrong GOES evolution checkpoint")
    net = CloudEvolution()
    net.load_state_dict(ck["model"])
    return net.eval()


def clock_fields(hours: Tensor) -> Tensor:
    t = hours.float()
    theta = t * (2 * math.pi / (24 * 365.2425))
    return torch.stack(
        [torch.cos(theta), torch.sin(theta), torch.cos((t % 24) * math.pi / 12)], 1
    )
