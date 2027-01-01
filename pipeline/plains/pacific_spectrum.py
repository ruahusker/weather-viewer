"""Learn instantaneous radar evidence from two or four measured GOES-West channels.

The network has no access to a forecast, location, radar coverage or a storm
track. It can estimate how much the observed local thermal structure supports
an echo. A second stage is responsible for the future placement of that signal.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

VERSION = "r38-spectral-1"
WEIGHT = (2.0, 4.0, 10.0)


def layer(n: int, m: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(n, m, 3, dilation=dilation, padding=dilation, bias=False),
        nn.BatchNorm2d(m),
        nn.SiLU(),
    )


class Spectral(nn.Module):
    """Native-grid residual contrasts with a parallax-scale receptive field."""

    def __init__(self, *, multiband: bool = False) -> None:
        super().__init__()
        self.channels = 4 if multiband else 2
        self.input = nn.Sequential(layer(self.channels * 3 + 1, 16), layer(16, 16))
        self.mid = nn.Sequential(layer(16, 24, 2), layer(24, 24, 3))
        self.large = nn.Sequential(layer(24, 24, 4), layer(24, 24, 2))
        self.head = nn.Sequential(layer(64, 16), nn.Conv2d(16, 4, 1))
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor([-0.8, -1.5, -2.5, 0.0]))

    def forward(self, x: Tensor) -> Tensor:
        # IR, WV, their difference in Kelvin, and 15/45 km spectral contrasts.
        diff = (x[:, :1] * 18 - x[:, 1:2] * 12) / 12
        a = x - F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
        b = x - F.avg_pool2d(x, 15, 1, 7, count_include_pad=False)
        z = self.input(torch.cat([x, diff, a * 4, b * 2], 1))
        y = self.mid(z)
        return self.head(torch.cat([z, y, self.large(y)], 1))

    def forecast(self, x: Tensor) -> Tensor:
        scores = self(x)
        logw = x.new_tensor([math.log(w) for w in WEIGHT])[None, :, None, None]
        return torch.cat([(scores[:, :3] - logw).sigmoid(), scores[:, 3:4].tanh()], 1)


def load(path: Path, device: str = "cpu") -> Spectral:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["version"] != VERSION:
        raise ValueError("Wrong spectral checkpoint")
    model = Spectral(multiband=ck.get("multiband", False))
    model.load_state_dict(ck["model"])
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("Invalid spectral weights")
    return model.eval().to(device, memory_format=torch.channels_last)


def normalize(src: Tensor) -> Tensor:
    x = src.float()
    if x.shape[1] == 4:
        bt = 190 + (x - 1) * 0.55
        valid = x > 0
        split = torch.where(valid[:, 0] & valid[:, 3], (bt[:, 0] - bt[:, 3]) / 2.5, 0)
        a = torch.where(valid[:, 2], (bt[:, 2] - 236) / 8, 0)
        return torch.cat([normalize(src[:, :2]), a[:, None], split[:, None]], 1)
    if x.shape[1] != 2:
        raise ValueError("Need C13/C10 or C13/C10/C08/C15")
    mean = x.new_tensor([273, 253])[None, :, None, None]
    scale = x.new_tensor([18, 12])[None, :, None, None]
    return torch.where(x > 0, (190 + (x - 1) * 0.55 - mean) / scale, 0.0)
