"""Estimate snow remaining on the ground and additional deposition separately.

Initialize from measured snow depths, recent airport weather, and the ages
of the reports. As each forecast hour arrives accumulate warm and cold exposure
using only the observations-only forecast. The same operations replay at the
observer's pixel and run on all cells.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from torch import Tensor, nn

from . import ground
from .archive import catalog
from .daily import hourly
from .interpolation import xy
from .products import SNOWPACK
from .records import coordinates
from .training import site_signature

VERSION = 1
PRODUCTS = SNOWPACK
STATES = (0, 1, 2, 3, 4, 5)
LAGS = (0, 1, 3, 6, 12, 24)


class Layout:
    """Map airport weather and irregularly spaced snow reports to requested locations."""

    def __init__(self, points: np.ndarray) -> None:
        self.near = ground.kernel(points, 15, 12)
        self.area = ground.kernel(points, 50, 36)
        airport = coordinates(catalog()["surface"])
        distance, index = cKDTree(xy(airport)).query(xy(points), k=12)
        taper = (1 - (distance / distance[:, -1:].clip(1)) ** 2) ** 2
        weights = taper * np.exp(-0.5 * (distance / 48) ** 2)
        self.air = csr_matrix(
            (weights.ravel().astype(np.float32), index.ravel(), np.arange(0, index.size + 1, 12)),
            shape=(len(points), len(airport)),
        )

    def initial(self, raw: np.ndarray, surface: np.ndarray, now: int) -> np.ndarray:
        """Initial features for one issue, with confidence taper in data gaps."""
        observed = np.expm1(raw[:, 0]).clip(0, 48)
        source = np.column_stack((observed, observed**2, raw[:, 1], raw[:, 5] + now % ground.STEP))
        near, n = ground.average(self.near, source[None], 0.6)
        area, r = ground.average(self.area, source[None], 1.0)
        m = n[0, :, 0:1]
        local = near[0] * m + area[0] * (1 - m)
        area = area[0]
        for block in (local, area):
            block[:, 1] = np.sqrt(np.maximum(0, block[:, 1] - block[:, 0] ** 2))
        # The station history is ordered 0, 1, 3, 6, 12, 24, 48 hours back.
        obs = surface[: len(LAGS), :, [0, 1, 12, 13]]
        values, conf = ground.average(self.air, obs, 0.3)
        values[..., :2] = 32 + (values[..., :2] - 32) * conf[..., :2]
        values[..., 2:] *= conf[..., 2:]
        return np.column_stack(
            (local, area, m, r[0, :, 0], values.transpose(1, 0, 2).reshape(len(local), -1))
        ).astype(np.float32)


def weather(surface: np.ndarray, upper: np.ndarray, elevation: np.ndarray) -> np.ndarray:
    """Liquid, snow and melt signals shared by training and inference."""
    a = hourly(surface, upper, elevation)
    t, dew = a[..., 4], a[..., 5]
    thaw = np.maximum(0, t - 32)
    melt = (thaw + np.maximum(0, dew - 32)) * (0.6 + surface[..., 4] / 20)
    return np.stack(
        (
            a[..., 0],
            a[..., 1],
            a[..., 2],
            a[..., 12],
            t,
            dew,
            a[..., 6],
            a[..., 7],
            a[..., 8],
            a[..., 9],
            a[..., 11],
            thaw,
            np.maximum(32 - t, 0),
            melt,
            (100 - a[..., 11]) * thaw / 100,
            thaw * a[..., 0],
        ),
        axis=-1,
    ).astype(np.float32)


class PathFeatures:
    def __init__(self, initial: np.ndarray) -> None:
        self.initial = initial
        self.step = -1

    def append(
        self, lead: int, values: np.ndarray, requested: np.ndarray | slice = slice(None)
    ) -> np.ndarray:
        """Do not count the analysis hour as a forecast accumulation."""
        if lead != self.step + 1:
            raise ValueError("Snow forecast hours must be consecutive from initialization")
        self.step = lead
        if not lead:
            self.sum = np.zeros_like(values)
            self.high = values.copy()
            self.low = values.copy()
        else:
            self.sum += values
            np.maximum(self.high, values, out=self.high)
            np.minimum(self.low, values, out=self.low)
        here = values[requested]
        total = self.sum[requested]
        high = self.high[requested]
        low = self.low[requested]
        exposure = np.log1p(
            total[:, [0, 1, 2, 3, 11, 12, 13, 14, 15]] * [30, 1, 1, 30, 0.1, 0.1, 0.1, 0.1, 1]
        )
        extreme = np.log1p(high[:, :4] * [60, 5, 5, 60])
        return np.column_stack(
            (
                self.initial[requested],
                np.full(len(here), lead / 24),
                here[:, 4:11],
                total[:, 4:11] / max(1, lead),
                exposure,
                extreme,
                high[:, 4:11],
                low[:, 4:11],
            )
        ).astype(np.float32)


class SnowNet(nn.Module):
    """Keep a nonnegative fraction of the initial pack plus nonnegative new snow."""

    def __init__(self, width: int, hidden: int = 56) -> None:
        super().__init__()
        self.hidden = hidden
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.layers = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(hidden, 3),
        )

    def forward(self, x: Tensor) -> Tensor:
        z = self.layers(((x - self.center) / self.scale).clamp(-8, 8))
        remaining = x[:, 0] * torch.sigmoid(z[:, 0] + 1.6)
        new = torch.nn.functional.softplus(z[:, 1] - 3.0)
        mean = (remaining + new).clamp(0, 60)
        chance = torch.sigmoid(z[:, 2] - 2.2)
        return torch.stack((mean, chance), -1)


@dataclass
class Snow:
    net: SnowNet
    info: dict

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "version": VERSION,
                "inventory": site_signature(),
                "sites": ground.inventory()[2],
                "ground": ground.VERSION,
                "state": self.net.state_dict(),
                "hidden": self.net.hidden,
                "info": self.info,
            },
            tmp,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Snow:
        data = torch.load(path, weights_only=True, map_location="cpu")
        if (
            data["version"] != VERSION
            or data["inventory"] != site_signature()
            or data["sites"] != ground.inventory()[2]
            or data["ground"] != ground.VERSION
        ):
            raise ValueError("Incompatible snow observations")
        net = SnowNet(len(data["state"]["center"]), data["hidden"])
        net.load_state_dict(data["state"])
        return cls(net.eval(), data["info"])

    @torch.inference_mode()
    def predict(self, data: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(data.astype(np.float32, copy=False))
        values = torch.cat([self.net(part) for part in x.split(16384)]).numpy()
        if not np.isfinite(values).all():
            raise ValueError("Non-finite depth estimate")
        values[:, 1] = np.minimum(values[:, 1], values[:, 0])
        return values
