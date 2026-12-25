"""Correct the short GOES infrared loop using measured cloud and heating changes.

Only the two initial C13/C09 scans and solar geometry are predictors. Future
instrument scans may be used as labels by train_cloud, never as inputs here.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from .domain import grid, mask
from .imaging import at, locations
from .motion import STEP_MINUTES, positions, project
from .sensors import CORE

if TYPE_CHECKING:
    from .motion import Nowcast

VERSION = 1


def texture(field: np.ndarray, width: int) -> list[np.ndarray]:
    """Masked neighborhood mean and spread with no zero-filled cold pixels."""
    valid = np.isfinite(field)
    a = np.where(valid, field, 0.0)
    kernel = (width, width)
    n = cv2.blur(valid.astype(np.float32), kernel)
    inv = np.where(n > 0.6, 1 / np.maximum(n, 0.6), np.nan)
    mean = cv2.blur(a, kernel) * inv
    std = np.sqrt(np.maximum(0.0, cv2.blur(a * a, kernel) * inv - mean**2))
    return [mean, std]


def solar(lon: np.ndarray, lat: np.ndarray, epoch_hour: int, h: int) -> np.ndarray:
    """Approximate sun angle terms at the observation point, now and at validity."""
    phase = epoch_hour / (24 * 365.2425) * (2 * np.pi)
    tilt = -0.409 * np.cos(phase + 0.173)
    a = np.deg2rad(lat)
    clock = ((epoch_hour % 24) - 12) * (np.pi / 12) + np.deg2rad(lon)
    valid = clock + h * (np.pi / 12)
    x, y = np.sin(a) * np.sin(tilt), np.cos(a) * np.cos(tilt)
    initial = x + y * np.cos(clock)
    future = x + y * np.cos(valid)
    coords = np.column_stack(
        (
            lon,
            lat,
            initial,
            future,
            np.maximum(0.0, future) - np.maximum(0.0, initial),
            np.sin(valid),
            np.full_like(lon, h),
            np.full_like(lon, tilt),
        )
    )
    return coords.astype(np.float32)


class CloudState:
    """One launch. Reuse texture and thermal tendency across all three leads."""

    def __init__(self, nowcast: Nowcast, rows: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        first, second = nowcast.previous, nowcast.latest
        if not first or not second or nowcast.cloud is None:
            raise ValueError("Missing GOES motion")
        self.flow = nowcast.cloud
        self.when = int(datetime.fromisoformat(second.info["time"]).timestamp()) // 3600
        self.index = np.where(mask()) if rows is None else rows
        self.xy = locations(self.index)
        self.lon, self.lat = (g[self.index] for g in grid())
        tb, wv = second.abi
        start, end = (datetime.fromisoformat(s.info["goes"]["end"]) for s in (first, second))
        elapsed = (end - start).total_seconds() / 60
        old = positions(self.flow, elapsed / STEP_MINUTES)
        diff = tb - project(first.abi[0], old, False)
        vapor = wv - project(first.abi[1], old, False)
        self.lookup = np.stack(
            (
                tb,
                wv,
                *texture(tb, 9),
                *texture(tb, 31),
                *texture(wv, 15),
                diff,
                *texture(diff, 11),
                vapor,
                *texture(vapor, 11),
                self.flow[..., 0],
                self.flow[..., 1],
            ),
            axis=-1,
        )
        self.initial = self.lookup[CORE][self.index]

    def inputs(self, h: int) -> np.ndarray:
        """Trace only requested cells, using the same short-step path as the live loop."""
        if h not in (1, 2, 3):
            raise ValueError("Cloud correction valid for hours 1 to 3")
        pos = self.xy
        for _ in range(h * 60 // STEP_MINUTES):
            pos = pos + at(self.flow, pos)
        moved = at(self.lookup, pos, cv2.BORDER_CONSTANT)
        # Keep the first five columns in lockstep with the mixture below.
        return np.column_stack(
            (
                moved[:, 0],
                self.initial[:, 0],
                moved[:, 2],
                moved[:, 4],
                self.initial[:, 4],
                moved[:, [1, 3, *range(5, 16)]],
                self.initial[:, [1, 2, 3, *range(5, 16)]],
                solar(self.lon, self.lat, self.when, h),
            )
        ).astype(np.float32)


class BrightnessNet(nn.Module):
    """Mix advection, persistence and surrounding brightness with bounded evolution."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(
            nn.Linear(width, 64),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([2.0, 0.4, 0.3, 0.0, -0.6, 0.0]))

    def forward(self, inputs: Tensor) -> Tensor:
        features = self.net(((inputs - self.center) / self.scale).clamp(-6, 6))
        weight = features[:, :5].softmax(-1)
        bias = 16 * torch.tanh(features[:, 5] / 4)
        return (inputs[:, :5] * weight).sum(1) + bias


class Correction:
    def __init__(self, net: BrightnessNet, weight: np.ndarray, info: dict) -> None:
        self.net = net.eval()
        self.weight = np.asarray(weight, np.float32)
        self.info = info

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "version": VERSION,
                "state": self.net.state_dict(),
                "weight": torch.from_numpy(self.weight),
                "info": self.info,
            },
            tmp,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Correction:
        src = torch.load(path, map_location="cpu", weights_only=True)
        weights = src["weight"].numpy()
        if (
            src["version"] != VERSION
            or weights.shape != (3,)
            or not np.all((0 <= weights) & (weights <= 1))
        ):
            raise ValueError("Unknown cloud network or blend")
        net = BrightnessNet(len(src["state"]["center"]))
        net.load_state_dict(src["state"])
        return cls(net, weights, src["info"])

    @torch.inference_mode()
    def predict(self, x: np.ndarray) -> np.ndarray:
        values = []
        for block in np.array_split(x, max(1, (len(x) + 16383) // 16384)):
            values.append(self.net(torch.from_numpy(block)).numpy())
        return np.concatenate(values).clip(-95.0, 65.0)

    def apply(self, fields: dict[str, np.ndarray], state: CloudState | None, h: int) -> None:
        if state is None or "cloud_ir" not in fields or h not in (1, 2, 3) or self.weight[h - 1] == 0:
            return
        original = fields["cloud_ir"]
        data = state.inputs(h)
        valid = np.isfinite(data).all(-1) & np.isfinite(original)
        if valid.any():
            corrected = self.predict(data[valid])
            if not np.isfinite(corrected).all():
                raise ValueError("Non-finite thermal correction")
            original[valid] += self.weight[h - 1] * (corrected - original[valid])
