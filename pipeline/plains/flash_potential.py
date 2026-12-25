"""GLM flash activity, with separate occurrence and conditional intensity.

The score is E[ln(1 + N)] where N counts quality-screened GLM flash
centroids in the final ten minutes within 40 km. It is dimensionless.
No other forecast or lightning-potential product enters the calculation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .fusion import features
from .products import FLASH_ACTIVITY, FLASH_LEADS

GROUPS = ((1, 3), (4, 12), (13, 24), (25, 48), (49, 60))
VERSION = 1
COLUMNS = 25
FIELD = FLASH_ACTIVITY


class Intensity(nn.Module):
    """Expected logarithmic activity, conditional on at least one detected flash."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("center", torch.zeros(COLUMNS))
        self.register_buffer("scale", torch.ones(COLUMNS))
        self.layers = nn.Sequential(
            nn.Linear(COLUMNS, 32),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        z = ((x - self.center) / self.scale).clamp(-7, 7)
        return math.log(2) + nn.functional.softplus(self.layers(z).squeeze(1))


@dataclass
class Potential:
    network: Intensity
    info: dict

    @torch.inference_mode()
    def predict(self, x: np.ndarray, occurrence: np.ndarray) -> np.ndarray:
        if len(x) != len(occurrence) or not np.all(
            (0 <= occurrence) & (occurrence <= 1)
        ):
            raise ValueError("Expected an occurrence probability per forecast")
        y = self.network(torch.from_numpy(x)).numpy()
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite flash intensity")
        return y * occurrence

    def forecast(
        self, now: int, lead: int, core: np.ndarray, occurrence: np.ndarray
    ) -> np.ndarray:
        if lead not in FLASH_LEADS:
            raise ValueError("Flash activity is verified only for hours 1–3")
        if occurrence.shape != (len(core),):
            raise ValueError("Mismatched occurrence forecast")
        y = np.empty(len(core), np.float32)
        for i in range(0, len(core), 16384):
            a = slice(i, i + 16384)
            n = len(core[a])
            x = features(
                "flash",
                core[a],
                None,
                None,
                np.full(n, now + lead),
                np.full(n, lead, np.float32),
            )
            y[a] = self.predict(x, occurrence[a])
        return y

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".partial")
        torch.save(
            {"version": VERSION, "info": self.info, "state": self.network.state_dict()},
            tmp,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Potential:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["version"] != VERSION:
            raise ValueError("Incompatible flash potential")
        net = Intensity()
        net.load_state_dict(saved["state"])
        if (
            not all(torch.isfinite(a).all() for a in net.state_dict().values())
            or not (net.scale > 0).all()
        ):
            raise ValueError("Invalid activity network")
        return cls(net.eval(), saved["info"])
