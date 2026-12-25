"""Regional error correction from PlainsNet's own pressure, wind and moisture fields.

The input is shared with the precipitation and gust models. The launch reports
and profiles are frozen before this adjustment. Use the exact same set of
reference cells throughout retrospective training and map generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .coverage import HORIZON
from .forecast import constrain
from .training import site_signature

VERSION = 1
NAMES = (
    "temperature",
    "dew_point",
    "east_wind",
    "north_wind",
    "speed",
    "peak",
    "pressure",
    "sky",
    "visibility",
)
CHANNELS = (0, 1, 2, 3, 4, 5, 6, 9, 10)
CAP = np.array([4, 4, 5, 5, 4, 5, 2.5, 22, 2.5], np.float32)
SCALE = np.array([3.5, 3.5, 4.5, 4.5, 3.4, 5.0, 2.25, 26, 1.25], np.float32)
WIDTH = 93


def features(x: np.ndarray) -> np.ndarray:
    """Local contrasts and wind departures from a scaled cross-gradient flow."""
    x = np.asarray(x, np.float32)
    if x.ndim != 2 or x.shape[1] != 87:
        raise ValueError("Expected surface, gradients, and profile features")
    flow = x[:, 2:4] - x[:, [48, 43]] * np.array([-3, 3], np.float32)
    anomaly = x[:, [0, 1, 6, 7]] - x[:, 32:36]
    return np.column_stack((x, anomaly, flow))


class SurfaceNet(nn.Module):
    """Bound each residual in the physical unit of its observation."""

    def __init__(self, width: int = 80) -> None:
        super().__init__()
        self.width = width
        self.register_buffer("center", torch.zeros(WIDTH))
        self.register_buffer("scale", torch.ones(WIDTH))
        self.register_buffer("cap", torch.from_numpy(CAP.copy()))
        self.layers = nn.Sequential(
            nn.Linear(WIDTH, width),
            nn.SiLU(),
            nn.Dropout(0.16),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(width, len(CAP)),
            nn.Tanh(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(((x - self.center) / self.scale).clamp(-5, 5)) * self.cap


@dataclass
class SurfaceResponse:
    model: SurfaceNet
    gain: np.ndarray
    info: dict

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial")
        torch.save(
            {
                "version": VERSION,
                "inventory": site_signature(),
                "width": self.model.width,
                "weights": self.model.state_dict(),
                "gain": torch.from_numpy(self.gain),
                "info": self.info,
            },
            tmp,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> SurfaceResponse:
        obj = torch.load(path, weights_only=True, map_location="cpu")
        if obj["version"] != VERSION or obj["inventory"] != site_signature():
            raise ValueError("Unexpected surface response version or sites")
        model = SurfaceNet(obj["width"])
        model.load_state_dict(obj["weights"])
        gain = obj["gain"].numpy()
        if (
            gain.shape != (HORIZON + 1, len(CAP))
            or gain[0].any()
            or not np.all((gain >= 0) & (gain <= 1))
            or not np.array_equal(gain[:, 2], gain[:, 3])
            or not np.array_equal(model.cap.numpy(), CAP)
            or not all(torch.isfinite(t).all() for t in model.state_dict().values())
            or not torch.all(model.scale > 0)
        ):
            raise ValueError("Invalid surface response")
        return cls(model.eval(), gain, obj["info"])

    @torch.inference_mode()
    def predict(self, x: np.ndarray) -> np.ndarray:
        result = np.empty((len(x), len(CAP)), np.float32)
        for offset in range(0, len(x), 16384):
            part = slice(offset, offset + 16384)
            result[part] = self.model(torch.from_numpy(features(x[part]))).numpy()
        if not np.isfinite(result).all():
            raise ValueError("Invalid surface adjustments")
        return result

    def apply(self, lead: int | np.ndarray, base: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Add eligible corrections to the background, including any snowpack response."""
        if base.shape != (len(x), 18) or not np.array_equal(x[:, 25], np.broadcast_to(lead, (len(x),))):
            raise ValueError("Mismatched surface forecast cases")
        gain = self.gain[lead]
        if not gain.any():
            return base
        output = base.copy()
        output[:, : len(CAP)] += gain * self.predict(x)
        return constrain(output)
