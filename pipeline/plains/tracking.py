"""Learn small motion and intensity corrections for observed NEXRAD echoes.

Inputs are simultaneous or earlier base reflectivities and their measured
displacements. The correction cannot initiate new echoes away from existing
returns, and its spatial scale is coarser than the underlying measured scans.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor, nn

from .motion import STEP_MINUTES, positions, project

VERSION = 1
INTENSITY_WEIGHTS = [0.60, 0.50, 0.0]
REDUCE = 4
CHANNELS = 21
INPUT_TIME = 60 / STEP_MINUTES


def _summarize(field: np.ndarray) -> np.ndarray:
    """Average, coverage at two thresholds and peak in roughly 12 km cells."""
    dbz = np.nan_to_num(field, nan=-32)
    h, w = dbz.shape
    shape = (w // REDUCE, h // REDUCE)
    fractions = cv2.resize(
        np.stack([dbz.clip(0, 65) / 40, dbz >= 20, dbz >= 35], -1), shape, interpolation=cv2.INTER_AREA
    )
    top = cv2.dilate(dbz.clip(0, 65), np.ones((REDUCE, REDUCE), np.uint8))
    peak = cv2.resize(top, shape, interpolation=cv2.INTER_NEAREST_EXACT)
    return np.dstack([fractions, peak / 40])


class EchoState:
    """Intensity and trends in a frame moving with the measured cells."""

    def __init__(self, old: np.ndarray, current: np.ndarray, flow: np.ndarray, minutes: float) -> None:
        self.flow = flow
        self.current = np.where(np.isfinite(old), current, np.nan)
        initial = positions(flow, float(minutes) / STEP_MINUTES, "straight")
        lag = project(old, initial, True)
        self.channels = np.dstack((_summarize(self.current), _summarize(lag)))
        height, width = flow.shape[:2]
        self.resolution = (width / self.channels.shape[1], height / self.channels.shape[0])
        self.origin = np.stack(
            np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)), -1
        )

    def features(self, h: int) -> tuple[np.ndarray, np.ndarray]:
        """Trace through the observed flow field before any neural adjustment."""
        if not 1 <= h <= 3:
            raise ValueError("Invalid NEXRAD correction hour")
        steps = h * INPUT_TIME
        pos = positions(self.flow, steps)
        shape = self.channels.shape[:2]
        anchor = cv2.resize(pos, shape[::-1], interpolation=cv2.INTER_LINEAR)
        scaled = (anchor + 0.5) / np.array(self.resolution, dtype=np.float32) - 0.5
        source = cv2.remap(self.channels, scaled, None, cv2.INTER_LINEAR)
        delta = (pos - self.origin) / steps
        displacement = cv2.resize(delta, shape[::-1], interpolation=cv2.INTER_LINEAR)
        gradient = cv2.resize(delta - self.flow, shape[::-1], interpolation=cv2.INTER_LINEAR)
        x = np.dstack(
            (self.channels, source, displacement / 6, gradient / 3, np.full(shape, h - 2, np.float32))
        )
        return x, pos


class Tracker(nn.Module):
    """A shared convolutional model for the first three valid hours."""

    def __init__(self, width: int = 16) -> None:
        super().__init__()
        self.width = width
        self.body = nn.Sequential(
            nn.Conv2d(CHANNELS, width, 1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, 3, 1),
        )
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        """Back-trajectory correction in pixels and amplitude correction in dBZ."""
        output = self.body(x)
        limit = 4 + 1.5 * x[:, -1:]
        return torch.cat([limit * torch.tanh(output[:, :2]), 6 * torch.tanh(output[:, 2:])], 1)


def adjust(dbz: np.ndarray, pos: np.ndarray, correction: np.ndarray) -> np.ndarray:
    """Keep coverage gaps and clear air, refine only the motion of existing echoes."""
    full = cv2.resize(correction, dbz.shape[::-1], interpolation=cv2.INTER_LINEAR)
    out = project(dbz, pos + full[..., :2], True)
    echo = out >= 5
    out[echo] += full[..., 2][echo]
    out[out < 5] = -32
    return out


class Refinement:
    """Frozen correction with an independent hour-by-hour selection gate."""

    def __init__(self, net: Tracker, info: dict) -> None:
        self.net = net.eval()
        self.info = info

    @classmethod
    def load(cls, path: Path) -> Refinement:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["version"] != VERSION:
            raise ValueError("Unexpected echo tracker")
        net = Tracker(state["width"])
        net.load_state_dict(state["model"])
        return cls(net, state["info"])

    @torch.inference_mode()
    def predict(self, state: EchoState, h: int) -> np.ndarray:
        x, pos = state.features(h)
        delta = self.net(torch.from_numpy(x.transpose(2, 0, 1))[None])
        # Horizon-dependent damping fixed in the 2020–24 development trials.
        # At hour three, refine displacement only. Storm growth is less reliable.
        delta[:, 2] *= self.info["intensity"][h - 1]
        return adjust(state.current, pos, delta[0].permute(1, 2, 0).numpy())
