"""Forecast a radar threshold in any of six hourly scans near a grid point."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.special import logit
from torch import Tensor, nn

from .history_buffer import HistoryBuffer
from .products import ECHO_WINDOW as PRODUCTS
from .records import basis
from .training import site_signature

VERSION = 1
PROBABILITY = (10, 12, 13, 14, 15, 16, 17)
COLUMNS = 18 * 2 + 6 + 6
CHANGES = (0, 1, 2, 3, 6, 7)


def features(valid: np.ndarray, lead: np.ndarray, early: np.ndarray, late: np.ndarray) -> np.ndarray:
    """The six-hour wet probability and thermodynamic changes capture timing uncertainty."""
    first, last = early.astype(np.float32), late.astype(np.float32)
    for f in (first, last):
        f[:, PROBABILITY] = logit(f[:, PROBABILITY].clip(1.0e-5, 0.99999))
        f[:, 11] = np.log(f[:, 11].clip(0.01, 4))
    phase = basis(valid)[:, [1, 2, 5, 6]]
    return np.column_stack(
        [first, last, last[:, CHANGES] - first[:, CHANGES], phase, lead, np.log1p(lead)]
    ).astype(np.float32)


class EchoWindowNet(nn.Module):
    """Lower threshold and conditional probability of meeting the higher one."""

    def __init__(self, width: int = 56) -> None:
        super().__init__()
        self.width = width
        self.register_buffer("center", torch.zeros(COLUMNS))
        self.register_buffer("scale", torch.ones(COLUMNS))
        self.layers = nn.Sequential(
            nn.Linear(COLUMNS, width),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(width, 2),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        adjustment = self.layers(((x - self.center) / self.scale).clamp(-7, 7))
        p35 = torch.sigmoid(0.7 * x[:, 35] + adjustment[:, 0] - 0.55)
        p45_given_35 = torch.sigmoid(adjustment[:, 1] - 1.0)
        return torch.stack([p35, p35 * p45_given_35], 1)


@dataclass
class EchoWindow:
    net: EchoWindowNet
    info: dict

    @classmethod
    def load(cls, path: Path) -> EchoWindow:
        full = torch.load(path, map_location="cpu", weights_only=True)
        if full["version"] != VERSION or full["inventory"] != site_signature():
            raise ValueError("Incompatible six-hour echo weights")
        net = EchoWindowNet(full["width"])
        net.load_state_dict(full["state"])
        if not all(torch.isfinite(v).all() for v in net.state_dict().values()) or torch.any(net.scale <= 0):
            raise ValueError("Invalid six-hour echo parameters")
        return cls(net.eval(), full["info"])

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".partial")
        torch.save(
            {
                "version": VERSION,
                "inventory": site_signature(),
                "state": self.net.state_dict(),
                "width": self.net.width,
                "info": self.info,
            },
            tmp,
        )
        tmp.replace(path)

    @torch.inference_mode()
    def predict(
        self, valid: np.ndarray, lead: np.ndarray, early: np.ndarray, late: np.ndarray
    ) -> np.ndarray:
        out = np.empty((len(early), 2), np.float32)
        for j in range(0, len(out), 16384):
            s = slice(j, j + 16384)
            x = features(valid[s], lead[s], early[s], late[s])
            out[s] = self.net(torch.from_numpy(x)).numpy()
        return out


@dataclass
class Windows:
    """Track six-scan probability floors and only the required previous core fields."""

    model: EchoWindow
    past: deque = field(default_factory=lambda: deque(maxlen=6))
    recent: deque = field(default_factory=lambda: deque(maxlen=6))
    next_hour: int = 0
    buffer: HistoryBuffer | None = None

    def append(self, h: int, now: int, core: np.ndarray, fields: dict) -> dict[str, np.ndarray]:
        if h != self.next_hour or len(self.past) != min(6, h):
            raise ValueError("Missing storm window inputs")
        self.next_hour += 1
        before = self.past[0] if h >= 6 else None
        # The incoming row and the six preceding rows must coexist until
        # prediction finishes, including the oldest row retained in 'before'.
        self.past.append(self.buffer.put(core) if self.buffer else core.copy())
        if not h:
            return {}
        # A six-scan event includes every one of the six individual measured
        # events. Keep that lower bound after any radar or intensity adjustment.
        blank = np.zeros(len(core), np.float32)
        self.recent.append(np.column_stack([fields.get(k, blank) for k in ("echo_35dbz", "echo_45dbz")]))
        if h < 6:
            return {}
        p = 100 * self.model.predict(
            np.full(len(core), now + h), np.full(len(core), h, np.float32), before, core
        )
        p = np.maximum(p, np.maximum.reduce(self.recent))
        p[:, 0] = np.maximum(p[:, 0], p[:, 1])
        return {key: p[:, i] for i, key in enumerate(PRODUCTS) if key in self.model.info["products"]}
