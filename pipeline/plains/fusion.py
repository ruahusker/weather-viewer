"""Neural guidance from measured cloud temperatures and base reflectivity.

All components condition on this system's observation-only Plains forecasts.
The echo model estimates the probability of observed radar returns. The
two short-range networks consume sensor features from the launch time only.
Each correction is independently attenuated or disabled on later data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .coverage import HORIZON
from .forecast import constrain
from .imaging import IR_HOURS, RADAR_HOURS
from .lightning import WIDTH as GLM_WIDTH
from .records import basis
from .training import site_signature

KINDS = ("echo", "radar", "satellite", "flash", "glm")
BASELINE = {"radar": "echo", "glm": "flash"}
DIRECT = {"echo", "flash"}
WIDTH = {"echo": 0, "radar": 38, "satellite": 24, "flash": 0, "glm": GLM_WIDTH}
MAX_LEAD = {"echo": HORIZON, "radar": RADAR_HOURS, "satellite": IR_HOURS, "flash": HORIZON, "glm": 3}
CHANNELS = {
    "echo": (18, 19),
    "radar": (10, 11, 12, 13, 15, 16, 18, 19),
    "flash": (20,),
    "glm": (20,),
    "satellite": (0, 1, 4, 5, 7, 8, 10, 13, 14, 15, 16),
}
SCALE = {0: 4.0, 1: 4.0, 4: 4.0, 5: 5.0, 7: 35.0, 8: 2.0}
INITIAL = (0, 1, 4, 6, 7, 8)
EVENTS = (10, 12, 13, 14, 15, 16, 17)
VERSION = 1


def features(
    kind: str,
    weather: np.ndarray,
    initial: np.ndarray,
    image: np.ndarray,
    valid: np.ndarray,
    leads: np.ndarray,
) -> np.ndarray:
    """Prepare weather, valid-time and launch-image features in consistent units."""
    f = weather.copy()
    p = f[:, EVENTS].clip(0.00001, 0.99999)
    f[:, EVENTS] = np.log(p / (1 - p))
    f[:, 11] = np.log(f[:, 11].clip(0.01, 4))
    d = weather[:, 0] - weather[:, 1]
    calendar = basis(valid)[:, [1, 2, 5, 6]]
    parts = [f, d, calendar, np.log1p(leads), leads]
    if kind not in DIRECT:
        parts.extend((initial, weather[:, INITIAL] - initial))
        if kind == "satellite":
            parts.extend((image, image[:, 0] - (initial[:, 0] - 32) / 1.8))
        elif kind == "glm":
            parts.append(image)
        else:
            parts.extend((np.sqrt(np.maximum(image[:, :36], 0)), image[:, 36:]))
    return np.column_stack(parts).astype(np.float32, copy=False)


def prepare(kind: str, rows: np.ndarray) -> tuple[Tensor, Tensor, Tensor]:
    weather, initial, image = (rows[k].astype(np.float32) for k in ("weather", "init", "image"))
    raw = features(
        kind, weather, initial, image, rows["start"] + rows["lead"], rows["lead"].astype(np.float32)
    )
    return tuple(torch.from_numpy(a) for a in (raw, weather, rows["target"].astype(np.float32)))


class SensorNet(nn.Module):
    """Small residual network. Event corrections act in log-odds space."""

    def __init__(self, kind: str, size: int, hidden: int = 64) -> None:
        super().__init__()
        self.kind = kind
        self.hidden = hidden
        self.channels = CHANNELS[kind]
        self.register_buffer("center", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))
        self.layers = nn.Sequential(
            nn.Linear(size, hidden),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden, len(self.channels)),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x: Tensor, base: Tensor) -> Tensor:
        z = ((x - self.center) / self.scale).clamp(-7, 7)
        predicted = self.layers(z)
        out = []
        for i, channel in enumerate(self.channels):
            raw = predicted[:, i]
            if channel in SCALE:
                value = base[:, channel] + SCALE[channel] * torch.tanh(raw)
            elif channel == 11:
                value = (
                    0.01 + (base[:, 11] - 0.01).clamp_min(0.002) * torch.exp(raw.clamp(-1.4, 1.4))
                ).clamp(0.01, 4)
            elif channel == 18:
                # Broad echo area and point rainfall differ. The wet-hour
                # forecast provides only a starting value for optimization.
                z0 = 0.67 * torch.logit(base[:, 10], eps=1e-5)
                value = torch.sigmoid(z0 + raw)
            elif channel == 19:
                # Predict conditional P(35 | 20) to make inversions impossible.
                value = out[-1] * torch.sigmoid(raw - 1.6)
            elif channel == 20:
                # The wider area sees more lightning than observers hear thunder.
                value = torch.sigmoid(0.85 * torch.logit(base[:, 13], eps=1e-5) + raw)
            else:
                value = torch.sigmoid(torch.logit(base[:, channel], eps=1e-5) + raw.clamp(-5, 5))
            out.append(value)
        return torch.stack(out, -1)


@dataclass
class Module:
    network: SensorNet
    weights: np.ndarray
    info: dict

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "kind": self.network.kind,
                "version": VERSION,
                "hidden": self.network.hidden,
                "state": self.network.state_dict(),
                "info": self.info,
                "inventory": site_signature(),
                "weights": torch.from_numpy(self.weights),
            },
            tmp,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, kind: str) -> Module:
        obj = torch.load(path, weights_only=True, map_location="cpu")
        if obj["inventory"] != site_signature() or obj["kind"] != kind or obj["version"] != VERSION:
            raise ValueError("Incompatible sensor model")
        net = SensorNet(kind, len(obj["state"]["center"]), hidden=obj["hidden"])
        net.load_state_dict(obj["state"])
        weights = obj["weights"].numpy()
        if weights.shape != (HORIZON + 1, len(CHANNELS[kind])) or not np.all(
            (weights >= 0) & (weights <= 1)
        ):
            raise ValueError("Invalid sensor weights")
        return cls(net.eval(), weights, obj["info"])

    @torch.inference_mode()
    def predict(
        self, h: int, now: int, base: np.ndarray, initial: np.ndarray, images: np.ndarray | None
    ) -> tuple:
        """Apply only to cells with usable measurements and return their indices."""
        kind = self.network.kind
        keep = np.arange(len(base)) if images is None else np.flatnonzero(np.isfinite(images).all(axis=1))
        out = np.empty((len(keep), len(self.network.channels)), np.float32)
        for i in range(0, len(keep), 16384):
            cells = keep[i : i + 16384]
            data = base[cells]
            init = initial[cells] if kind not in DIRECT else None
            image = images[cells] if images is not None else None
            x = features(
                kind, data, init, image, np.full(len(cells), now + h), np.full(len(cells), h, np.float32)
            )
            out[i : i + len(cells)] = self.network(torch.from_numpy(x), torch.from_numpy(data)).numpy()
        if not np.isfinite(out).all():
            raise ValueError("Non-finite sensor guidance")
        return keep, out


class Fusion:
    """Apply independently checked adjustments. Missing imagery always falls back."""

    def __init__(self, modules: dict[str, Module], now: int, images: dict[str, np.ndarray]) -> None:
        self.models = modules
        self.images = images
        self.now = now
        self.initial = None

    def apply(
        self, h: int, base: np.ndarray, *, background: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Preserve the exact training inputs. Use the background outside sensor support."""
        if background is None:
            background = base
        if not h:
            self.initial = base[:, INITIAL].copy()
            return background, None, None
        if not self.models:
            return background, None, None
        result = background.copy()
        echo = flash = None
        # Both modules were trained with the same core forecast. If both
        # support an event, give the radar the last word in its valid area.
        for kind in ("echo", "flash", "satellite", "radar", "glm"):
            module = self.models.get(kind)
            if module is None or h > MAX_LEAD[kind] or not module.weights[h].any():
                continue
            image = self.images.get(kind)
            if kind not in DIRECT:
                if image is None:
                    continue
                if kind == "radar":
                    image = image[h - 1]
            cells, fields = module.predict(h, self.now, base, self.initial, image)
            if kind == "echo":
                echo = fields
                continue
            if kind == "flash":
                flash = fields[:, 0]
                continue
            for i, k in enumerate(CHANNELS[kind]):
                w = module.weights[h, i]
                if w <= 0:
                    continue
                if k < 18:
                    prior = base[cells, k]
                    result[cells, k] = prior + w * (fields[:, i] - prior)
                elif k == 20 and flash is not None:
                    flash[cells] += w * (fields[:, i] - flash[cells])
                elif k in (18, 19) and echo is not None:
                    prior = echo[cells, k - 18]
                    echo[cells, k - 18] = prior + w * (fields[:, i] - prior)
        if echo is not None:
            echo[:, 1] = np.minimum(echo[:, 0], echo[:, 1])
        return constrain(result), echo, flash
