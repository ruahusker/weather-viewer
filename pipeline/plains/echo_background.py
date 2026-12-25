"""Conditional intensity distributions from FART weather and observed clouds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .echo_environment import AIR, CHANNELS, SKY
from .echo_environment import VERSION as FEATURE_VERSION
from .echo_texture import intensity
from .storm_model import BINS, HEADS, chances, map_intensity

VERSION = 3
STEPS = 10800
WIDTHS = (64, 80)


class Background(nn.Module):
    """Predict all three echo products even where local radar is unavailable."""

    def __init__(self, width: int = 64, dropout: float = 0.12, noise: float = 0.12) -> None:
        super().__init__()
        self.width = width
        self.noise = noise
        self.register_buffer("center", torch.zeros(AIR))
        self.register_buffer("scale", torch.ones(AIR))
        self.environment = nn.Sequential(
            nn.Linear(AIR, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.base = nn.Linear(width, HEADS * BINS)
        self.residual = nn.Sequential(
            nn.Linear(width + 2 * SKY, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, HEADS * BINS),
        )
        # Train an independent alternative for points far from a station.
        # Its only inputs are two satellite views, the time and the lead.
        self.offshore = nn.Sequential(
            nn.Linear(2 * SKY + 6, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, HEADS * BINS),
        )

    def from_clouds(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != CHANNELS:
            raise ValueError("Invalid cloud predictors")
        # Hour/season are cyclic. The two lead features are already scaled.
        return self.offshore(x[:, AIR - 6 :]).reshape(-1, HEADS, BINS)

    def components(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return the joint and air-only logits for the identical atmosphere."""
        if x.ndim != 2 or x.shape[1] != CHANNELS:
            raise ValueError("Invalid satellite forecast predictors")
        weather = ((x[:, :AIR] - self.center) * self.scale).clamp(-6, 6)
        clouds = x[:, AIR:].reshape(-1, 2, SKY)
        if self.training:
            # Nearby pixels share the same small group of station forecasts.
            # Add noise and withhold whole scans so the model learns to issue
            # a forecast near satellite sector boundaries or during an outage.
            weather = weather + torch.randn_like(weather) * self.noise
            group = torch.rand_like(x[:, :1])[:, :, None] > 0.20
            view = torch.rand_like(clouds[:, :, -1:]) > 0.07
            clouds = clouds * (group & view)
        encoded = self.environment(weather)
        correction = self.residual(torch.cat((encoded, clouds.flatten(1)), dim=1))
        useful = torch.maximum(clouds[:, 0, -1:], clouds[:, 1, -1:])
        base = self.base(encoded)
        logits = base + correction * useful
        return logits.reshape(-1, HEADS, BINS), base.reshape(-1, HEADS, BINS)

    def forward(self, x: Tensor) -> Tensor:
        return self.components(x)[0]


def read_models(folder: Path, *, pilot: bool = False) -> list[Background]:
    """Verify compatible FART forecast contexts before loading CPU weights."""
    models, identity = [], None
    for member, width in enumerate(WIDTHS[:1] if pilot else WIDTHS, 1):
        obj = torch.load(folder / f"network-{member}.pt", map_location="cpu", weights_only=True)
        source = (obj["train"], obj["dev"])
        if (
            obj["version"] != VERSION
            or obj.get("feature_version") != FEATURE_VERSION
            or obj["member"] != member
            or obj["width"] != width
            or obj["steps"] != (1200 if pilot else STEPS * len(WIDTHS))
            or not (member - 1) * STEPS < obj["step"] <= member * STEPS
            or not np.isfinite(obj["score"])
            or obj["train"]["context"] != obj["dev"]["context"]
            or identity is not None
            and identity != source
        ):
            raise ValueError("Invalid satellite training metadata")
        identity = source
        network = Background(width)
        network.load_state_dict(obj["model"], strict=True)
        if not all(torch.isfinite(t).all() for t in network.state_dict().values()):
            raise ValueError("Invalid satellite network")
        models.append(network.requires_grad_(False).eval())
    return models


@torch.inference_mode()
def paired(models: list[Background], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Share the weather encoder for both sides of the probability comparison."""
    if not models or not np.isfinite(x).all():
        raise ValueError("Missing model or invalid forecast input")
    t = torch.from_numpy(x).float()
    joint, air = zip(*(m.components(t) for m in models), strict=True)
    full = sum(chances(z).numpy() for z in joint) / len(models)
    plain = sum(chances(z).numpy() for z in air) / len(models)
    return full, plain


def shrink(full: np.ndarray, air: np.ndarray, response: np.ndarray) -> np.ndarray:
    """One weight per field preserves the ordering of all exceedance thresholds."""
    if response.shape != (HEADS,) or not np.all((response >= 0) & (response <= 1)):
        raise ValueError("Invalid cloud response")
    weight = response[None, :, None]
    return np.where(weight == 1, full, air + weight * (full - air))


@torch.inference_mode()
def predict(
    models: list[Background],
    x: np.ndarray,
    *,
    offshore: bool = False,
    response: np.ndarray | None = None,
) -> np.ndarray:
    """Average conditional probabilities across the trained networks."""
    if response is not None and not offshore:
        return shrink(*paired(models, x), response)
    if not models or not np.isfinite(x).all():
        raise ValueError("Missing model or invalid forecast input")
    t = torch.from_numpy(x).float()
    if offshore:
        if response is not None:
            raise ValueError("The satellite-only branch has no station baseline")
        return sum(chances(m.from_clouds(t)).numpy() for m in models) / len(models)
    return sum(chances(m(t)).numpy() for m in models) / len(models)


def read_response(folder: Path) -> np.ndarray:
    weight = np.load(folder / "response.npy", allow_pickle=False)
    if (
        weight.shape != (12, HEADS)
        or weight.dtype != np.float32
        or not np.all((weight >= 0) & (weight <= 1))
        or (np.diff(weight, axis=0) > 0).any()
    ):
        raise ValueError("Invalid lead-dependent cloud response")
    return weight


def read_cuts(folder: Path) -> np.ndarray:
    cuts = np.load(folder / "cutoffs.npy", allow_pickle=False)
    if cuts.shape != (3, 12, HEADS, BINS - 1) or not np.all((cuts > 0) & (cuts < 1)):
        raise ValueError("Invalid cloud calibration")
    return cuts


def decode(
    prob: np.ndarray, cuts: np.ndarray, coverage: np.ndarray, rank: np.ndarray, amount: float
) -> np.ndarray:
    """Use the air-only calibration when both satellite views are missing."""
    if coverage.shape != (len(prob),) or cuts.shape != (3, HEADS, BINS - 1):
        raise ValueError("Mismatched cloud coverage")
    values = intensity(prob, cuts[0], rank, amount)
    limited = coverage < 1
    if limited.any():
        air = map_intensity(prob[limited], cuts[1])
        # Use continuous weights at the boundary of the satellite sector.
        weight = coverage[limited, None].clip(0, 1)
        combined = np.maximum(values[limited], 0) * weight + np.maximum(air, 0) * (1 - weight)
        values[limited] = np.where(combined >= 5, combined, -32)
    values[:, 1] = np.minimum(values[:, 0], values[:, 1])
    return np.around(values, 2)


def support(x: np.ndarray) -> np.ndarray:
    """Available satellite context for the target or the upstream air."""
    return np.maximum(x[:, AIR + SKY - 1], x[:, -1])
