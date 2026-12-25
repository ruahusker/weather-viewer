"""Forecast an intensity distribution for each of the three radar views.

Each head includes a clear-air category. It can remove, grow or initiate a
return at any observed pixel, even when both the initial and advected fields
are clear. It never copies the measured intensity into the prediction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .storm_features import CHANNELS, ECHO_KEYS, RADAR_CHANNELS, STORM_LEADS, VERSION, WEATHER_CHANNELS

LEVELS = np.arange(5, 56, 5, dtype=np.float32)
BINS = len(LEVELS) + 1
HEADS = len(ECHO_KEYS)


class EchoModel(nn.Module):
    def __init__(self, width: int = 72, dropout: float = 0.09) -> None:
        super().__init__()
        self.width = width
        self.perturb = 0.0
        self.register_buffer("offset", torch.zeros(CHANNELS))
        self.register_buffer("scale", torch.ones(CHANNELS))
        self.start = nn.Sequential(nn.Linear(CHANNELS, width), nn.SiLU())
        self.mix = nn.Sequential(
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )
        self.output = nn.Sequential(
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, BINS * HEADS),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = ((x - self.offset) * self.scale).clamp(-5, 5)
        if self.training and self.perturb:
            # Many thousands of neighbouring cells come from the same weather
            # profile. Prevent the network from treating it as a case ID.
            start = 2 * RADAR_CHANNELS
            end = start + WEATHER_CHANNELS
            block = x[:, start:end]
            noisy = block + self.perturb * torch.randn_like(block)
            weather = nn.functional.dropout(noisy, p=self.perturb * 0.7)
            x = torch.cat((x[:, :start], weather, x[:, end:]), dim=1)
        a = self.start(x)
        return self.output(a + self.mix(a)).reshape(-1, HEADS, BINS)


def chances(logits: Tensor) -> Tensor:
    """Exceedance probabilities decrease with the reflectivity threshold."""
    p = logits.softmax(-1)[..., 1:]
    return p.flip(-1).cumsum(-1).flip(-1)


def map_intensity(probability: np.ndarray, cut: np.ndarray) -> np.ndarray:
    """Find the continuous dBZ crossing of the fitted exceedance thresholds."""
    if (
        probability.shape[1:] != (HEADS, BINS - 1)
        or cut.shape != (HEADS, BINS - 1)
        or not np.isfinite(probability).all()
        or not np.all((cut > 0) & (cut < 1))
    ):
        raise ValueError("Invalid echo probabilities or calibration")
    # A higher threshold may be reached only after crossing all lower ones.
    margin = np.log(np.maximum(probability, 1.0e-8) / cut)
    keep = np.minimum.accumulate(margin, axis=-1)
    count = (keep >= 0).sum(-1)
    v = keep.reshape(-1, BINS - 1)
    k = count.ravel()
    i = np.arange(len(k))
    lo = v[i, (k - 1).clip(0)]
    hi = np.where(k < BINS - 1, v[i, k.clip(max=BINS - 2)], -1)
    frac = (lo / np.maximum(lo - hi, 1.0e-7)).clip(0, 0.999)
    dbz = np.where(k > 0, 5 * (k + frac), -32)
    return dbz.reshape(count.shape).astype("f")


def probabilities(models: list[EchoModel], x: np.ndarray) -> np.ndarray:
    """Average event probabilities, keeping the no-return mass."""
    if not models or not np.isfinite(x).all():
        raise ValueError("Missing model or invalid echo inputs")
    with torch.inference_mode():
        features = torch.from_numpy(x).float()
        return sum(chances(m(features)).numpy() for m in models) / len(models)


def read_models(folder: Path, *, smoke: bool = False) -> list[EchoModel]:
    """Load exactly the CPU weights scored in development, with consistent input histories."""
    networks = []
    identity = None
    for member, width in enumerate((72, 96), start=1):
        obj = torch.load(
            folder / f"network-{member}.pt", weights_only=True, map_location="cpu"
        )
        source = (obj["train"], obj["dev"])
        if (
            obj["version"] != VERSION
            or obj["member"] != member
            or obj["width"] != width
            or obj["steps"] != (16 if smoke else 18000)
            or obj["train"]["context"] != obj["dev"]["context"]
            or (identity is not None and identity != source)
            or not np.isfinite(obj["score"])
        ):
            raise ValueError("Invalid radar evolution weights")
        identity = source
        model = EchoModel(width)
        model.load_state_dict(obj["model"], strict=True)
        if not all(torch.isfinite(x).all() for x in model.state_dict().values()):
            raise ValueError("Non-finite radar network")
        networks.append(model.eval().requires_grad_(False))
    return networks


def read_cuts(folder: Path) -> np.ndarray:
    thresholds = np.load(folder / "cutoffs.npy", allow_pickle=False)
    if thresholds.shape != (len(STORM_LEADS), HEADS, BINS - 1) or not np.all(
        (thresholds > 0) & (thresholds < 1)
    ):
        raise ValueError("Invalid radar calibration")
    return thresholds


def forecast(
    probability: np.ndarray, cut: np.ndarray, initial: np.ndarray
) -> np.ndarray:
    """Keep unsampled cells missing and the one-km slice below the column maximum."""
    if initial.shape != probability.shape[:2]:
        raise ValueError("Mismatched initial radar coverage")
    result = map_intensity(probability, cut)
    result[~np.isfinite(initial)] = np.nan
    both = np.isfinite(result[:, :2]).all(1)
    result[both, 1] = np.minimum(result[both, 1], result[both, 0])
    # Use the same 0.01 dBZ quantization as the published grids.
    np.rint(result * 100, out=result)
    return result / 100
