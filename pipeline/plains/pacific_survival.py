"""Classify echo survival, onset and clearing using only the issued trajectory.

All 12 km inputs are already available for the forecast hour. Output five
probabilities per block for dry, recently cleared, weak, new and continuing
echoes. Only samples during fitting carry later observations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

VERSION = "pacific-survival-1"
N_INPUTS = 86
TRENDS = (
    2,
    3,
    5,
    8,
    9,
    10,
    15,
    19,
    20,
    21,
    32,
    33,
    34,
    68,
    69,
    70,
    71,
    72,
    73,
    74,
    75,
    82,
    83,
    84,
)


def predictors(x: np.ndarray) -> np.ndarray:
    """Changes relative to the previous and third previous predicted fields."""
    if (
        x.ndim != 3
        or x.shape[-1] != N_INPUTS
        or x.dtype != np.int8
        or not 1 <= len(x) <= 18
    ):
        raise ValueError("Invalid echo history")
    a = x[..., TRENDS].astype("i2")
    i = np.arange(len(x))
    result = [x]
    for lag in (1, 3):
        diff = a - a[(i - lag).clip(0)]
        result.append(diff.clip(-127, 127).astype("i1"))
    return np.concatenate(result, -1)


class Survival(nn.Module):
    """Spatially shared, time-causal multilayer perceptron."""

    def __init__(self) -> None:
        super().__init__()
        width = N_INPUTS + 2 * len(TRENDS)
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.layers = nn.Sequential(
            nn.Linear(width, 64),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 5),
        )
        with torch.no_grad():
            self.layers[-1].bias.copy_(torch.tensor([1.9, -2.4, -0.4, -2.0, -2.0]))

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(((x.float() - self.center) * self.scale).clamp(-4, 4))


def load(path: Path) -> Survival:
    record = torch.load(path, map_location="cpu", weights_only=True)
    if record["version"] != VERSION or record["years"] != [2021, 2022, 2023]:
        raise ValueError("Unexpected radar calibration")
    net = Survival()
    net.load_state_dict(record["model"])
    if not all(torch.isfinite(a).all() for a in net.state_dict().values()):
        raise ValueError("Non-finite radar calibration")
    return net.eval()


# The inputs end in nine block summaries followed by the same nine features
# over 108 km. Offset 5 is coverage of the paired 20 dBZ echo.
COVERAGE = N_INPUTS - 9 + 5


@torch.inference_mode()
def evidence(model: Survival, x: np.ndarray) -> np.ndarray:
    """Summarize support at each hour. Output contains no verifying target."""
    features = predictors(x)
    raw = model(torch.as_tensor(features, dtype=torch.float32)).softmax(-1).numpy()
    dry, departed, _, new, ongoing = np.moveaxis(raw, -1, 0)
    # Bound the log-odds so a near-zero estimated frequency cannot dominate.
    logratio = np.log((new + ongoing + 0.01) / (dry + departed + 0.02))
    share = x[..., COVERAGE].astype("f") / 30
    # Among active or recently active columns, is clearing likely?
    retiring = departed / (new + ongoing + departed + 0.02)
    return np.stack([logratio, share, retiring], -1).astype("f")


def reconstruct(
    cells: np.ndarray,
    inputs: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    water: np.ndarray,
) -> np.ndarray:
    """Mask-aware interpolation centered on native 4 by 4 tile centers.

    The 5-block stencil and bilinear interpolation are narrower than the
    unscored halo around each site. Use identical registration in replays
    and native inference. No radar range weighting or antenna centers here.
    """
    import cv2

    if (
        cells.ndim != 2
        or cells.shape[0] != 2
        or len(inputs.shape) != 3
        or inputs.shape[1:] != (cells.shape[1], 3)
        or row.shape != col.shape
        or water.shape != row.shape
        or not np.isfinite(inputs).all()
    ):
        raise ValueError("Invalid transition grid")
    nr, nc = (cells.max(axis=1) + 1).tolist()
    if (cells < 0).any() or nr > 400 or nc > 600:
        raise ValueError("Invalid native block location")
    good = water > 0
    if not good.any():
        raise ValueError("No Pacific footprint")
    # Remap only active water cells. OpenCV remap dimensions cannot exceed 32767.
    y = (row[good].astype("f") - 1.5) / 4
    x = (col[good].astype("f") - 1.5) / 4
    pad = (-len(y)) % 512
    y, x = (np.pad(v, (0, pad)).reshape(-1, 512) for v in (y, x))

    def interp(z):
        blur = cv2.GaussianBlur(z, (5, 5), 0.8, borderType=cv2.BORDER_CONSTANT)
        r = cv2.remap(blur, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return r.reshape(-1, *z.shape[2:])[: good.sum()]

    tile = np.zeros((nr, nc), dtype="f")
    tile[tuple(cells)] = 1
    total = interp(tile)
    if total.min() <= 0.05:
        raise ValueError("Missing weather support")
    payload = np.zeros((nr, nc, 3), dtype="f")
    result = np.zeros((len(inputs), *row.shape, 3), dtype="f")
    for j, frame in enumerate(inputs):
        payload[tuple(cells)] = frame
        result[j, good] = interp(payload) / total[:, None]
    return result


def shift(
    score: np.ndarray,
    w: np.ndarray,
    pivot: float,
    slope: float,
    crowd: float,
    retreat: float,
) -> np.ndarray:
    """Continuous, bounded intensity shift using issued probability and motion."""
    logratio, area, clearing = np.moveaxis(score, -1, 0)
    if (
        not np.isfinite([pivot, slope, crowd, retreat]).all()
        or not -4 <= pivot <= 2
        or not 0 <= slope <= 8
        or not 0 <= crowd <= 5
        or not 0 <= retreat <= 8
    ):
        raise ValueError("Invalid echo support limits")
    driver = logratio - pivot - crowd * area - retreat * clearing
    return np.clip(slope * driver, -10, 7) * w


def correct(z: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Correct weak echoes at constant rank within each column.

    Preserve all 35/45 dBZ cores, locations without any forecast echo,
    padding, and the entire area outside the Pacific taper. Keep diminishing
    echoes continuous down to the same map floor used by the base decoder.
    """
    if (
        z.shape != offset.shape
        or not np.isfinite(offset).all()
        or np.any((offset < -10) | (offset > 7))
    ):
        raise ValueError("Invalid echo shift")
    out = z.copy()
    # Interpolate through (0,0), (20-offset,20) and (35,35).
    ok = (z >= 5) & (z < 35) & (offset != 0)
    cut = 20 - offset[ok]
    before = z[ok]
    value = np.where(
        before < cut, 20 * before / cut, 20 + 15 * (before - cut) / (35 - cut)
    )
    out[ok] = np.where(value < 5, -32, np.minimum(value, 34.99))
    return out


def taper(hour: int, water: np.ndarray) -> np.ndarray:
    """Ramp after measured motion and hand back to the national continuation."""
    if not 1 <= hour <= 18:
        raise ValueError("Outside the Pacific trial")
    if not np.isfinite(water).all() or water.min() < 0 or water.max() > 1:
        raise ValueError("Invalid ocean weights")
    return water * min(1.0, (hour - 1) / 3, (19 - hour) / 3)
