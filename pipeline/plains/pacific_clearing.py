"""Learn formation and erosion on moving fronts from pre-issue measurements.

Rainfall rates, model reflectivity and later scans are absent from this
interface. Measure the cloud's change relative to its own displacement in
addition to the change at fixed points. The area network estimates event
fractions and cloud-top evolution over the entire coastal corridor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import pacific_front as pf
from . import pacific_transport as tr

VERSION = "r38-tendency-a"
EXTRA = 18
SHAPE = (120, 72)
WEIGHTS = (2.0, 1.65, 3.0, 4.0)


def tendencies(issue: int, goes: dict, past: dict) -> np.ndarray:
    """Assemble spectral, textural and parcel-relative changes on the 12 km grid."""
    if (
        int(goes["hours"]) != issue
        or int(past["issue"]) != issue
        or not np.array_equal(past["lags"], [3, 6])
    ):
        raise ValueError("Wrong cloud-history launch")
    if np.any(goes["clocks"][:, 1] > issue * 3600):
        raise ValueError("Unissued imagery")
    src = goes["data"]
    reduced = pf.down(src[:4], 4)
    current = pf.normalized(reduced[:2])
    valid = (reduced > 0).all(0)
    temp = 190 + (reduced.astype("f") - 1) * 0.55
    a = temp[0]
    # Direct brightness differences and mesoscale cloud-top variability.
    rms = (
        np.sqrt(
            (pf.reduce(src[0].astype("f") ** 2, 4) - pf.reduce(src[0], 4) ** 2).clip(0)
        )
        * 0.55
    )
    pieces = [
        np.stack(
            [
                np.where(valid, z, 0.0)
                for z in (
                    (a - temp[3]) / 2.5,
                    (temp[1] - temp[2] - 12) / 8,
                    (a - temp[1] - 12) / 12,
                    rms / 2,
                    (a - tr.smooth(a, 3)) / 6,
                    (temp[1] - tr.smooth(temp[1], 6)) / 6,
                )
            ]
        )
    ]
    col, row = tr.grid()[:2]
    now = pf.down(src[:2], 2)
    for i, lag in enumerate((3, 6)):
        old = past["data"][i]
        ends = past["ends"][i]
        delta = (issue - lag) * 3600 - ends
        if np.any((ends > 0) & ((delta < 0) | (delta > 720))) or np.any(
            (old > 0).any((1, 2)) & (ends == 0)
        ):
            raise ValueError("Out-of-window past scan")
        if (ends == 0).any():
            pieces.append(np.zeros((6, *col.shape), "f"))
            continue
        dt = float(goes["clocks"][0, 0] - ends[0]) / 3600
        speed, w = pf.estimate(old, now, dt)
        prev = pf.down(old, 2)
        u, v = col - speed[0] * dt / 4, row - speed[1] * dt / 4
        good = (prev > 0).all(0)
        ok = (tr.sample(good.astype("f"), u, v, edge=False) > 0.995) & valid
        fixed = pf.normalized(prev)
        change = (current - tr.sample(fixed, u, v)) * ok
        pieces.append(
            np.concatenate(
                [
                    change,
                    (current - fixed) * (good & valid),
                    w[None] * ok,
                    (change[0:1] - (2 / 3) * change[1:2]) * w,
                ]
            )
        )
    packet = np.concatenate(pieces).astype("f")
    if packet.shape != (EXTRA, tr.HEIGHT, tr.WIDTH) or not np.isfinite(packet).all():
        raise ValueError("Invalid GOES tendency packet")
    return packet


def advect(packet: np.ndarray, displacement: np.ndarray) -> np.ndarray:
    """Follow the steering layer and sample the original tendency once."""
    x, y = (a[pf.IND] for a in tr.grid()[:2])
    if displacement.shape != (2, *pf.SIZE):
        raise ValueError("Wrong forecast coordinates")
    features = tr.sample(packet, x + displacement[0], y + displacement[1], edge=False)
    return np.rint(pf.reduce(features, 2) * 30).clip(-127, 127).astype("int8")


class ClearingNet(nn.Module):
    """Estimate thermal evolution and independent radar fractions at 24 km."""

    def __init__(self, width: int = 24, *, channels: int = pf.INPUTS + EXTRA) -> None:
        super().__init__()
        self.width = width
        w = width
        self.local = nn.Sequential(pf.block(channels, w), pf.block(w, w))
        self.near = nn.Sequential(pf.block(w, 2 * w, 2), pf.block(2 * w, 2 * w))
        self.wide = nn.Sequential(
            pf.block(2 * w, 3 * w, 2), pf.block(3 * w, 3 * w), pf.block(3 * w, 3 * w)
        )
        self.middle = nn.Sequential(pf.block(5 * w, 2 * w), pf.block(2 * w, w))
        self.head = nn.Sequential(
            pf.block(2 * w, w), pf.block(w, w), nn.Conv2d(w, 8, 1)
        )
        with torch.no_grad():
            self.head[-1].bias.copy_(
                torch.tensor([0.0, 0.0, -1.0, -1.0, -1.4, -0.6, -1.3, -2.2])
            )

    def forward(self, x: Tensor) -> Tensor:
        a = self.local(x)
        b = self.near(a)
        c = self.wide(b)

        def join(x: Tensor, y: Tensor) -> Tensor:
            return torch.cat(
                [
                    x,
                    F.interpolate(
                        y, scale_factor=2, mode="bilinear", align_corners=False
                    ),
                ],
                1,
            )

        d = self.middle(join(b, c))
        raw = self.head(join(a, d))
        # Predict the correction to the advected infrared and water vapor.
        return torch.cat([raw[:, :2] + x[:, :2], raw[:, 2:]], 1)


def fractions(raw: Tensor) -> Tensor:
    weights = raw.new_tensor(WEIGHTS)[None, :, None, None]
    a, b, c, d = (raw[:, 4:] - weights.log()).sigmoid().chunk(4, 1)
    return torch.cat([a, a * b, a * b * c, a * b * c * d], 1)


def load(file: Path, device: str = "cpu") -> ClearingNet:
    ck = torch.load(file, map_location="cpu", weights_only=True)
    if ck["version"] != VERSION or ck["front"] != pf.VERSION:
        raise ValueError("Incompatible clearing model")
    net = ClearingNet(ck["width"])
    net.load_state_dict(ck["model"])
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("Non-finite clearing model")
    return net.to(device).eval()


@torch.inference_mode()
def evolve(
    forcing: pf.Forcing, history: dict, goes: dict, net: ClearingNet
) -> np.ndarray:
    """Predict C13, C10, warming, cooling and the four radar area fractions.

    Build only from archived-at-issue inputs. Evaluate the shared network
    at every lead rather than interpolating the six training targets.
    """
    packet = tendencies(forcing.scene.issue, goes, history)
    features = []
    for h in range(1, 19):
        guide = forcing.paths[(h, 0, slice(None), *pf.IND)]
        motion = np.rint(guide * 8) / 8
        features.append(np.concatenate([forcing.features(h), advect(packet, motion)]))
    x = (
        torch.from_numpy(np.stack(features)).to(next(net.parameters()).device).float()
        / 30
    )
    raw = net(x)
    values = (
        torch.cat([raw[:, :2], raw[:, 2:4].sigmoid(), fractions(raw)], 1).cpu().numpy()
    )
    if values.shape != (18, 8, *SHAPE) or not np.isfinite(values).all():
        raise ValueError("Invalid frontal evolution")
    return values


def interpolate(fields: np.ndarray, xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    """Interpolate the 24 km fields using 3 km GOES workspace coordinates."""
    if fields.shape[-2:] != SHAPE or xx.shape != yy.shape:
        raise ValueError("Wrong atmospheric area geometry")
    return tr.sample(
        fields, (xx - 4 * pf.FIRST[1] - 3.5) / 8, (yy - 4 * pf.FIRST[0] - 3.5) / 8
    )
