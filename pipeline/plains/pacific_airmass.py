"""Issue-time predictors for the Pacific water and circulation experiment.

Raster samples are at 12 km, with area means for the 24 km cloud task.
Each field comes from observed radiances, the buoy-coupled FART atmosphere
or its subsequent evolution. No QPF, precipitation probability or verifying
radar field is accepted here.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from . import pacific_bands as bands
from . import pacific_clearing as clear
from . import pacific_front as front
from . import pacific_moisture as water
from . import pacific_spin as spin
from . import pacific_transport as tr
from .neural_atmos_v3 import decode_atms_ctx

VERSION = f"{spin.VERSION}-{water.VERSION}-cloud-a"
SENSORS = 2 + clear.EXTRA + 7 + 2
DRIVERS = 12
CHANNELS = SENSORS + DRIVERS + water.CHANNELS
MICROWAVE = slice(2 + clear.EXTRA, 2 + clear.EXTRA + 7)
MOIST = slice(SENSORS + DRIVERS, CHANNELS)


class Analysis:
    """A single launch offering either full fields or a subset of times."""

    def __init__(
        self,
        issue: int,
        state: np.ndarray,
        mw: np.ndarray,
        goes: dict,
        history: dict,
        *,
        wave: tuple | None = None,
    ) -> None:
        if state.shape != (19, 27, 128, 144) or mw.shape != (6, 128, 144):
            raise ValueError("Wrong atmospheric packet")
        self.state = state
        self.issue = issue
        self.wave = (
            wave if wave is not None else spin.Wave(state, goes, issue).integrate()
        )
        self.paths = spin.transport(self.wave[0])
        self.age = (issue * 3600 - goes["clocks"][0, 0]) / 3600
        # Recover C13 and C10 alongside their multi-hour trends.
        now = front.down(goes["data"][:2], 4)
        x, y = tr.grid()[2:4]
        radiance = tr.sample(decode_atms_ctx(mw[None])[0], x, y, edge=False)
        self.obs = np.concatenate(
            [
                front.normalized(now),
                clear.tendencies(issue, goes, history),
                radiance,
                (now > 0).astype("f"),
            ]
        )
        if self.obs.shape != (SENSORS, tr.HEIGHT, tr.WIDTH) or not 0 <= self.age <= 0.2:
            raise ValueError("Incorrect launch measurements")

    def predictors(self, h: int, moisture: np.ndarray) -> np.ndarray:
        """Compute normalized features on the common 24 km target domain."""
        if not 1 <= h <= 18:
            raise ValueError("Invalid lead")
        wind = self.wave[0]
        col, row, cx, cy, _ = tr.grid()
        x, y = col[front.IND], row[front.IND]
        path = self.paths[h] - self.age * wind[0]
        sx, sy = path[(slice(None), *front.IND)]
        obs = tr.sample(self.obs, x + sx, y + sy, edge=False)
        # The launch already encodes ATMS age and missing channels. Never
        # interpret a zero-filled microwave swath as clear air.
        p, change, u, v, t, td = tr.sample(
            np.stack(
                [
                    self.state[h, 0],
                    self.state[h, 0] - self.state[max(0, h - 3), 0],
                    *self.state[h, [3, 4, 1, 2]],
                ]
            ),
            cx[front.IND],
            cy[front.IND],
        )
        yy, yx = np.gradient(row + self.paths[h, 1])
        xy, xx = np.gradient(col + self.paths[h, 0])
        stretch = np.square(xx) + np.square(yy) + np.square(xy) + np.square(yx)
        kinematic = np.stack(
            [
                wind[h, 0] / 6,
                wind[h, 1] / 6,
                spin.curl(wind[h]) * 4,
                spin.divergence(wind[h]) * 4,
                np.log1p(stretch) / 2,
            ]
        )
        drivers = np.stack(
            [
                p / 10,
                change / 3,
                u / 9,
                v / 9,
                t / 12,
                (t - td + 10) / 9,
                np.full_like(x, (h - 9) / 9),
            ]
        )
        features = np.concatenate(
            [
                obs,
                drivers,
                kinematic[(slice(None), *front.IND)],
                moisture[(slice(None), *front.IND)],
            ]
        )
        if features.shape != (CHANNELS, *front.SIZE):
            raise ValueError("Invalid water features")
        return bands.encode(front.reduce(features, 2))

    def evolve(self, leads: tuple = front.LEADS) -> Iterator[tuple]:
        """Run continuously. Only subsample at output."""
        for h, packet in enumerate(water.forecast(self.state, self.wave[1]), 1):
            yield h, packet, self.predictors(h, packet) if h in leads else None


def load(path: Path, device: str = "cpu") -> clear.ClearingNet:
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["version"] != VERSION or ck["front"] != front.VERSION:
        raise ValueError("Unexpected air-mass model")
    net = clear.ClearingNet(ck["width"], channels=CHANNELS)
    net.load_state_dict(ck["model"])
    if not all(torch.isfinite(t).all() for t in net.state_dict().values()):
        raise ValueError("Invalid air-mass model")
    net.omit_water = ck["omit_water"]
    return net.eval().to(device)


@torch.inference_mode()
def predict(features: np.ndarray, model: clear.ClearingNet) -> np.ndarray:
    """Estimate two radiances, cooling/warming probabilities and four fractions."""
    if features.shape[1:] != (CHANNELS, *clear.SHAPE) or features.dtype != np.int8:
        raise ValueError("Incorrect air-mass predictors")
    device = next(model.parameters()).device
    x = torch.from_numpy(features).to(device).float() / bands.SCALE
    if model.omit_water:
        x[:, MOIST] = 0
    raw = model(x)
    out = (
        torch.cat([raw[:, :2], raw[:, 2:4].sigmoid(), clear.fractions(raw)], 1)
        .cpu()
        .numpy()
    )
    if not np.isfinite(out).all():
        raise ValueError("Invalid air-mass forecast")
    return out
