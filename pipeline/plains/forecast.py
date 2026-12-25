"""Numerical forecasts shared by the verifier and the live publisher."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from .archive import catalog
from .network import PlainsNet, batch
from .records import FORECAST_HOURS, Window, target_ids
from .training import restore


def constrain(v: np.ndarray) -> np.ndarray:
    """Enforce physical relations on both station and interpolated forecasts."""
    np.clip(v[..., 0], -85, 132, out=v[..., 0])
    np.clip(v[..., 1], -95, np.minimum(v[..., 0], 93), out=v[..., 1])
    v[..., 4] = np.maximum(np.hypot(v[..., 2], v[..., 3]), v[..., 4])
    v[..., 5] = np.maximum(v[..., 4], v[..., 5])
    np.clip(v[..., 6], -70, 75, out=v[..., 6])
    np.clip(v[..., 7], 0, 100, out=v[..., 7])
    np.clip(v[..., 8], 0, 10, out=v[..., 8])
    np.clip(v[..., 9], 0.4, 25, out=v[..., 9])
    np.clip(v[..., 10], 0, 1, out=v[..., 10])
    np.clip(v[..., 11], 0.01, 4, out=v[..., 11])
    np.clip(v[..., 12:], 0, 1, out=v[..., 12:])
    v[..., 17] = np.maximum(v[..., 10], v[..., 17])
    return v


def interpolate_profiles(window: Window, predictions: np.ndarray) -> np.ndarray:
    """Interpolate between predicted 00/12 UTC launches, anchored to observations.

    At intermediate hours this is smoothly evolving guidance from sparse
    soundings. No hourly radiosonde truth or fine vertical sounding is implied.
    """
    now = window.upper[:, 0]
    anchor = np.where(np.isfinite(now), now, predictions[:, 0])
    curves = np.concatenate([anchor[:, None], predictions], axis=1)
    t = (window.age[:, None] + FORECAST_HOURS[None, :]) / 12
    base = np.floor(t).astype(int)
    f = (t - base).astype(np.float32)[:, :, None, None, None]
    rows = np.arange(len(now))[:, None]
    hourly = curves[rows, base] * (1 - f) + curves[rows, base + 1] * f
    hourly[..., 1] = np.minimum(hourly[..., 0], hourly[..., 1])
    return hourly


class Forecaster:
    """An optional ensemble of independently trained PlainsNet checkpoints."""

    def __init__(self, paths: Sequence[Path]) -> None:
        if not paths:
            raise ValueError("No trained Plains checkpoint")
        self.models: list[PlainsNet] = []
        self.meta: list[dict] = []
        self.ids = target_ids(catalog()["surface"])
        self.q = torch.from_numpy(self.ids)
        for path in paths:
            net, metadata = restore(path)
            self.models.append(net)
            self.meta.append(metadata)

    @torch.inference_mode()
    def predict(self, window: Window, leads: np.ndarray = FORECAST_HOURS) -> tuple[np.ndarray, np.ndarray]:
        x = batch(window, leads)
        fields = profiles = None
        for net in self.models:
            station, upper = net(x, self.q)
            f, a = station.numpy(), upper.numpy()
            if not np.isfinite(f).all() or not np.isfinite(a).all():
                raise ValueError("Non-finite neural output")
            # Combine the second moment of temperature and the unconditional
            # mean of precipitation, not the conditional amounts in isolation.
            f[..., 9] = f[..., 9] ** 2 + f[..., 0] ** 2
            f[..., 11] *= f[..., 10]
            fields = f if fields is None else fields + f
            profiles = a if profiles is None else profiles + a
        fields /= len(self.models)
        profiles /= len(self.models)
        fields[..., 9] = np.sqrt(np.maximum(0.0, fields[..., 9] - fields[..., 0] ** 2))
        fields[..., 11] /= np.maximum(1.0e-9, fields[..., 10])
        # F00 means a station analysis, preserving reports where they exist.
        if 0 in leads:
            observed = window.surface[:, 0][:, self.ids][:, :, [0, 1, 2, 3, 4, 5, 6, 9, 10]]
            before = fields[:, leads == 0, :, :9]
            fields[:, leads == 0, :, :9] = np.where(
                np.isfinite(observed[:, None]), observed[:, None], before
            )
        return constrain(fields), profiles

    def hourly(self, window: Window) -> tuple[np.ndarray, np.ndarray]:
        if len(window.hours) != 1:
            raise ValueError("Use one initialization per live forecast")
        surface, profiles = self.predict(window)
        return surface[0], interpolate_profiles(window, profiles)[0]
