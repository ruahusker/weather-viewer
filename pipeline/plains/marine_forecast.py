"""Offline pressure and wind forecasts at reporting Pacific buoys.

The published surface network predicts at land stations. This separate
experiment forecasts changes at the moorings themselves. A launch has 27
right-closed hourly bins, ending one hour before issue. No future observations,
gridded forecast, reference model or forecast verification enters inference.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

HISTORY = 27
LAGS = (0, 1, 2, 3, 4, 6, 8, 11, 15, 19, 24, 26)
LEADS = 19
INPUTS = ("PRES_hPa", "U_ms", "V_ms", "ATMP_C")
WIDTH = len(LAGS) * 12 + 4


def history_features(history: np.ndarray, issue: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode only past measurements, retaining separate missing-data indicators.

    The first three columns at the most recent hour are the anchors. Forecasts
    with a missing anchor stay missing even when neighboring reports exist.
    """
    if (
        history.ndim != 4
        or history.shape[1] != HISTORY
        or history.shape[-1] != len(INPUTS)
        or issue.shape != (len(history),)
        or issue.dtype.kind not in "iu"
        or np.isinf(history).any()
    ):
        raise ValueError("Invalid buoy history or issue time")
    x = np.asarray(history[:, -1 - np.asarray(LAGS)], dtype=np.float32)
    anchor = x[:, 0, :, :3].copy()
    centered = (x - np.array([1014, 0, 0, 10], "f")) / np.array([12, 8, 8, 8], "f")
    delta = (x - x[:, :1]) / np.array([6, 6, 6, 3], "f")
    features = np.concatenate((centered, delta, np.isfinite(x)), axis=-1)
    features = np.nan_to_num(features, copy=False).clip(-6, 6)
    batch, _, count, _ = features.shape
    out = np.empty((batch, count, WIDTH), np.float32)
    out[..., :-4] = features.transpose(0, 2, 1, 3).reshape(batch, count, -1)
    daily = (issue % 24) * (math.pi / 12)
    yearly = issue * (2 * math.pi / (24 * 365.2425))
    out[..., -4:] = np.stack(
        (np.sin(daily), np.cos(daily), np.sin(yearly), np.cos(yearly)), axis=1
    )[:, None, :]
    return out, anchor


def geometry(stations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Station coordinates and four fixed neighborhood averages in Pacific waters."""
    if (
        stations.ndim != 2
        or stations.shape[1] != 2
        or len(stations) < 3
        or not np.isfinite(stations).all()
        or len(np.unique(stations, axis=0)) != len(stations)
    ):
        raise ValueError("Invalid mooring coordinates")
    lat, lon = np.asarray(stations, np.float64).T
    if not ((lat > 25) & (lat < 65) & (lon > -180) & (lon < -115)).all():
        raise ValueError("Expected North Pacific latitude, longitude")
    mean_lat = 0.5 * (lat[None, :] + lat[:, None])
    east = 111.2 * (lon[None, :] - lon[:, None]) * np.cos(np.deg2rad(mean_lat))
    north = 111.2 * (lat[None, :] - lat[:, None])
    distance = np.hypot(east, north)
    neighbors = ~np.eye(len(lat), dtype=bool)

    def average(radius: float) -> np.ndarray:
        w = np.exp(-distance / radius) * neighbors
        return w / w.sum(axis=1, keepdims=True)

    local, regional = average(160), average(560)
    direction = local / np.maximum(distance, 1)
    mixing = np.concatenate((local, regional, east * direction, north * direction), axis=0)
    locations = np.column_stack(((lat - 45) / 10, (lon + 130) / 10))
    return locations.astype("f"), mixing.astype("f")


def residual_scale() -> np.ndarray:
    """Common training scales for pressure and the two wind components."""
    dt = np.arange(1, LEADS + 1, dtype=np.float32)
    dp = 0.65 * dt ** 0.85 + 0.35
    dw = 1.75 * dt ** 0.42
    return np.stack((dp, dw, dw), axis=1)


class MarineForecaster(nn.Module):
    """Predict hourly increments relative to the last measured pressure and wind."""

    def __init__(self, stations: np.ndarray) -> None:
        super().__init__()
        locations, weights = geometry(stations)
        self.register_buffer("locations", torch.from_numpy(locations))
        self.register_buffer("weights", torch.from_numpy(weights))
        self.station = nn.Sequential(
            nn.Linear(WIDTH + 2, 96), nn.SiLU(), nn.Linear(96, 48), nn.SiLU()
        )
        self.readout = nn.Sequential(
            nn.Linear(5 * 48 + 2, 128),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, LEADS * 3),
        )

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1:] != (len(self.locations), WIDTH):
            raise ValueError("Unexpected station count or feature width")
        batch, count, _ = x.shape
        loc = self.locations.expand(batch, -1, -1)
        enc = self.station(torch.cat((x, loc), dim=-1))
        context = torch.matmul(self.weights, enc)
        context = context.reshape(batch, 4, count, 48).transpose(1, 2).flatten(2)
        result = self.readout(torch.cat((enc, context, loc), dim=-1))
        return result.reshape(batch, count, LEADS, 3).transpose(1, 2)


def restore(change: np.ndarray, anchor: np.ndarray) -> np.ndarray:
    """Reconstruct physical units. Never infer winds from just one component."""
    if (
        anchor.ndim != 3
        or anchor.shape[-1] != 3
        or change.shape != (len(anchor), LEADS, anchor.shape[1], 3)
        or not np.isfinite(change).all()
        or np.isinf(anchor).any()
    ):
        raise ValueError("Invalid buoy forecast")
    out = anchor[:, None] + change * residual_scale()[None, :, None, :]
    out[..., 0] = np.clip(out[..., 0], 900, 1060)
    wind = out[..., 1:]
    wind[~np.isfinite(wind).all(-1)] = np.nan
    speed = np.hypot(wind[..., 0], wind[..., 1])
    wind /= np.maximum(speed[..., None] / 65, 1)
    return out
