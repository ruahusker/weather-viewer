"""Observation-only Pacific cyclone development network and hourly station features.

Inputs end one hour before each origin for NDBC. GOES and ATMS use their own
issue-causal archives. The model predicts changes, including deepening under
low pressure, instead of learning a prescribed cyclone track.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .pacific_obs import SITES

LOG = logging.getLogger(__name__)
LAGS = (1, 2, 4, 7, 13, 25)
LEADS = 18
COORDS = np.array(list(SITES.values()), np.float32)
SCALE = np.array([5.0, 6.0, 6.0], np.float32)


def project(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lat, lon = coords.T
    return (
        np.rint(119.5 + (lat - 44) * 111.2 / 21).astype(int),
        np.rint(191.5 + (lon + 110) * np.cos(np.deg2rad(lat)) * 111.2 / 21).astype(int),
    )


def sensor_features(
    images: np.ndarray, kind: str, coords: np.ndarray = COORDS
) -> np.ndarray:
    """Local and upstream raw sensors, confidence, flow rotation and convergence."""
    row, col = project(coords)
    offsets = np.array([[0, 0], [0, -4], [0, 4], [-4, 0], [4, 0], [0, -10]])
    r = row[:, None] + offsets[:, 0]
    c = col[:, None] + offsets[:, 1]
    if (
        (r < 0).any()
        or (c < 0).any()
        or (r >= images.shape[2]).any()
        or (c >= images.shape[3]).any()
    ):
        raise ValueError("Stations outside satellite grid")
    x = images[:, :, r, c].transpose(0, 2, 3, 1).astype(np.float32)
    ok = x > 0
    if kind == "flow":
        uv = np.where(ok[..., :8], (x[..., :8] - 128) * (85 / 127 / 30), 0)
        uv *= np.clip((x[..., 8:] - 1) / 100, 0, 1)
        dx = uv[:, :, 2] - uv[:, :, 1]
        dy = uv[:, :, 4] - uv[:, :, 3]
        curl = dx[..., 1::2] - dy[..., ::2]
        div = dx[..., ::2] + dy[..., 1::2]
        return np.concatenate(
            [
                uv.mean(2),
                uv[:, :, -1],
                curl,
                div,
                x[..., 8].mean(2, keepdims=True) / 255,
            ],
            -1,
        )
    if kind == "ir":
        vals = (x - 130) / 65
    elif kind == "microwave":
        vals = (x - 150) / 65
    else:
        raise ValueError("Unknown sensor")
    vals = np.where(ok, vals, 0.0)
    return np.concatenate(
        [vals.mean(2), vals[:, :, -1], ok.mean((2, 3))[..., None]], -1
    ).astype(np.float32)


def features(hist: np.ndarray, sat: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """B x 6 lags x S x 3. Missing stations never enter pressure contrasts."""
    lat, lon = COORDS.T
    dx = (lon[None] - lon[:, None]) * 87
    dy = (lat[None] - lat[:, None]) * 111
    kernel = np.exp(-(dx**2 + dy**2) / (2 * 310**2)) * (1 - np.eye(len(lat)))
    current = hist[:, 0]
    kernel = kernel.astype(np.float32)
    valid = np.isfinite(current).astype(np.float32)
    centered = (current - [1013.25, 0, 0]) / [12.0, 9.0, 9.0]
    contrast = np.nan_to_num(centered)[:, None] - np.nan_to_num(centered)[:, :, None]
    weights = kernel[None, :, :, None] * valid[:, None] * valid[:, :, None]
    diff = contrast * weights / weights.sum(2, keepdims=True).clip(0.1)
    gradients = [
        diff.sum(2),
        (diff * dx[None, :, :, None] / 310).sum(2),
        (diff * dy[None, :, :, None] / 310).sum(2),
    ]
    lagged = (hist[:, 1:] - current[:, None]) / SCALE
    annual = hours[:, None] * (2 * np.pi / (365.2425 * 24))
    clock = np.stack(
        np.broadcast_arrays(
            (lat - 39) / 10.0, (lon + 123) / 8.0, np.cos(annual), np.sin(annual)
        ),
        -1,
    )
    lagged = lagged.transpose(0, 2, 1, 3).reshape(len(hist), len(lat), -1)
    x = np.concatenate(
        [centered, valid, lagged, np.isfinite(lagged), *gradients, clock, sat], -1
    )
    return np.nan_to_num(x).clip(-5, 5).astype(np.float32)


class DevelopmentNet(nn.Module):
    """Joint local pressure, vector wind and falling-low probability, hourly F01–18."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(width, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 96),
            nn.SiLU(),
        )
        self.head = nn.Linear(96, LEADS * 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x)).reshape(*x.shape[:-1], LEADS, 4)


def year_data(archives: Path, root: Path, year: int) -> tuple[np.ndarray, ...]:
    """Build a single split. Never cross a split boundary for histories or labels."""
    out = root / f"examples-{year}.npz"
    if out.exists():
        with np.load(out) as saved:
            return tuple(saved[key] for key in ("x", "anchor", "obs", "hours"))
    with np.load(root / "obs" / f"moorings-{year}.npz") as file:
        if list(file["stations"]) != list(SITES):
            raise ValueError("Mooring order mismatch")
        obs, start = file["obs"], int(file["first"])
    idx = np.arange(36, len(obs) - LEADS, 12)
    hours = idx + start
    history = obs[idx[:, None] - np.array(LAGS)]
    target = obs[idx[:, None] + np.arange(1, LEADS + 1)].transpose(0, 2, 1, 3)
    sensors = []
    for name, kind, cadence in (
        ("goes_flow_v1", "flow", 12),
        ("goes_v2", "ir", 12),
        ("atms_v2", "microwave", 6),
    ):
        path = archives / name / f"{name}_{year}_{cadence}h.npz"
        if not path.exists() and year < 2023 and kind == "microwave":
            sensors.append(np.zeros((len(idx), len(SITES), 13), np.float32))
            continue
        with np.load(path) as file:
            stamps = file["hours"]
            ids = np.searchsorted(stamps, hours)
            if (ids >= len(stamps)).any() or not np.array_equal(stamps[ids], hours):
                raise ValueError("Satellite time alignment")
            features_by_time = sensor_features(file["data"], kind)
            sensors.append(features_by_time[ids])
    x = features(history, np.concatenate(sensors, -1), hours)
    np.savez(out, x=x, anchor=history[:, 0], obs=target, hours=hours)
    return x, history[:, 0], target, hours


def targets(years: list[tuple[np.ndarray, ...]]) -> tuple[np.ndarray, ...]:
    x, anchor, t, _ = [np.concatenate(values) for values in zip(*years)]
    keep = np.isfinite(anchor[..., 0])
    t, anchor = t[keep], anchor[keep][:, None]
    # Pressure fall relative to the last withheld-lag report, growing with lead.
    fall = (
        t[..., 0] - anchor[..., 0] <= -np.maximum(2.0, 0.4 * (np.arange(LEADS) + 2))
    ) & (t[..., 0] < 1010.0)
    delta = (t - anchor) / SCALE
    return x[keep], delta, fall.astype(np.float32), t[..., 0]


def score(model: DevelopmentNet, samples: tuple, device: str) -> dict:
    x, y, event, pressure = samples
    with torch.inference_mode():
        model.eval()
        pred = (
            torch.cat([model(b) for b in torch.from_numpy(x).to(device).split(1024)])
            .cpu()
            .numpy()
        )
    ok = np.isfinite(y[..., 0])
    prob = 1 / (1 + np.exp(-pred[..., 3].clip(-30, 30)))
    annual = event[ok].mean()
    result = {
        "cases": len(x),
        "pairs": int(ok.sum()),
        "deepening_rate": float(annual),
        "brier": float(np.mean((prob[ok] - event[ok]) ** 2)),
    }
    for key, v in (("net", pred[..., :3]), ("persistence", 0.0)):
        err = (v - y) * SCALE
        wind = np.hypot(err[..., 1], err[..., 2])
        result[key] = {
            "pressure_mae": float(np.nanmean(abs(err[..., 0]))),
            "wind_vector_mae": float(np.nanmean(wind)),
            "low_mae": float(np.nanmean(abs(err[..., 0][pressure < 1005]))),
            "fall_mae": float(np.nanmean(abs(err[..., 0][event > 0]))),
        }
    return result


def train(
    archives: Path, root: Path, device: str, *, emphasize_lows: bool = False
) -> None:
    """Select only on 2024. Reserve winter 2026 for the paired follow-up."""
    import json

    rng = np.random.default_rng(3701)
    torch.manual_seed(3701)
    train_x, y, fall, pressure = targets(
        [year_data(archives, root, k) for k in (2021, 2022, 2023)]
    )
    dev = targets([year_data(archives, root, 2024)])
    model = DevelopmentNet(train_x.shape[-1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    importance = 1 + 0.3 * fall
    if emphasize_lows:
        importance += 1.5 * fall + 1.0 * (pressure < 1005.0)
    tensors = [
        torch.from_numpy(a).to(device)
        for a in (
            train_x,
            np.nan_to_num(y),
            fall,
            np.isfinite(y).astype(np.float32),
            importance.astype(np.float32),
        )
    ]
    best = float("inf")
    name = "cyclone-low" if emphasize_lows else "cyclone"
    dest = root / f"{name}.pt"
    for epoch in range(36):
        model.train()
        for indices in np.array_split(
            rng.permutation(len(train_x)), max(1, len(train_x) // 768)
        ):
            idx = torch.from_numpy(indices).to(device)
            xb, target, event, mask, weights = [a.index_select(0, idx) for a in tensors]
            p = model(xb)
            residual = F.smooth_l1_loss(p[..., :3], target, reduction="none", beta=0.5)
            bce = F.binary_cross_entropy_with_logits(p[..., 3], event, reduction="none")
            loss = (residual * mask * weights[..., None]).mean() + 0.12 * (
                bce * mask[..., 0]
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        result = score(model, dev, device)
        cost = (
            result["net"]["pressure_mae"]
            + 0.45 * result["net"]["wind_vector_mae"]
            + 2.0 * result["brier"]
        )
        if emphasize_lows:
            cost += 0.18 * result["net"]["low_mae"] + 0.22 * result["net"]["fall_mae"]
        if cost < best:
            best, best_epoch = cost, epoch
            torch.save(
                {
                    "width": train_x.shape[-1],
                    "state": {k: v.cpu() for k, v in model.state_dict().items()},
                    "epochs": epoch + 1,
                    "emphasize_lows": emphasize_lows,
                    "split": "2021-23/2024",
                },
                dest,
            )
        LOG.info("epoch %d development %.4f best %.4f", epoch + 1, cost, best)
        if epoch - best_epoch >= 7:
            break
    model.load_state_dict(
        torch.load(dest, map_location=device, weights_only=True)["state"]
    )
    report = {
        "device": device,
        "train_cases": len(train_x),
        "epochs": best_epoch + 1,
        "development": score(model, dev, device),
    }
    if not emphasize_lows:
        report["test"] = score(
            model, targets([year_data(archives, root, 2025)]), device
        )
    (root / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("Cyclone scores %s", report)


def infer(
    checkpoint: Path, x: np.ndarray, anchor: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Physical units, abstaining for variables that have no observation anchor."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = DevelopmentNet(ck["width"])
    model.load_state_dict(ck["state"])
    with torch.inference_mode():
        pred = model.eval()(torch.from_numpy(x)).numpy()
    forecasts = anchor[..., None, :] + pred[..., :3] * SCALE
    valid = np.isfinite(anchor[..., 0])
    forecasts[~valid] = np.nan
    deepening = 1 / (1 + np.exp(-pred[..., 3].clip(-30, 30)))
    return forecasts, np.where(valid[..., None], deepening, 0.0)


def realtime_inputs(
    hour: int,
    reports: np.ndarray,
    flow: np.ndarray,
    ir: np.ndarray,
    microwave: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the same right-closed station bins and timestamp filters as training."""
    from .pacific_obs import BLIND, eligible

    history = np.full((1, len(LAGS), len(SITES), 3), np.nan, np.float32)
    usable = eligible(reports, hour * 3600, 27 * 3600)
    for j, station in enumerate(SITES):
        if station in BLIND:
            continue
        rows = usable[usable["station"] == station]
        for k, lag in enumerate(LAGS):
            end = (hour - lag) * 3600
            values = rows[(rows["time"] <= end) & (rows["time"] > end - 3600)]
            for n, key in enumerate(("p", "u", "v")):
                if np.isfinite(values[key]).any():
                    history[0, k, j, n] = np.nanmean(values[key])
    inputs = [(flow, "flow"), (ir, "ir"), (microwave, "microwave")]
    sensors = np.concatenate([sensor_features(a[None], kind) for a, kind in inputs], -1)
    return features(history, sensors, np.array([hour])), history[:, 0]


def constrain_forecast(
    grid,
    trajectory: np.ndarray,
    weight: np.ndarray,
    predictions: np.ndarray,
    deepening: np.ndarray,
) -> np.ndarray:
    """Use bounded site innovations over water. Do not impose a cyclone minimum."""
    from .pacific_analysis import OFFSET, SURFACE, interpolate, points, sample
    from .pacific_obs import DTYPE

    out = trajectory.copy()
    sites = np.zeros(len(SITES), dtype=DTYPE)
    sites["lat"], sites["lon"] = COORDS.T
    xy = points(grid, *COORDS.T)
    for h in range(1, min(LEADS + 1, len(out))):
        prior = sample(out[h, list(SURFACE)], xy) + OFFSET
        residual = predictions[:, h - 1] - prior
        quality = 0.6 + 0.25 * deepening[:, h - 1]
        corrected = interpolate(grid, weight, sites, residual.clip(-12, 12), quality)
        out[h, list(SURFACE)] += 0.75 * corrected
    return out
