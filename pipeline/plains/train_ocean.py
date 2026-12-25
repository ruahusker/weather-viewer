"""Fit regional offshore responses to out-of-period inland temperature errors."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from . import buoys, ocean
from .archive import catalog
from .coverage import HORIZON
from .local_bias import locations
from .ocean import LEADS, SUBREGIONS, WIDTH, Marine
from .records import surface_history
from .reforecast import HOURS, Replay
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
PENALTY = 5.0


def baseline(times: np.ndarray, inputs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate buoy seasonal cycles and dispersion on training measurements only."""
    data = inputs.reshape(len(inputs), -1)
    a = ocean.season(times)
    gram = (a[:, :, None] * a[:, None, :]).reshape(len(a), 9).T @ np.isfinite(data)
    cov = gram.T.reshape(-1, 3, 3) + np.diag([0.001, 40.0, 40.0])
    normals = np.linalg.solve(cov, (np.nan_to_num(data).T @ a)[..., None])[..., 0]
    missing = ~np.isfinite(data).any(0)
    scale = np.ones(data.shape[1])
    scale[~missing] = np.nanstd((data - a @ normals.T)[:, ~missing], axis=0).clip(0.15, 200)
    return normals, scale


def residuals(replay: Replay) -> tuple[np.ndarray, np.ndarray]:
    """Station residuals, sampled at a three-hour interval, preserving missing reports."""
    idx = np.searchsorted(HOURS, LEADS)
    if not np.array_equal(HOURS[idx], LEADS) or not np.array_equal(locations()[0], replay.ids):
        raise ValueError("Mismatched buoy verification layout")
    budget = TrainingBudget()
    batches = []
    for first, last, block in replay.blocks():
        budget.yield_capacity()
        issue = np.arange(first, min(last, replay.end - HORIZON), 3)
        if not len(issue):
            continue
        y = surface_history(first, int(issue[-1] + HORIZON))[:, replay.ids, 0].astype(np.float32)
        delta = y[issue[:, None] - first + LEADS] - block[issue[:, None] - first, idx, :, 0]
        batches.append((issue, delta))
    return tuple(np.concatenate(items) for items in zip(*batches, strict=True))


def train(replay: Replay) -> Marine:
    ids, points = locations()
    stations = catalog()["surface"]
    states = np.array([stations[j]["state"] for j in ids])
    centers = np.array([np.mean(points[np.isin(states, s.split()), :2], axis=0) for s in SUBREGIONS])
    times, error = residuals(replay)
    mean = []
    for s in SUBREGIONS:
        block = error[:, :, np.isin(states, s.split())]
        n = np.isfinite(block).sum(2)
        mean.append(np.where(n >= 10, np.nansum(block, axis=2) / np.maximum(n, 1), np.nan))
    y = np.stack(mean, 2)
    first = replay.start - buoys.SPAN
    raw = buoys.history(first, replay.end)
    normals, scale = baseline(np.arange(first, replay.end), raw)
    model = Marine(
        normals,
        scale,
        centers,
        np.zeros((WIDTH, len(LEADS), len(SUBREGIONS))),
        {"gain": 0, "train": replay.meta},
    )
    x, ok = model.design(raw, first, times)
    if ok.sum() < 5000:
        raise ValueError("Insufficient offshore observation history")
    y = y[ok]
    x = x[ok]
    n = len(x)
    model.info["starts"] = n
    y = np.nan_to_num(y - np.nanmean(y, axis=0)).reshape(n, -1)
    cov = x.T @ x / n + PENALTY * np.eye(WIDTH)
    model.coefficients = np.linalg.solve(cov, x.T @ y / n).reshape(model.coefficients.shape)
    LOG.info("Fitted buoy response on %d of %d starts", n, len(times))
    return model


def choose(model: Marine, replay: Replay) -> None:
    if replay.start < model.info["train"]["end"] or not replay.meta["selection"]:
        raise ValueError("Overlapping offshore training and selection")
    model.info["selection"] = replay.meta
    times, error = residuals(replay)
    start = replay.start - buoys.SPAN
    x, ok = model.design(buoys.history(start, replay.end), start, times)
    delta = model.predict(x, LEADS) @ ocean.spatial(locations()[1], model.centers).T
    valid = times[:, None] + LEADS
    blocks, period = np.unique(valid // 672, return_inverse=True)
    month = period.reshape(valid.shape)
    error = error.astype(float)
    score = 0.0
    mae = np.nanmean(np.abs(error))
    mse = np.nanmean(error**2)
    stats = []
    for gain in (0.25, 0.50, 0.75, 1.0):
        change = error - gain * delta
        d = np.abs(error) - np.abs(change)
        wins = int((np.bincount(month.ravel(), weights=np.nansum(d, axis=2).ravel()) > 0).sum())
        improvement = 1 - np.nanmean(np.abs(change)) / mae
        rmse = 1 - np.sqrt(np.nanmean(change**2) / mse)
        metric = improvement - 0.0001 * gain
        stats.append(
            {"gain": gain, "improvement": float(improvement), "rmse_reduction": float(rmse), "wins": wins}
        )
        if (
            ok.sum() >= 800
            and len(blocks) >= 10
            and wins >= 0.60 * len(blocks)
            and metric > max(0.001, score)
            and rmse > 0
        ):
            model.info["gain"] = gain
            score = metric
    model.info["dev"] = {
        "available": int(ok.sum()),
        "total": len(times),
        "blocks": len(blocks),
        "trials": stats,
    }
    LOG.info("Offshore gain %s, development %s", model.gain, model.info["dev"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("selection", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    response = train(Replay(args.source))
    choose(response, Replay(args.selection, independent=False))
    response.save(args.out)
