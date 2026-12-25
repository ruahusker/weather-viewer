"""Paired radar verification of forecast location, coverage and storm structure."""

from __future__ import annotations

import cv2
import numpy as np

from .storm_features import ECHO_KEYS
from .storm_model import LEVELS

INDEX = (0, 3, 6, 8)
THRESHOLDS = LEVELS[list(INDEX)]
HOURS = {"1-12": (1, 12), "1-3": (1, 3), "4-6": (4, 6), "7-12": (7, 12)}


def counts(
    rows: np.ndarray,
    cols: np.ndarray,
    y: np.ndarray,
    v: np.ndarray,
    p: np.ndarray | None = None,
) -> np.ndarray:
    """Common valid pixels only. Do not infer clear weather from missing data."""
    valid = np.isfinite(y) & np.isfinite(v)
    if v.shape != y.shape or y.shape != (len(rows), len(ECHO_KEYS)):
        raise ValueError("Mismatched radar verification grids")
    row = rows.astype(int) - int(rows.min())
    col = cols.astype(int) - int(cols.min())
    shape = (int(row.max()) + 1, int(col.max()) + 1)
    if max(shape) > 256 or (row < 0).any() or (col < 0).any():
        raise ValueError("Expected an individual verification tile")
    grid = np.zeros((*shape, 3), np.float32)
    grid[row, col] = valid
    # All 33 km neighborhoods use the same valid fraction for each method.
    support = cv2.blur(grid, (11, 11), borderType=cv2.BORDER_CONSTANT)[row, col]
    centers = (support >= 0.5) & valid
    observed = (y[..., None] >= THRESHOLDS) & valid[..., None]
    predicted = (v[..., None] >= THRESHOLDS) & valid[..., None]
    brier = (
        (np.square(p[..., INDEX] - observed) * valid[..., None]).sum(0, dtype=float)
        if (p is not None)
        else np.zeros((3, len(INDEX)))
    )
    n = np.broadcast_to(valid.sum(0)[:, None], brier.shape)
    result = [n, observed.sum(0), predicted.sum(0), (observed & predicted).sum(0), brier]
    moments = []
    buf = np.zeros((*shape, 3 * len(INDEX)), np.float32)
    for use in (observed, predicted):
        buf[row, col] = use.reshape(len(row), -1)
        mean = cv2.blur(buf, (11, 11), borderType=cv2.BORDER_CONSTANT)[row, col]
        moments.append(mean.reshape(use.shape) * (centers / np.maximum(support, 0.1))[..., None])
        # Count the starts and ends of continuous runs along rows and columns.
        # Missing neighbors are excluded. Count isolated pixels independently.
        edges = np.zeros(buf.shape[-1])
        for field, mask in ((buf, grid), (buf.swapaxes(0, 1), grid.swapaxes(0, 1))):
            pair = (mask[:, :-1] * mask[:, 1:]).astype(bool)
            diff = np.diff(field, axis=1).reshape(*pair.shape, len(INDEX))
            edges += ((diff != 0) & pair[..., None]).sum((0, 1)).ravel()
        adjacent = cv2.blur(buf, (3, 3), borderType=cv2.BORDER_CONSTANT)[row, col]
        isolated = ((adjacent.reshape(use.shape) < 0.15) & use).sum(0)
        result.extend((edges.reshape(brier.shape), isolated))
    a, b = moments
    result.extend(((2 * a * b).sum(0, dtype=float), (a * a + b * b).sum(0, dtype=float)))
    return np.stack(result, axis=-1)


def ratio(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def summarize(data: np.ndarray) -> dict:
    """Pool sufficient statistics only after selecting the verification group."""
    result = {}
    for k, name in enumerate(ECHO_KEYS):
        block = {}
        for j, threshold in enumerate(THRESHOLDS):
            n, obs, fcst, hit, err, edge, single, pred_edge, pred_single, num, den = data[k, j]
            block[str(int(threshold))] = {
                "pairs": int(n),
                "observed": int(obs),
                "forecast": int(fcst),
                "hits": int(hit),
                "csi": ratio(hit, obs + fcst - hit),
                "detection": ratio(hit, obs),
                "false_alarm_ratio": ratio(fcst - hit, fcst),
                "false_positive_rate": ratio(fcst - hit, n - obs),
                "bias": ratio(fcst, obs),
                "brier": ratio(err, n),
                "fss_33km": ratio(num, den),
                "observed_edges": ratio(edge, obs),
                "forecast_edges": ratio(pred_edge, fcst),
                "observed_singletons": ratio(single, obs),
                "forecast_singletons": ratio(pred_single, fcst),
            }
        result[name] = block
    return result


def groups(data: np.ndarray, leads: np.ndarray, *, hourly: bool = False) -> dict:
    bins = HOURS.copy()
    if hourly:
        bins.update({str(h): (h, h) for h in range(1, 13)})
    return {
        name: summarize(data[(leads >= first) & (leads <= last)].sum(0))
        for name, (first, last) in bins.items()
    }


def gain(
    data: np.ndarray,
    baseline: np.ndarray,
    weeks: np.ndarray,
) -> dict:
    """Brier skill of the unaltered probabilistic forecast. Resample whole weeks."""
    if (
        not len(weeks)
        or data.shape != baseline.shape
        or not np.array_equal(data[..., :2], baseline[..., :2])
    ):
        raise ValueError("Unpaired probability evaluation")
    blocks = np.unique(weeks)
    loss = np.stack([data[..., 4], baseline[..., 4]], axis=-1)
    samples = np.stack([loss[weeks == k].sum(0) for k in blocks])
    repeat = np.random.default_rng(79119).multinomial(
        len(blocks), np.full(len(blocks), 1 / len(blocks)), size=1500
    )
    a, b = np.einsum("wb,bijk->wijk", repeat, samples).transpose(3, 0, 1, 2)
    interval = np.quantile(1 - a / np.maximum(b, 1e-9), (0.025, 0.975), axis=0)
    errors = loss.sum(0)
    result = {}
    for k, name in enumerate(ECHO_KEYS):
        result[name] = {}
        for j, level in enumerate(THRESHOLDS):
            sim, ref = errors[k, j]
            result[name][str(int(level))] = {
                "skill": 1 - float(sim / ref) if ref else None,
                "interval": interval[:, k, j].tolist() if ref else None,
                "weeks": len(blocks),
            }
    return result
