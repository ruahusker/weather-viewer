"""Fit and check temperature adjustments from prior COOP observations."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import ground
from .coverage import HORIZON
from .ground_response import (
    GROUPS,
    NAMES,
    SIZE,
    WEATHER,
    Response,
    design,
    project,
    weather,
)
from .local_bias import locations
from .records import surface_history
from .reforecast import HOURS, Replay
from .training import TrainingBudget

LOG = logging.getLogger(__name__)


@dataclass
class Block:
    times: np.ndarray
    lead: int
    truth: np.ndarray
    met: np.ndarray
    ground: tuple[np.ndarray, ...]


def blocks(replay: Replay, stride: int, mode: str = "full"):
    ids, pts = locations()
    if not np.array_equal(ids, replay.ids):
        raise ValueError("Wrong site order")
    budget = TrainingBudget()
    for first, last, data in replay.blocks():
        times = np.arange(first + (replay.start - first) % stride, min(replay.end - HORIZON, last), stride)
        if not len(times):
            continue
        budget.yield_capacity()
        reports = surface_history(first, int(times[-1] + HORIZON))
        data_ground = ground.fetch_hours(times)
        if mode != "full":
            for i, stamp in enumerate(times):
                data_ground[i] = ground.thin(data_ground[i], stamp, mode)
        land = project(pts, data_ground)
        init = data[times - first, 0].astype(np.float32)
        for j, h in enumerate(HOURS[1:], start=1):
            f = data[times - first, j].astype(np.float32)
            y = reports[(times - first + h)[:, None], ids, :2].astype(np.float32)
            yield Block(times, int(h), y - f[..., :2], weather(f, init, times + h), land)


def estimate(replay: Replay, stride: int = 17) -> Response:
    """Joint fit with a nuisance weather term to separate background errors."""
    n = (sum(SIZE) + 1) * WEATHER
    gram = np.zeros((len(GROUPS), n, n), np.float64)
    rhs = np.zeros((len(GROUPS), n, 2), np.float64)
    count = np.zeros(len(GROUPS), np.int64)
    for b in blocks(replay, stride):
        g = next(i for i, (lo, hi) in enumerate(GROUPS) if lo <= b.lead <= hi)
        ok = np.isfinite(b.truth).all(-1)
        residual = b.truth[ok].clip(-14, 14)
        parts = [design(land[ok], b.met[ok]) for land in b.ground]
        x = np.column_stack([*parts, b.met[ok]]).astype(np.float32)
        gram[g] += x.T @ x
        rhs[g] += x.T @ residual
        count[g] += len(x)
    coef = tuple(np.zeros((HORIZON + 1, size * WEATHER, 2), np.float32) for size in SIZE)
    for g, (lo, hi) in enumerate(GROUPS):
        penalty = np.eye(n) * max(200, count[g] * 0.0018)
        fit = np.linalg.solve(gram[g] + penalty, rhs[g])
        cut = SIZE[0] * WEATHER
        coef[0][lo : hi + 1] = fit[:cut]
        coef[1][lo : hi + 1] = fit[cut:-WEATHER]
    LOG.info("Ground response on %s matched pairs", count.tolist())
    return Response(coef, np.zeros((HORIZON + 1, 2, 2), np.float32), {"train": replay.meta})


def candidate_rows(replay: Replay, model: Response, stride: int = 11, mode: str = "full"):
    for b in blocks(replay, stride, mode):
        forecast = np.stack(
            [model.shift(k, b.lead, design(area, b.met)) for k, area in enumerate(b.ground)], -2
        )
        yield b, forecast


def evaluate(
    replay: Replay, model: Response, selection: bool, stride: int = 11, mode: str = "full"
) -> dict:
    """Choose changes by variable and lead band, requiring repeatability across weeks."""
    periods = (replay.end - replay.start) // (24 * 7) + 1
    scores = np.zeros((len(GROUPS), 2, 2, periods, 5), np.float64)
    counts = np.zeros(scores.shape[:-1], np.int64)
    gains = np.arange(5) * 0.25
    evaluation = {}
    for b, forecast in candidate_rows(replay, model, stride, mode):
        index = (b.times - replay.start) // (24 * 7)
        g = next(i for i, (lo, hi) in enumerate(GROUPS) if lo <= b.lead <= hi)
        for k in range(2):
            ok = np.isfinite(b.truth) & (np.max(np.abs(b.ground[k]), -1, keepdims=True) > 0.03)
            np.add.at(counts[g, k], (slice(None), index), ok.sum(1).T)
            for j, gain in enumerate(gains):
                adjusted = np.abs(b.truth - gain * forecast[..., k, :])
                error = np.where(ok, adjusted, 0).sum(1, dtype=np.float64)
                np.add.at(scores[g, k, :, :, j], (slice(None), index), error.T)
    for g, (lo, hi) in enumerate(GROUPS):
        summary = {}
        for k, name in enumerate(NAMES):
            for c, var in enumerate(("temp_f", "dew_f")):
                total = scores[g, k, c].sum(0)
                n = int(counts[g, k, c].sum())
                active = counts[g, k, c] >= 50
                wins = (scores[g, k, c][active] < scores[g, k, c][active, :1]).sum(0)
                if selection:
                    best, use = 0.002, 0.0
                    for j, strength in enumerate(gains[1:], start=1):
                        value = 1 - total[j] / max(total[0], 1) - 0.001 * strength
                        stable = active.sum() >= 5 and wins[j] >= 0.58 * active.sum()
                        if n >= 15000 and stable and value > best:
                            use, best = strength, value
                    model.gain[lo : hi + 1, k, c] = use
                chosen = float(model.gain[lo, k, c])
                mae = total / max(n, 1)
                result = {
                    "n": n,
                    "weeks": int(active.sum()),
                    "gain": chosen,
                    "wins": wins.tolist(),
                    "mae": round(float(mae[int(4 * chosen)]), 6),
                    "candidate_mae": mae.round(6).tolist(),
                }
                LOG.info("%d-%d %s %s %s", lo, hi, name, var, result)
                summary[name + "_" + var] = result
        evaluation[str(hi)] = summary
    if selection:
        model.info["selection"] = replay.meta
    return evaluation


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("weights", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selection", type=Path)
    mode.add_argument("--test", type=Path)
    args = ap.parse_args()
    data = Replay(args.source)
    if args.selection:
        dev = Replay(args.selection, independent=False)
        if not dev.meta["selection"] or dev.start < data.end:
            raise ValueError("Ground periods overlap")
        fitted = estimate(data)
        sparse = evaluate(dev, fitted, True, mode="sparse")
        sparse_gain = fitted.gain.copy()
        full = evaluate(dev, fitted, True)
        fitted.gain = np.minimum(fitted.gain, sparse_gain)
        fitted.info["both_networks"] = True
        result = {"sparse": sparse, "full": full, "gains": fitted.gain.tolist()}
        LOG.info("Conservative gains %s", fitted.gain[[1, 6, 24, HORIZON]].tolist())
        fitted.save(args.weights)
        path = args.weights.with_suffix(".json")
    else:
        fitted = Response.load(args.weights)
        prior = fitted.info["selection"]
        if prior["end"] > data.start or any(
            prior[k] != data.meta[k]
            for k in ("members", "calibration", "terrain", "projection", "softness")
        ):
            raise ValueError("Different ground response networks or time periods")
        from .release import digest

        result = {
            "sparse": evaluate(data, fitted, False, mode="sparse"),
            "full": evaluate(data, fitted, False),
            "model": digest(args.weights),
            "first": data.start,
            "end": data.end,
            "gains": fitted.gain.tolist(),
        }
        path = args.test
    path.write_text(json.dumps(result, indent=2, allow_nan=False))
