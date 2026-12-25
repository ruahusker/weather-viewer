"""Estimate pressure-level adjustments and check them on withheld weeks.

The development year has only two nominal balloon launches per day.
Split by verifying time, grouping all forecasts for a given sounding.
Purge neighboring days on both sides of each block.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from .air import AirBlend
from .archive import catalog
from .calibration import Calibration
from .coverage import HORIZON
from .domain import pixel
from .forecast import Forecaster
from .interpolation import SURFACE_PROJECTION, Analysis
from .layer_calibration import (
    TARGETS,
    WIDTH,
    LayerCalibration,
    adjust,
    clock,
    context,
    difference,
    predictors,
)
from .products import LEVELS
from .records import History
from .training import TrainingBudget, parse_date, site_signature
from .verification import station_pixels
from .verify_columns import at_launch

LOG = logging.getLogger(__name__)
START = parse_date("2025-01-01")
END = parse_date("2026-01-01")
FIELDS = ("temp", "dew", "rh", "speed", "vector", "height")
TESTS = (("thermal", [0, 1, 2]), ("wind", [3, 4]), ("height", [5]))


def ridge(x: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Regularized regressions, downweighting large residuals and omitting missing targets."""
    out = np.zeros((x.shape[1], TARGETS), np.float32)
    for j, y in enumerate(delta.T):
        ok = np.isfinite(y)
        if ok.sum() < 2000:
            continue
        values = y[ok].astype(np.float64)
        z = x[ok].astype(np.float64)
        penalty = np.eye(z.shape[1]) * len(z) * 0.06
        penalty[0, 0] *= 0.15
        cutoff = max(0.01, 1.5 * np.mean(abs(values)))
        weight = 1.0
        for _ in range(3):
            block = z.T * weight
            beta = np.linalg.solve(block @ z + penalty, block @ values)
            weight = 1 / np.sqrt(1 + ((values - z @ beta) / cutoff) ** 2)
        out[:, j] = beta
    return out


def errors(f: np.ndarray, obs: np.ndarray) -> np.ndarray:
    delta = difference(f, obs)
    vector = np.linalg.norm(f[:, 2:4] - obs[:, 2:4], axis=1)
    return np.column_stack((abs(delta[:, :4]), vector, abs(delta[:, 6])))


def select(base: np.ndarray, trial: np.ndarray, group: np.ndarray) -> tuple[np.ndarray, dict]:
    """Require absolute and quadratic skill and improvements in multiple blocks."""
    before = np.nanmean(base, axis=0, dtype=np.float64)
    after = np.nanmean(trial, axis=0, dtype=np.float64)
    if not (np.isfinite(before + after).all() and (before > 0).all()):
        return np.zeros(3, np.float32), {}
    mae = after / before
    rms = np.sqrt(np.nanmean(trial**2, axis=0) / np.nanmean(base**2, axis=0))
    by_time = np.stack(
        [np.nanmean(trial[group == i], axis=0) / np.nanmean(base[group == i], axis=0) for i in range(4)]
    )
    gains = np.zeros(3, np.float32)
    for i, (_, ids) in enumerate(TESTS):
        if (
            mae[ids].mean() <= 0.995
            and rms[ids].mean() < 0.999
            and np.max(mae[ids]) <= 1.001
            and np.max(rms[ids]) <= 1.002
            and (by_time[:, ids].mean(axis=1) < 1).sum() >= 3
        ):
            gains[i] = 1.0
    return gains, {
        name: {
            "base": round(float(before[i]), 5),
            "trial": round(float(after[i]), 5),
            "rmse_ratio": round(float(rms[i]), 5),
        }
        for i, name in enumerate(FIELDS)
    }


def fit(
    ground: np.ndarray,
    forecast: np.ndarray,
    truth: np.ndarray,
    valid: np.ndarray,
    lead: np.ndarray,
    source: dict,
) -> tuple[LayerCalibration, np.ndarray]:
    if (
        np.min(valid - lead) < START + 48
        or np.max(valid) >= END
        or np.min(lead) < 1
        or np.max(lead) > HORIZON
        or np.any(valid % 12)
        or len(np.unique(valid)) < 680
    ):
        raise ValueError("Invalid calibration launches")
    weight = np.zeros((len(LEVELS), WIDTH, TARGETS), np.float32)
    gains = np.zeros((len(LEVELS), 3), np.float32)
    t = clock(valid, lead)
    link = context(ground, forecast)
    info = {
        "start": START,
        "end": END,
        "first": int(valid.min()),
        "last": int(valid.max()),
        "source": source,
        "development": {},
    }

    def fold(hours: np.ndarray) -> np.ndarray:
        return hours // (24 * 28) % 4

    group = fold(valid)
    prediction = forecast.copy()
    for k, pressure in enumerate(LEVELS):
        f, y = forecast[:, k], truth[:, k]
        x = predictors(k, f, link, t)
        delta = difference(f, y)
        response = np.zeros_like(delta)
        for i in range(4):
            training = (
                (group != i) & (fold(valid - (HORIZON + 24)) != i) & (fold(valid + (HORIZON + 24)) != i)
            )
            response[group == i] = x[group == i] @ ridge(x[training], delta[training])
        trial = adjust(f, response, np.ones(3))
        gains[k], detail = select(errors(f, y), errors(trial, y), group)
        info["development"][str(pressure)] = detail
        LOG.info("%s hPa selected %s %s", pressure, gains[k], detail)
        prediction[:, k] = adjust(f, response, gains[k])
        weight[k, : x.shape[1]] = ridge(x, delta)
    return LayerCalibration(weight, gains, info), prediction


def run(paths: list[Path], terrain: Path, calibration: Path, air: Path, out: Path) -> None:
    from .release import digest

    core = Forecaster(paths)
    profile = AirBlend.load(air)
    elev = np.load(terrain, allow_pickle=False)
    calib = Calibration.load(calibration)
    if (
        any(m["split"] > START or m["end"] > END for m in core.meta)
        or profile.info["source"]["end"] > END
        or calib.cutoff >= END
    ):
        raise ValueError("Invalid selection dates")
    sites = catalog()["balloons"]
    ids = np.array([j for j, s in enumerate(sites) if pixel(s["lat"], s["lon"])])
    analysis = Analysis(core.ids, station_pixels(sites, ids))
    obs = History.load(START, END - 1)
    times = np.arange(START + 48, END - (HORIZON + 24), 7)
    hours = 12 - times[:, None] % 12 + np.arange(0, HORIZON, 12)
    budget = TrainingBudget()
    forecasts, grounds = [], []
    for i in range(0, len(times), 12):
        budget.yield_capacity()
        t = times[i : i + 12]
        leads = hours[i : i + 12]
        ground, upper = at_launch(obs.inputs(t), leads, core, analysis, elev, calib, profile)
        forecasts.append(upper)
        grounds.append(ground)
    valid = (times[:, None] + hours).ravel()
    truth = obs.upper[(valid - START) // 12][:, ids].reshape(-1, 8, 5)
    source = {
        "members": [digest(m) for m in paths],
        "inventory": site_signature(),
        "terrain": digest(terrain),
        "calibration": digest(calibration),
        "projection": SURFACE_PROJECTION,
        "softness": 0.4,
        "air": digest(air),
    }
    model, _ = fit(
        np.concatenate(grounds),
        np.concatenate(forecasts),
        truth,
        np.repeat(valid, len(ids)),
        np.repeat(hours.ravel(), len(ids)),
        source,
    )
    model.save(out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", type=Path)
    for name in ("terrain", "calibration", "air", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    run(**vars(ap.parse_args()))
