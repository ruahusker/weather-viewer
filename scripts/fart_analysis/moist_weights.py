"""Can simple bias correction explain the physical improvements aloft?

Train per-field and per-pressure gains on other 2025 dates, with and
without an intercept. Verify the same held-out soundings in every arm.
No forecasting code consumes these results. Development only.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis import air_report
from scripts.fart_analysis import moist_air_check as check
from scripts.fart_analysis.calendar import digest, flights, freeze
from scripts.fart_analysis.ingredients import read

LOG = logging.getLogger(__name__)
PARENT = "8620b3607489751db9e2908df6a37cea9323f9399c843aa4aaaaaccb4f46d70d"
GRID = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
MODES = ("r29", "bias_only", "physics_only", "joint")
FOLDS = 3


def fit(y: np.ndarray, ref: np.ndarray, d: np.ndarray, name: str, mode: str) -> tuple:
    vector = name == "vector_wind_ms"
    if (
        y.shape != ref.shape
        or d.shape != ref.shape
        or name not in check.PARTS
        or mode not in MODES
        or y.ndim != 2
        or y.shape[1] != (2 if vector else 1)
        or not len(y)
        or not all(np.isfinite(z).all() for z in (ref, d, y))
    ):
        raise ValueError("Unexpected atmospheric field")
    gains = GRID if mode in ("joint", "physics_only") else (0.0,)
    results = []
    for w in gains:
        candidate = ref + d * w
        shift = np.zeros(ref.shape[-1])
        if mode in ("bias_only", "joint"):
            shift = (np.mean if vector else np.median)(y - candidate, axis=0)
        candidate += shift
        if name == "humidity_points":
            candidate = np.clip(candidate, 0, 100)
        err = candidate - y
        loss = np.mean(np.sum(err * err if vector else np.abs(err), axis=-1), dtype="d")
        results.append((float(loss), w, shift))
    _, gain, bias = min(results, key=lambda row: row[0])
    return gain, bias


def fold(times: np.ndarray, k: int) -> tuple:
    dates = times // 24
    if len(set(dates)) != len(dates) or not 0 <= k < FOLDS:
        raise ValueError("Repeated day or invalid fold")
    held = np.arange(len(dates)) % FOLDS == k
    verify = times[:, None] + flights(times)
    if np.intersect1d(verify[held], verify[~held]).size:
        raise ValueError("Repeated measurement across partitions")
    return ~held, held


def run(root: Path) -> None:
    path = root / "moist/air12"
    source = path / "report.json"
    if digest(source) != PARENT or read(source)["code"] != digest(Path(check.__file__)):
        raise ValueError("Inspect parent archive")
    times, d, support, _ = check.read_forecasts(root, 12, read(source)["forecast"])
    obs, ref = check.observed(root, times)
    h = flights(times)[..., None, None]
    levels = check.bg.P
    layers = levels[None, None, None, :]
    dates, draw = air_report.bootstrap(times)
    if not np.array_equal(dates, np.arange(len(times))):
        raise ValueError("Dates overlap")
    scores = {}
    params = {}
    for name, sl in check.PARTS.items():
        y = obs[..., sl].astype("d")
        base = ref[..., sl].astype("d")
        # Below-ground levels are absent from the base sample. Null out
        # incomplete increments without changing which stations are scored.
        delta = np.where(support[..., None] >= 0.99, d[..., sl], 0.0).astype("d")
        vector = name == "vector_wind_ms"
        predicted = np.repeat(base[..., None, :], len(MODES), axis=-2)
        specs = []
        for k in range(FOLDS):
            train, test = fold(times, k)
            values = {}
            for j, lev in enumerate(levels):
                fit_mask = (
                    train[:, None, None]
                    & (h[..., 0] >= 13)
                    & np.isfinite(y[..., j, :]).all(-1)
                )
                if np.count_nonzero(fit_mask) < 100:
                    raise ValueError("Too few training measurements")
                record = {}
                for b, mode in enumerate(MODES[1:], 1):
                    gain, offset = fit(
                        y[..., j, :][fit_mask],
                        base[..., j, :][fit_mask],
                        delta[..., j, :][fit_mask],
                        name,
                        mode,
                    )
                    forecast = (
                        base[test, :, :, j, :] + gain * delta[test, :, :, j, :] + offset
                    )
                    if name == "humidity_points":
                        forecast = forecast.clip(0, 100)
                    predicted[test, :, :, j, b, :] = forecast
                    record[mode] = [gain, offset.tolist()]
                values[str(int(lev))] = record
            specs.append(values)
        params[name] = specs
        errors = predicted - y[..., None, :]
        loss = (errors**2 if vector else np.abs(errors)).sum(-1)
        groups = {
            "F13-60": (h >= 13) & (layers >= 500),
            "F13-35": (h >= 13) & (h < 36) & (layers >= 500),
            "F36-60": (h >= 36) & (layers >= 500),
        }
        groups.update({str(int(l)): (h >= 13) & (layers == l) for l in levels})
        result = {}
        for band, which in groups.items():
            r = check.differences(loss, which, draw, vector)
            residual = check.differences(loss[..., [1, 3]], which, draw, vector)
            r["joint_minus_bias"] = [residual["change"][0], *residual["interval"][0]]
            result[band] = r
        scores[name] = result
        LOG.info(
            "%s %s vs bias %s",
            name,
            result["F13-60"]["scores"],
            result["F13-60"]["joint_minus_bias"],
        )
    LOG.info(
        "Completed %s",
        freeze(
            path / "weights.json",
            {
                "code": digest(Path(__file__)),
                "base": PARENT,
                "modes": MODES,
                "candidates": GRID,
                "policy": "fit on 16 other dates at F13-60 for each level, homogeneous over area and lead",
                "partitions": [times[fold(times, k)[1]].tolist() for k in range(FOLDS)],
                "params": params,
                "scores": scores,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
