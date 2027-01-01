"""Private, paired evaluation of the Pacific forecasters using common station hours."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import buoys, marine_forecast, verify_marine
from pipeline.plains.pacific_cyclone import SITES, infer, year_data

LOG = logging.getLogger(__name__)


def low_location(
    truth: np.ndarray, baseline: np.ndarray, candidate: np.ndarray, coords: np.ndarray
) -> dict:
    """Measure which reporting mooring had the lowest pressure, a coarse track proxy.

    Require five reporting points and an observed low below 1005 hPa. Each
    lead uses identical moorings in both forecasts. This cannot locate lows
    outside the network or determine where the center fell between stations.
    """
    common = np.isfinite(truth) & np.isfinite(baseline) & np.isfinite(candidate)

    def location(p: np.ndarray) -> np.ndarray:
        return np.argmin(np.where(common, p, np.inf), axis=1)

    mask = (common.sum(1) >= 5) & (np.where(common, truth, np.inf).min(1) < 1005)
    selected = location(truth)[mask]
    if not len(selected):
        return {"cases": 0}
    result = {"cases": len(selected), "origins": int(mask.any(1).sum())}
    for label, p in (("r36c", baseline), ("r37", candidate)):
        predicted = location(p)[mask]
        dlon = coords[predicted, 1] - coords[selected, 1]
        dlat = coords[predicted, 0] - coords[selected, 0]
        coslat = np.cos(np.deg2rad((coords[predicted, 0] + coords[selected, 0]) * 0.5))
        result[label] = {
            "correct": int((predicted == selected).sum()),
            "mean_station_distance_km": float(
                np.mean(111.2 * np.hypot(dlat, dlon * coslat))
            ),
        }
    return result


def evaluate(root: Path, conus: Path, year: int, weights: str) -> dict:
    base = conus / "releases/fart-marine-v1"
    ids = json.loads((base / "selection.json").read_text())["stations"]
    models = []
    for seed in (303, 498):
        m = marine_forecast.MarineForecaster(np.array(list(ids.values()), np.float32))
        m.load_state_dict(
            torch.load(
                base / f"member-{seed}.pt", weights_only=True, map_location="cpu"
            )
        )
        models.append(m.eval())
    x, last, truth, issues = year_data(conus, root, year)
    with np.load(conus / f"ndbc/v1/{year}.npz") as data:
        history = data["observations"][
            issues[:, None] - data["first"] + np.arange(-27, 0)
        ]
    history = history[:, :, [list(buoys.STATIONS).index(k) for k in ids]][
        ..., [0, 3, 4, 1]
    ]
    old = verify_marine._predict(history, issues, models)[2][:, 1:].transpose(
        0, 2, 1, 3
    )
    stations = sorted(set(ids).intersection(SITES))
    old = old[:, [list(ids).index(s) for s in stations]]
    match = [list(SITES).index(s) for s in stations]
    new = infer(root / f"{weights}.pt", x, last)[0][:, match]
    t = truth[:, match]
    common = np.isfinite(old + new + t)
    result = {
        "year": year,
        "candidate": weights,
        "cycles": len(issues),
        "stations": stations,
    }
    result["minimum_site"] = low_location(
        t[..., 0], old[..., 0], new[..., 0], np.array([SITES[s] for s in stations])
    )
    for group, include in (
        ("all", True),
        ("low", t[..., 0] < 1005),
        (
            "falling_low",
            (t[..., 0] < 1010) & (t[..., 0] < last[:, match, 0][:, :, None] - 4),
        ),
    ):
        p = common[..., 0] & include
        w = common[..., 1:].all(-1) & include
        metrics = {"pairs": int(p.sum()), "wind_pairs": int(w.sum())}
        for label, forecast in (("r36c", old), ("r37", new)):
            err = forecast - t
            metrics[label] = {
                "pressure_mae": float(np.mean(np.abs(err[..., 0][p]))),
                "wind_vector_mae": float(
                    np.mean(np.hypot(err[..., 1][w], err[..., 2][w]))
                ),
            }
        result[group] = metrics
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--year", type=int, choices=(2024, 2025, 2026), default=2025)
    parser.add_argument(
        "--weights", choices=("cyclone", "cyclone-low"), default="cyclone"
    )
    args = parser.parse_args()
    results = evaluate(args.root, Path("data/plains/conus"), args.year, args.weights)
    logging.basicConfig(level=logging.INFO)
    LOG.info("%s", results)
    (args.root / f"marine-{args.year}-{args.weights}.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
