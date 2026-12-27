"""Compare pre-generation hydrostatic adjustments to later observed soundings.

Report absolute temperature and relative humidity errors and vector wind
RMSE at 77 sounding sites. Use the full physical increments and a fixed 10%
blend with unmodified FART. This is a diagnostic on 2025 development dates.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.records import upper_history
from scripts.fart_analysis import (
    air_report,
    air_score,
    drivers,
    moist,
    moist_air,
    moist_tight,
    resolution,
)
from scripts.fart_analysis import background as bg
from scripts.fart_analysis.calendar import digest, flights, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture.orbit_weather import sites

LOG = logging.getLogger(__name__)
SOURCES = "03d3e917f5b548ba7d7b9cc8366d5f8c69a6a60160cb1bbf81def93a04ebb0a8"
PARTS = {
    "temperature_C": slice(0, 1),
    "humidity_points": slice(1, 2),
    "vector_wind_ms": slice(2, 4),
}
WEIGHTS = (0.0, 0.1, 1.0)


def read_forecasts(root: Path, km: int, receipts: list[str]) -> tuple:
    path = root / "moist" / f"air{km}"
    method = read(path / "method.json")
    times = list(moist_tight.select(resolution.groups(root, 2025)))
    geo = sites()
    if (
        method["model"] != digest(moist.SOURCE)
        or method["interface"] != digest(Path(moist.__file__))
        or method["code"] != digest(Path(moist_air.__file__))
        or method["km"] != km
        or method["dates"] != times
        or method["levels"] != bg.P.tolist()
        or method["sites"] != geo["ids"]
        or method["xy"] != [geo["rows"], geo["cols"]]
        or len(receipts) != 2
    ):
        raise ValueError("Grid or launch drift")
    collection = {}
    for j, receipt in enumerate(receipts):
        p = path / f"receipt-{j}.json"
        doc = read(p)
        if (
            digest(p) != receipt
            or doc["method"] != digest(path / "method.json")
            or set(doc["files"]) != set(map(str, times[j::2]))
        ):
            raise ValueError("Not all forecasts were frozen")
        collection.update(doc["files"])
    values = []
    support = []
    audit = []
    for t in times:
        f = path / f"{t}.npz"
        if digest(f) != collection[str(t)]:
            raise ValueError("Wrong atmospheric analysis")
        with np.load(f, allow_pickle=False) as z:
            checks = z["audit"]
            if (
                int(z["issue"]) != t
                or not np.array_equal(z["h"], bg.schedule(t))
                or str(z["source"]) != digest(drivers.archive(root, t))
                or str(z["method"]) != digest(path / "method.json")
                or checks.shape != (int(bg.schedule(t)[-1]), 2)
                or not np.all(np.isfinite(checks))
                or checks[:, 0].max() >= 1
                or checks[:, 1].max() > 0.01
            ):
                raise ValueError("Different time, stability or water budget")
            values.append(z["values"])
            support.append(z["support"])
            audit.append(checks)
    x = np.stack(values)
    w = np.stack(support)
    if (
        x.shape != (24, 5, 77, 6, 4)
        or w.shape != x.shape[:-1]
        or np.any((w < 0) | (w > 1.00001))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid physical tendencies")
    return np.array(times), x, w, np.concatenate(audit)


def observed(root: Path, times: np.ndarray) -> tuple:
    if digest(root / "hourly/inventory-2025.json") != SOURCES:
        raise ValueError("Unsealed FART baseline")
    records = air_score.Cases.read(root, 2025)
    idx = np.searchsorted(records.time, times)
    if not np.array_equal(records.time[idx], times) or not np.array_equal(
        records.h[idx], flights(times)
    ):
        raise ValueError("Incompatible balloon schedule")
    ids = np.array(sites()["ids"])
    first = int(times.min())
    obs = upper_history(first, int(times.max()) + 60)
    current = (times[:, None] + records.h[idx]) // 12 - first // 12
    temp = obs[current][:, :, ids, : bg.NLEVEL][..., 0]
    ref = np.stack(
        [bg.Weather.load(root, int(t), True).ref_air[1:, ..., 0] for t in times]
    )
    target = np.concatenate([temp[..., None], records.observed[idx]], axis=-1)
    initial = np.concatenate([ref[..., None], records.control[idx]], axis=-1)
    if not np.isfinite(initial).all() or target.shape != initial.shape:
        raise ValueError("Missing reference")
    return np.where(records.active[idx, ..., None], target, np.nan), initial


def differences(
    loss: np.ndarray, which: np.ndarray, draws: np.ndarray, vector: bool
) -> dict:
    finite = np.isfinite(loss)
    if not np.array_equal(finite.all(-1), finite.any(-1)):
        raise ValueError("Unpaired atmospheric predictions")
    keep = which & finite.all(-1)
    count = keep.sum((1, 2, 3))
    totals = np.where(keep[..., None], loss, 0).sum((1, 2, 3), dtype="d")
    if not keep.any():
        raise ValueError("Empty pressure case")
    weights = draws @ count
    r = (draws @ totals)[weights > 0] / weights[weights > 0, None]
    avg = totals.sum(0) / count.sum()
    if vector:
        avg = np.sqrt(avg)
        r = np.sqrt(r)
    return {
        "n": int(count.sum()),
        "scores": avg.tolist(),
        "change": (avg[1:] - avg[0]).tolist(),
        "interval": np.quantile(r[:, 1:] - r[:, :1], [0.025, 0.975], axis=0).T.tolist(),
    }


def report(
    times: np.ndarray,
    delta: np.ndarray,
    support: np.ndarray,
    obs: np.ndarray,
    baseline: np.ndarray,
) -> dict:
    if not (delta.shape == obs.shape == baseline.shape) or not np.isfinite(delta).all():
        raise ValueError("Invalid tendencies")
    h = flights(times)[..., None, None]
    levels = bg.P[None, None, None, :]
    blocks, draw = air_report.bootstrap(times)
    if not np.array_equal(blocks, np.arange(len(times))):
        raise ValueError("Overlapping weather")
    x = (
        baseline[..., None, :]
        + delta[..., None, :] * np.asarray(WEIGHTS)[None, :, None]
    )
    x[..., 1] = x[..., 1].clip(0, 100)
    residual = x - obs[..., None, :]
    bands = {
        "F02-10": (h <= 10) & (levels >= 500),
        "F13-35": (h >= 13) & (h < 36) & (levels >= 500),
        "F36-60": (h >= 36) & (levels >= 500),
        "F13-60": (h >= 13) & (levels >= 500),
        "F13-60-full-support": (h >= 13) & (levels >= 500) & (support >= 0.99),
    }
    bands.update({f"F13-60-{int(p)}": (h >= 13) & (levels == p) for p in bg.P})
    results = {}
    for name, cols in PARTS.items():
        err = residual[..., cols]
        vector = name == "vector_wind_ms"
        loss = (err**2).sum(-1) if vector else abs(err).sum(-1)
        results[name] = {
            k: differences(loss, b, draw, vector) for k, b in bands.items()
        }
    return results


def run(root: Path, km: int, receipts: list[str]) -> None:
    times, delta, support, budget = read_forecasts(root, km, receipts)
    obs, base = observed(root, times)
    results = report(times, delta, support, obs, base)
    for name, v in results.items():
        LOG.info("%s late %s", name, v["F13-60"])
    p = root / "moist" / f"air{km}" / "report.json"
    LOG.info(
        "Reviewed %s",
        freeze(
            p,
            {
                "source": SOURCES,
                "forecast": receipts,
                "code": digest(Path(__file__)),
                "labels": digest(Path(air_score.__file__)),
                "reference": "r29 same-issue station replay",
                "grid_km": km,
                "weights": WEIGHTS,
                "dates": times.tolist(),
                "sites": 77,
                "steps": len(budget),
                "max_cfl": float(budget[:, 0].max()),
                "water_residual_mm": float(budget[:, 1].max()),
                "changes_relative_to": "weight zero",
                "scores": results,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--km", type=int, default=12, choices=(12, 30))
    p.add_argument("--receipts", nargs=2, required=True)
    a = p.parse_args()
    run(a.root, a.km, a.receipts)
