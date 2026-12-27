"""Freeze the deployable 500 hPa calibration, predictions and evaluation plan.

No verification balloon from the reserved calendar is read here. Both
control and satellite fits require paired data on earlier years only.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.fart_moisture import (
    humidity_dates,
    humidity_swaths,
    humidity_weather,
    microwave_weather,
    orbit_weather,
)
from scripts.fart_moisture import humidity_fit as fit
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive

LOG = logging.getLogger(__name__)
SELECTED = "wide"
CODE = (
    "humidity_dates",
    "humidity_fit",
    "humidity_lock",
    "humidity_weather",
    "humidity_swaths",
    "orbit_pairs",
    "orbit_swaths",
    "orbit_projection",
    "microwave_fit",
    "microwave_pairs",
    "microwave_swaths",
)
LAGS = humidity_swaths.LAGS
NAMES = ("blind", "atms")


def distinct() -> None:
    issues, leads = humidity_dates.times()
    old, h, _ = orbit_weather.schedule(2026)
    first = microwave_weather.issue_times(2026)
    if (
        len(np.unique(issues)) != 1104
        or len(np.unique(issues + leads[:, 0])) != 138
        or np.intersect1d(issues, np.r_[old, first]).size
        or np.intersect1d(
            issues + leads[:, 0], np.r_[(old[:, None] + h).ravel(), first + 2]
        ).size
    ):
        raise ValueError("Overlapping microwave experiment dates")


def spec() -> dict:
    return {
        "choice": SELECTED,
        "rule": asdict(fit.recipes()[SELECTED]),
        "code": {n: sha(Path(__file__).with_name(n + ".py")) for n in CODE},
        "calendar": [t.date().isoformat() for t in humidity_dates.dates()],
        "fit": [2023, 2024],
        "select": 2025,
        "test": 2026,
        "primary": "500 hPa RH MAE on all valid measured support at F02-13, 20 min simulated delay after public receipt, by issue day",
        "paired": "compare FART and matched channel-blind estimates, 8000 draws of the 46 issue dates, two-sided 97.5 percent intervals",
        "gates": "both primary paired improvements with lower bounds above zero. Also lower point MAE in dry (<25%), moderate and moist (>=75%) subsets, better dewpoint MAE and RH MSE, and lower RH MAE at +60 and +120. Review lead and seasonal errors, actual delivery, continuity and behavior at terrain before any promotion",
        "leads": [2, 13],
        "sites": 77,
        "lags": list(LAGS),
        "method": "p700",
        "columns": list(fit.VIEWS),
    }


def train(root: Path, output: Path) -> tuple[tuple, dict]:
    if any((output / f"{name}.npz").exists() for name in NAMES):
        raise FileExistsError(output)
    data = fit.Sample.combine(
        [fit.sample(fit.op.Pairs.read(root, y)) for y in (2023, 2024)]
    )
    r = fit.recipes()[SELECTED]
    fits = tuple(r.fit(data, b) for b in (False, True))
    pins = {
        name: m.save(output / f"{name}.npz")
        for name, m in zip(NAMES, fits, strict=True)
    }
    return fits, pins


def forecast(a: fit.Air, x: np.ndarray, fits: tuple) -> dict:
    if x.shape != (len(a.t), 1, 4, len(a.positions), 20) or not np.isfinite(x).all():
        raise ValueError("Wrong satellite sample")
    r = fit.recipes()[SELECTED]
    sample = fit.predictors(
        a.original[:, 0],
        a.positions,
        a.t,
        a.lead[:, 0],
        x[:, 0, fit.op.METHODS.index(fit.CHANNEL)],
    )
    delta = r.delta(a.original[:, 0], sample, fits)
    humidity, dew = r.project(a, delta)
    return {
        "t": a.t,
        "leads": a.lead[:, 0],
        "ids": a.ids,
        "rh": humidity,
        "dew": dew,
        "delta": delta,
        "upstream": sample.upwind[..., :6],
    }


def seal(root: Path, train_root: Path, dest: Path) -> None:
    distinct()
    if dest.exists():
        raise FileExistsError(dest)
    output = root / "choice"
    output.mkdir(exist_ok=True)
    models, pins = train(train_root, output)
    record = {
        **spec(),
        "models": pins,
        "training": {
            f.name: sha(f)
            for y in (2023, 2024, 2025)
            for f in (train_root / f"swaths-{y}.npz", train_root / f"air-{y}.npz")
        },
        "development": sha(root / "dev-1.json"),
        "weather": sha(root / "weather.npz"),
        "swaths": {},
        "predictions": {},
    }
    a = humidity_weather.load(root / "weather.npz")
    for lag in LAGS:
        obs = humidity_swaths.load(root, lag)
        record["swaths"][str(lag)] = sha(root / f"observed-plus{lag}.npz")
        path = output / f"forecast-{lag}.npz"
        if path.exists():
            raise FileExistsError(path)
        result = forecast(a, obs, models)
        archive(path, **result)
        record["predictions"][str(lag)] = sha(path)
        LOG.info("Forecast +%d %s", lag, sha(path))
    with dest.open("x") as f:
        json.dump(record, f, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")
    LOG.info("Locked selection %s", sha(dest))


def verify(root: Path, decision: Path, pin: str) -> tuple:
    if sha(decision) != pin:
        raise ValueError("Unexpected decision")
    raw = json.loads(decision.read_bytes())
    if any(raw[k] != v for k, v in spec().items()) or raw["weather"] != sha(
        root / "weather.npz"
    ):
        raise ValueError("Altered test")
    folder = root / "choice"
    for lag in LAGS:
        if raw["predictions"][str(lag)] != sha(folder / f"forecast-{lag}.npz") or raw[
            "swaths"
        ][str(lag)] != sha(root / f"observed-plus{lag}.npz"):
            raise ValueError("Changed forecast inputs or predictions")
    return tuple(
        fit.Fit.load(folder / f"{name}.npz", raw["models"][name]) for name in NAMES
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("train", type=Path)
    p.add_argument("decision", type=Path)
    args = p.parse_args()
    seal(args.root, args.train, args.decision)
