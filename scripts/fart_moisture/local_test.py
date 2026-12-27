"""Frozen surface humidity transfer test for a calibration learned on past errors.

Read weather, geography and clocks only here. The primary measure is dew point
on a separate USCRN network on 2026 hours unused in the earlier station studies.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import local_fit, local_weather, samples, terrain_trials
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.rain_samples import timestamp
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)
PIN = "1e58ac9c70eda506fe89cf918477d8e39ea5737abdb081957980c01fe53c673b"
DEV = "5369dcde7b9f558b576317f4f32e31ffaf067781af097b9fcb465eee85c54034"
ARMS = ("release", "omitted", "airport", "full", "candidate")
MIXED = "terrain-0.002-1"
AIRPORT = "terrain-0.002-0"
COEFS = np.asarray([0.7, 1.0, 0.0, 0.0, 0.0, 0.0], "f")


def exclusions(root: Path) -> np.ndarray:
    """Omit the 2026 outcome hours in two prior temperature studies."""
    scheduled = terrain_trials.calendar()
    times = set((scheduled[:, None] + terrain_trials.LEADS).ravel().tolist())
    for name in ("main", "replication"):
        path = root / f"{name}.json"
        if sha(path) != samples.PLAN_HASH[name]:
            raise ValueError("Wrong weather calendars")
        times.update(
            int(v["valid"])
            for v in json.loads(path.read_bytes())["cases"]
            if v["year"] == 2026
        )
    return np.array(sorted(times))


def influence(distance: np.ndarray) -> np.ndarray:
    """Avoid overwriting airport measurements and limit spatial gradients."""
    if not np.isfinite(distance).all() or (distance < 0).any():
        raise ValueError("Invalid distance")
    return (distance**2 / (distance**2 + 14.0**2)).astype("f")


def predict(
    x: np.ndarray,
    control: np.ndarray,
    plain: np.ndarray,
    distance: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    strength = influence(distance)[:, None]
    first, second = (x @ w for w in weights)
    background = plain[:, :6]
    applied = local_fit.adjust(background, second, COEFS * strength)
    result = np.stack(
        [
            control[:, :6],
            background,
            local_fit.adjust(background, first, COEFS * strength),
            local_fit.adjust(background, second, COEFS),
            applied,
        ],
        axis=1,
    )
    if not np.isfinite(result).all() or np.any(result[..., 1] > result[..., 0] + 1e-4):
        raise ValueError("Misshapen surface adjustment")
    return result[..., :2].copy()


def make(root: Path, calendars: Path, year: int) -> None:
    if (
        year not in (2025, 2026)
        or sha(root / "local.json") != PIN
        or sha(root / "local-dev.json") != DEV
        or sha(root / "positions.json") != terrain_trials.LOCATIONS
    ):
        raise ValueError("Unexpected comparison inputs")
    book = json.loads((root / "local.json").read_bytes())
    if book["code"] != sha(Path(local_fit.__file__)):
        raise ValueError("Fit has changed")
    weights = np.asarray([book["models"][arm] for arm in [AIRPORT, MIXED]], dtype="f")
    dest = root / f"local-eval-{year}.npz"
    base = root / "cells" / str(year)
    sites = json.loads((root / "positions.json").read_bytes())
    n = len(sites["rows"]) + local_weather.SIZE
    expected = {2025: 231, 2026: 230}
    batches = sorted(base.glob("[0-9]*.npz"))
    if len(batches) != expected[year] or dest.exists():
        raise ValueError("Missing input or repeated test")
    exclude = exclusions(calendars)
    columns = []
    for path in batches:
        with np.load(path, allow_pickle=False) as f:
            t = int(f["valid"])
            hs = f["leads"]
            if (
                t != int(path.stem)
                or not (timestamp(year) + 96 <= t < timestamp(year + 1) - 24 * 12)
                or str(f["code"]) != sha(Path(local_weather.__file__))
                or not np.array_equal(hs, local_weather.leads(t))
            ):
                raise ValueError("Incompatible forecast")
            points, static, distance, basecase, weather = (
                f[k] for k in ["points", "static", "distance", "release", "plain"]
            )
        parts = []
        for i, h in enumerate(hs):
            x, _, _ = local_fit.basis(t, int(h), points, static, distance, weather[i])
            parts.append(predict(x, basecase[i], weather[i], distance, weights))
        if len(distance) != n:
            raise ValueError("Incomplete forecast field")
        columns.append((t, hs, t not in exclude, distance, np.stack(parts), sha(path)))
    valid, leads, unused, dist, out, cases = map(np.stack, zip(*columns, strict=True))
    if not np.all(np.diff(valid) > 0) or np.sum(unused) < 50:
        raise ValueError("Insufficient independent hours")
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            valid=valid,
            leads=leads,
            unused=unused,
            dist=dist,
            data=out,
            cases=cases,
            arms=ARMS,
            code=sha(Path(__file__)),
            year=year,
        )
    dest.with_suffix(".part").replace(dest)
    meta = {
        "year": year,
        "forecasts": sha(dest),
        "dates": len(valid),
        "eligible": int(unused.sum()),
        "calibration": PIN,
        "dev": DEV,
        "weights": [AIRPORT, MIXED],
        "scale": COEFS.tolist(),
        "code": sha(Path(__file__)),
        "fit": book["code"],
        "weather": sha(Path(local_weather.__file__)),
        "positions": terrain_trials.LOCATIONS,
        "arms": list(ARMS),
        "score": "candidate minus release, USCRN dew point MAE, F01–60, eligible times only, paired weekly blocks",
    }
    write(dest.with_suffix(".json"), meta)
    LOG.info("Forecasts %s", meta)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("calendars", type=Path)
    p.add_argument("year", type=int)
    a = p.parse_args()
    make(a.root, a.calendars, a.year)
