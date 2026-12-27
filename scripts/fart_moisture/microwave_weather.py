"""Freeze FART estimates for the microwave pilot before joining satellite data.

Only the issue history, fixed geography and pinned FART networks contribute.
No retrievals, measured outcomes, archived radar images or swath data are
inputs to this step.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.archive import catalog
from pipeline.plains.forecast import interpolate_profiles
from pipeline.plains.observations import hour
from pipeline.plains.records import coordinates
from scripts.fart_moisture.environment import Weights
from scripts.fart_moisture.forecasts import Frozen, Inputs
from scripts.fart_moisture.microwave import YEARS, dates
from scripts.fart_moisture.points import SiteGrid, locations

LOG = logging.getLogger(__name__)
TIMES = np.array([0, 2, 6, 12], dtype=np.int64)


def issue_times(year: int) -> np.ndarray:
    return np.array(
        [hour(d) for d in dates(year) if year > 2023 or d.month >= 5], np.int64
    )


def weather(out: Path, engine: Frozen, area: SiteGrid, year: int) -> None:
    path = out / f"weather-{year}.npz"
    if path.exists():
        raise FileExistsError(path)
    launches = issue_times(year)
    if not np.all((launches + 2) % 12 == 0):
        raise ValueError("Microwave issue schedule changed")
    data = Inputs(int(launches.min()), int(launches.max()))
    stored = []
    for k in range(0, len(launches), 8):
        hours = launches[k : k + 8]
        window = data.hist.inputs(hours)
        fields, anchors, aloft = engine.predict(data, hours, TIMES)
        raw = interpolate_profiles(window, anchors)[:, TIMES]
        upper = interpolate_profiles(window, aloft)[:, TIMES]
        if not np.allclose(upper[:, 1], aloft[:, 0], atol=0.0001, rtol=0.0001):
            raise ValueError("Mismatched radiosonde verification clock")
        for j, t in enumerate(hours):
            w0 = area.begin(
                window.surface[j : j + 1, 0], int(t), TIMES, fields[j], raw[j], upper[j]
            )
            frame = []
            for i, h in enumerate(TIMES[1:], 1):
                g, u, (f, qpf, echo) = area.prepare(
                    w0, int(t), int(h), fields[j, i], raw[j, i], upper[j, i], True
                )
                frame.append(
                    np.column_stack(
                        (f, qpf, echo[:, :2], g, u[:, :5].reshape(len(f), -1))
                    )
                )
            stored.append((np.stack(frame), aloft[j, 0, :, :, :], engine.spread[j, 0]))
    forecast, air, spread = (np.stack(v) for v in zip(*stored, strict=True))
    if forecast.shape[2:] != (area.n, 52) or not np.isfinite(forecast).all():
        raise ValueError(f"Invalid local FART matrix {forecast.shape}")
    with path.with_suffix(".part").open("wb") as f:
        np.savez(
            f,
            issue=launches,
            lead=TIMES[1:],
            forecast=forecast,
            air=air,
            spread=spread,
            stations=json.dumps(area.meta, allow_nan=False),
            sondes=coordinates(catalog()["balloons"]),
        )
    path.with_suffix(".part").replace(path)
    LOG.info("Saved %s %s %s", path, forecast.shape, air.shape)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--years", type=int, nargs="+", choices=YEARS, default=YEARS)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    a.output.mkdir(exist_ok=True, parents=True)
    model = Frozen(a.device)
    grid = SiteGrid(Weights(), locations(False))
    for y in a.years:
        weather(a.output, model, grid, y)
