"""Simulate end-to-end delivery latency of measured 183 GHz observations.

Keep the 46-day balloon outcomes separate. Apply extra delay to source file
publication time before selecting a scan or estimating its origin. No interpolation
between overpasses and no model retrievals.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from pipeline.atms import MONIKER
from pipeline.plains.observations import instant
from scripts.fart_moisture import humidity_dates as dates
from scripts.fart_moisture import humidity_weather
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.microwave_swaths import VARIABLES, N, Pass
from scripts.fart_moisture.national import archive
from scripts.fart_moisture.orbit_swaths import METHODS, measure
from scripts.fart_moisture.orbits import verify

LOG = logging.getLogger(__name__)
LAGS = (20, 60, 120)


def collect(root: Path, files: Path, lag: int) -> None:
    if lag not in LAGS:
        raise ValueError("Undeclared delay")
    dest = root / f"observed-plus{lag}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    src = root / "weather.npz"
    a = humidity_weather.load(src)
    if a.original.shape[:2] != (1104, 1):
        raise ValueError("Wrong calendar size")
    data = np.empty((len(a.t), 1, len(METHODS), len(a.positions), N), "f")
    sources = {}
    start = time.monotonic()
    for k, date in enumerate(dates.dates()):
        daily = {}
        for sat in MONIKER:
            f = dates.archive(files, sat, date)
            sources[f.name] = verify(f)
            daily[sat] = dates.read(f, sat, date, lag)
        for ix in range(k * 24, (k + 1) * 24):
            issue = instant(a.t[ix])
            windows = []
            for sat, measurements in daily.items():
                points, age = measurements.at(issue)
                if len(points):
                    windows.extend(Pass.split(int(sat[1:]), points, age))
            data[ix] = measure(windows, a.positions, a.original[ix], a.lead[ix])
        if k % 3 == 0 or k == 45:
            portion = data[: (k + 1) * 24, 0, :, :, 0] > 0
            LOG.info(
                "Delay +%dm through %s. Fraction covered %s. %.1fs",
                lag,
                date.date(),
                np.round(portion.mean((0, 2)), 3),
                time.monotonic() - start,
            )
    archive(
        dest,
        lag=lag,
        t=a.t,
        lead=a.lead,
        methods=METHODS,
        fields=VARIABLES,
        observed=data,
        sources=json.dumps(sources, sort_keys=True),
        weather=sha(src),
        code=sha(Path(__file__)),
    )
    LOG.info("Measured %d source windows %s", len(sources), sha(dest))


def load(path: Path, lag: int) -> np.ndarray:
    t, h = dates.times()
    with np.load(path / f"observed-plus{lag}.npz", allow_pickle=False) as f:
        if (
            lag not in LAGS
            or int(f["lag"]) != lag
            or not np.array_equal(t, f["t"])
            or not np.array_equal(h, f["lead"])
            or str(f["weather"]) != sha(path / "weather.npz")
            or str(f["code"]) != sha(Path(__file__))
            or tuple(f["methods"]) != METHODS
            or tuple(f["fields"]) != VARIABLES
            or len(json.loads(str(f["sources"]))) != 92
        ):
            raise ValueError("Unrecognized ATMS test")
        data = f["observed"]
    if not np.isfinite(data).all() or data.shape != (1104, 1, len(METHODS), 88, N):
        raise ValueError("Invalid microwave inputs")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("files", type=Path)
    p.add_argument("--lag", nargs="+", type=int, choices=LAGS, required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for lag in args.lag:
        collect(args.folder, args.files, lag)
        load(args.folder, lag)
