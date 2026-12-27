"""Learn a smooth local weather adjustment from errors in FART forecasts.

Fit only on historical station forecasts. The air temperature and dew point
at airports and quality-screened backyards are observed separately. Wind uses
airport targets only. No site identifiers or measured differences at inference.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.forecast import constrain
from scripts.fart_moisture import local_labels, local_weather
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.rain_samples import timestamp
from scripts.fart_moisture.sequence_run import write
from scripts.fart_moisture.terrain_trials import LOCATIONS

LOG = logging.getLogger(__name__)
NAMES = ("temperature", "dewpoint", "u", "v", "speed", "peak")
MAXIMUM = np.asarray([2.5, 2.5, 1.5, 1.5, 1.8, 3.0], "f")
VERSION = 1


def basis(
    when: int,
    h: int,
    points: np.ndarray,
    static: np.ndarray,
    distances: np.ndarray,
    weather: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    n = len(weather)
    if (
        points.shape != (n, 3)
        or static.shape != (n, 6)
        or distances.shape != (n,)
        or weather.shape != (n, 18)
        or not 1 <= h <= 60
        or not all(np.isfinite(v).all() for v in (points, static, distances, weather))
    ):
        raise ValueError("Malformed forecast calibration features")
    lon, lat, elev = points.T
    t, td, u, v, wind, peak, pressure, sky, vis, sigma, pop = weather[:, :11].T
    # Local solar time and a continuous seasonal phase. Radiation is attenuated
    # by cloud and ventilation. All variables originate in the forecast.
    solar = 2 * np.pi / 24 * (when % 24 + lon / 15.0 - 12)
    hour = np.cos(solar)
    phase = 2 * np.pi * ((when / 24 - 171.0) % 365.2425) / 365.2425
    summer = float(np.cos(phase))
    day = np.maximum(hour, 0)
    night = np.maximum(-hour, 0)
    season = np.full(n, summer, "f")
    exposure = np.sin(np.deg2rad(lat)) * summer
    clear = 1.0 - np.clip(sky / 100, 0, 1)
    calm = np.exp(-np.clip(wind, 0, 50) / 6)
    damp = calm * clear
    speed = (wind / 10).clip(0, 3)
    gust = ((peak - wind) / 8).clip(0, 3)
    cool = ((t - 55) / 35).clip(-3, 2)
    spread = ((t - td) / 18).clip(0, 2)
    humid = ((td - 40) / 30).clip(-3, 2)
    north = (lat - 37) / 12
    altitude = (elev / 1500).clip(0, 2)
    sigma = (sigma / 5).clip(0, 3)
    short = np.full(n, np.exp(-(h - 1) / 7.0), "f")
    late = np.full(n, h / 60.0, "f")
    features = [
        np.ones(n, "f"),
        day,
        night,
        np.sin(solar),
        season,
        season * hour,
        short,
        late,
        late * hour,
        late * season,
        cool,
        humid,
        spread,
        speed,
        gust,
        clear,
        pop,
        (pressure / 20).clip(-2, 2),
        sigma,
    ]
    baseline = len(features)
    features.extend(
        [
            north,
            exposure,
            north * season,
            altitude,
            altitude * cool,
            short * speed,
            late * speed,
            day * clear,
            night * clear,
            night * damp,
            day * damp,
            night * spread,
            day * spread,
            short * cool,
            late * cool,
            late * humid,
            short * humid,
            late * spread,
            np.clip((lon + 95) / 35, -1, 1),
            np.clip(u / 12, -2, 2),
            np.clip(v / 12, -2, 2),
            np.clip((10 - vis) / 5, 0, 2),
        ]
    )
    weather_count = len(features)
    p6, p24, rough, sx, sy, coast = static.T
    inland = (1 - np.exp(-distances / 18)).clip(0, 1)
    p6 = (p6 / 80).clip(-2, 2)
    p24 = (p24 / 160).clip(-2, 2)
    rough = (rough / 100).clip(0, 2)
    sx = (sx / 0.04).clip(-2, 2)
    sy = (sy / 0.04).clip(-2, 2)
    coast = np.exp(-coast.clip(0, 400) / 40.0)
    features.extend(
        [
            p6,
            p24,
            rough,
            rough * speed,
            p6 * night * damp,
            p24 * night * damp,
            p6 * day * clear,
            p24 * day * clear,
            p6 * calm,
            p24 * calm,
            rough * day * clear,
            rough * night * calm,
            sx * day * clear * np.sin(solar),
            sy * day * clear,
            sy * day * clear * summer,
            coast,
            coast * season,
            coast * hour,
            coast * speed,
            coast * day * clear,
            coast * night * calm,
            inland,
            inland * hour,
            inland * season,
            inland * speed,
            inland * cool,
            inland * humid,
            inland * late,
        ]
    )
    # Train and apply only where the sensor network provides spatial support.
    taper = np.exp(-np.square(np.maximum(distances - 55.0, 0.0) / 38))
    cols = np.column_stack(features).astype("f")
    cols *= taper[:, None]
    return cols, baseline, weather_count


@dataclass
class Data:
    year: int
    x: np.ndarray
    y: np.ndarray
    released: np.ndarray
    plain: np.ndarray
    valid: np.ndarray
    leads: np.ndarray
    sensor: np.ndarray
    widths: dict
    digest: str


def read(root: Path, year: int) -> Data:
    site_path = root / "positions.json"
    if sha(site_path) != LOCATIONS:
        raise ValueError("Changed station roster")
    base = root / "cells" / str(year)
    sites = json.loads(site_path.read_bytes())
    n_airport = len(sites["site_ids"])
    n_ref = len(sites["reference"])
    n_private = local_weather.SIZE
    n = n_airport + n_private
    with np.load(base / "labels.npz", allow_pickle=False) as f:
        if (
            int(f["year"]) != year
            or bool(f["pilot"])
            or str(f["code"]) != sha(Path(local_labels.__file__))
        ):
            raise ValueError("Incorrect label archive")
        valid, airport, volunteer, hashes = (
            f[k] for k in ("valid", "airport", "volunteer", "forecast")
        )
    if (
        len(valid) < 100
        or airport.shape != (len(valid), n_airport, 6)
        or volunteer.shape != (len(valid), n_private, 2)
        or not np.all(np.diff(valid) > 0)
        or valid.min() < timestamp(year) + 96
        or valid.max() >= timestamp(year + 1)
    ):
        raise ValueError("Unexpected station schedule")
    rows = []
    code = sha(Path(local_weather.__file__))
    pick = np.r_[np.arange(n_airport), np.arange(n_private) + n_airport + n_ref]
    # Never label or train on the independent reference sites.
    width = {}
    capacity = n * len(valid) * 4
    cursor = 0
    for i, t in enumerate(valid):
        t = int(t)
        path = base / f"{t}.npz"
        if sha(path) != hashes[i]:
            raise ValueError("Changed forecast batch")
        with np.load(path, allow_pickle=False) as z:
            hs = z["leads"]
            if (
                int(z["valid"]) != t
                or str(z["code"]) != code
                or not np.array_equal(hs, local_weather.leads(t))
            ):
                raise ValueError("Station time or lead changed")
            position, static, dist = (
                z[k][pick] for k in ("points", "static", "distance")
            )
            original, dropped = (z[k][:, pick] for k in ("release", "plain"))
        reports = np.full((n, 6), np.nan, "f")
        reports[:n_airport] = airport[i]
        reports[n_airport:, :2] = volunteer[i]
        for j, h in enumerate(hs):
            x, a, b = basis(t, int(h), position, static, dist, dropped[j])
            if not rows:
                width = {"base": a, "weather": b, "terrain": x.shape[1]}
                rows = [
                    np.empty((capacity, x.shape[1]), "f"),
                    *[np.empty((capacity, 6), "f") for _ in range(3)],
                    np.empty(capacity, np.int32),
                    np.empty(capacity, "i2"),
                    np.empty(capacity, bool),
                ]
            block = slice(cursor, cursor + n)
            for arr, v in zip(
                rows,
                (
                    x,
                    reports,
                    original[j, :, :6],
                    dropped[j, :, :6],
                    t,
                    h,
                    np.arange(n) < n_airport,
                ),
                strict=True,
            ):
                arr[block] = v
            cursor += n
    if cursor != capacity:
        raise ValueError("Missing launches")
    return Data(year, *rows, width, sha(base / "labels.npz"))


HUBER = np.asarray([4, 4, 3, 3, 3, 4], "f")


def coefficients(
    data: Data, ridge: float, volunteer: float, width: int, passes: int = 3
) -> np.ndarray:
    """Bound the effect of sensor outliers. Use the fixed units from basis."""
    if data.year != 2024 or not (
        0 < ridge < 1 and 0 <= volunteer <= 1 and 0 < width <= data.x.shape[1]
    ):
        raise ValueError("Training partition or regularization changed")
    out = np.zeros((width, len(NAMES)), dtype="f")
    penalty = np.eye(width) * ridge
    penalty[0, 0] *= 0.1
    for k in range(len(NAMES)):
        ok = np.isfinite(data.y[:, k])
        if k >= 2 or volunteer == 0:
            ok &= data.sensor
        y = data.y[ok, k] - data.plain[ok, k]
        a = np.ascontiguousarray(data.x[ok, :width])
        if len(y) < 100 or not np.isfinite(a).all() or not np.isfinite(y).all():
            raise ValueError("Missing or invalid training targets")
        base = np.where(data.sensor[ok], 1.0, volunteer).astype("f")
        for _ in range(passes):
            # Iterate Huber weights around the previous estimate.
            scale = np.abs(y - a @ out[:, k])
            w = base * HUBER[k] / np.maximum(scale, HUBER[k])
            right = a.T @ (y * w)
            left = (a.T @ (a * w[:, None])).astype(float)
            out[:, k] = np.linalg.solve(left + penalty * base.sum(), right)
    return out


def adjust(
    plain: np.ndarray, predicted: np.ndarray, amount: np.ndarray | float
) -> np.ndarray:
    """Use the release's own physical limits even when testing a field alone."""
    if predicted.shape != plain.shape or predicted.shape[-1] != 6:
        raise ValueError("Expected six station fields")
    result = np.zeros((len(plain), 18), "f")
    result[:, :6] = plain + np.clip(predicted * amount, -MAXIMUM, MAXIMUM)
    return constrain(result)[:, :6].copy()


def fit(root: Path) -> None:
    start = time.monotonic()
    data = read(root, 2024)
    models = {}
    for group, width in data.widths.items():
        for ridge in [0.002, 0.012]:
            for fraction in [0.0, 0.4, 1.0]:
                name = f"{group}-{ridge:g}-{fraction:g}"
                params = coefficients(data, ridge, fraction, width)
                models[name] = params.tolist()
                LOG.info("Estimated %s %.1fs", name, time.monotonic() - start)
    write(
        root / "local.json",
        {
            "training": 2024,
            "file": data.digest,
            "models": models,
            "features": data.widths,
            "code": sha(Path(__file__)),
            "version": VERSION,
        },
    )


def statistics(error: np.ndarray) -> dict:
    finite = np.isfinite(error)
    if error.ndim != 2 or error.shape[1] != 6 or np.sum(finite[:, :2]) < 10:
        raise ValueError("No station errors")
    e = np.where(finite, error, 0.0)
    den = np.maximum(1, finite.sum(0))
    metrics = {
        "n": finite.sum(0),
        "bias": e.sum(0, dtype=float) / den,
        "mae": np.abs(e).sum(0, dtype=float) / den,
        "rmse": np.sqrt(np.square(e).sum(0, dtype=float) / den),
        "tail": (np.abs(e) > 10).sum(0) / den,
    }
    return {k: v.flatten().tolist() for k, v in metrics.items()}


def develop(root: Path) -> None:
    start = time.monotonic()
    data = read(root, 2025)
    book = json.loads((root / "local.json").read_bytes())
    if (
        book["training"] != 2024
        or book["features"] != data.widths
        or book["code"] != sha(Path(__file__))
        or book["file"] != sha(root / "cells/2024/labels.npz")
    ):
        raise ValueError("Unexpected fit")
    result = {}

    def record(name: str, forecast: np.ndarray) -> None:
        if not np.isfinite(forecast).all():
            raise ValueError("Invalid prediction")
        e = forecast - data.y
        result[name] = {
            k: statistics(e[ix])
            for k, ix in [("airport", data.sensor), ("private", ~data.sensor)]
        }

    record("release", data.released)
    record("plain", data.plain)
    for name, weights in book["models"].items():
        pred = data.x[:, : len(weights)] @ np.array(weights, "f")
        for amount in [0.4, 0.7, 1.0]:
            record(f"{name}-{amount:g}", adjust(data.plain, pred, amount))
        LOG.info("Compared %s %.1fs", name, time.monotonic() - start)
    write(
        root / "local-dev.json",
        {
            "calendar": 2025,
            "file": data.digest,
            "fit": sha(root / "local.json"),
            "comparisons": result,
            "version": VERSION,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--develop", action="store_true")
    opt = p.parse_args()
    if opt.develop:
        develop(opt.root)
    else:
        fit(opt.root)
