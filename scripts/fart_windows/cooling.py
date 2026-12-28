"""A diagnostic temperature curve for local minima. No path to publication."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

from pipeline.plains import records
from scripts.fart_agent import files as f
from scripts.fart_windows import fit, gauges
from scripts.fart_windows import new_dates as nd

LOG = logging.getLogger(__name__)
TRAIN = "5faccdf3df9b014951c74ca01de2229fcfb740b7db3857c3d28f145c9055c288"
TEST = "88dc6d5d4b5c077150c5fb691e12d9af4edf4456c9bc89c4aa55f4bf24a3af05"
CATALOG = "a0a368911218d4107e62677e941795b80c2a0d9a86ca7feeead1b9e0ec50762b"
FEATURES = (
    "intercept",
    "temp",
    "wind",
    "cloud",
    "dry",
    "spread",
    "pop",
    "sun",
    "clock",
    "hour",
    "departure",
    "range",
    "trend",
    "trough",
    "calm_clear",
    "dry_clear",
    "calm_dry",
    "calm_trough",
    "cloud_departure",
    "hour_temp",
    "hour_departure",
    "sun_wind",
)
CAP = 2.5
RIDGE = 0.015
ITERATIONS = 5


def coords(m: dict, z: dict) -> tuple:
    path = Path("data/plains/conus/sites.json").resolve(strict=True)
    sites = f.check(path, CATALOG)["surface"]
    book = [sites[i] for i in z["ids"]] + m["external"]
    return tuple(np.array([s[k] for s in book]) for k in ("lon", "lat"))


def geometry(times: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> tuple:
    """Use the same approximate declination convention as the cloud calculation."""
    if lon.shape != lat.shape or lon.ndim != 1 or times.ndim != 2:
        raise ValueError("Bad grid")
    phase = times[..., None] * (2 * np.pi / (24 * 365.2425))
    tilt = -0.409 * np.cos(phase + 0.173)
    clock = (times[..., None] % 24 - 12) * (np.pi / 12) + np.deg2rad(lon)
    rad = np.deg2rad(lat)
    sun = np.sin(rad) * np.sin(tilt) + np.cos(rad) * np.cos(tilt) * np.cos(clock)
    return sun, np.sin(clock)


def gate(t: np.ndarray, sun: np.ndarray) -> np.ndarray:
    return np.clip((0.25 - sun) / 0.35, 0, 1) * np.clip((65 - t) / 15, 0, 1)


def apply(t: np.ndarray, d: np.ndarray, p: np.ndarray, k: np.ndarray) -> np.ndarray:
    if (
        t.shape != d.shape
        or k.shape != t.shape
        or not np.isfinite(t + d + p + k).all()
        or (k < 0).any()
        or (k > 1).any()
        or (d > t + 1.0e-5).any()
    ):
        raise ValueError("Physical bounds")
    return t + np.maximum(np.minimum(d - t, 0), k * np.clip(p, -CAP, CAP))


def predictors(
    fields: np.ndarray, ts: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> tuple:
    """Derive temporal features only from FART values within this single run."""
    if fields.shape != (len(ts), 7, 60, len(lat)) or not np.isfinite(fields).all():
        raise ValueError("Bad forecast shape")
    t, d, v, sky, sigma, p = (fields[:, i].astype("d") for i in range(6))
    lead = np.arange(1, 61)[None, :, None]
    sun, clock = geometry(ts[:, None] + np.arange(1, 61), lon, lat)
    gate0 = gate(t, sun)
    a = uniform_filter1d(t, 13, axis=1, mode="nearest")
    low = minimum_filter1d(t, 13, axis=1, mode="nearest")
    high = maximum_filter1d(t, 13, axis=1, mode="nearest")
    front = np.minimum(np.arange(60) + 3, 59)
    back = np.maximum(np.arange(60) - 3, 0)
    b = (t[:, front] - t[:, back]) / (front - back)[None, :, None]
    temp = np.clip((t - 35) / 25, -2, 2)
    wind = np.clip((v - 7) / 7, -1, 2)
    dry = np.clip((t - d - 6) / 10, -1, 2)
    cloud = sky / 50 - 1
    spread = np.clip((sigma - 4) / 4, -1, 2)
    hour = np.broadcast_to((lead - 30) / 30, t.shape)
    dep = np.clip((t - a) / 4, -2, 2)
    span = np.clip((high - low - 10) / 10, -1, 2)
    trend = np.clip(b / 2, -2, 2)
    trough = np.exp((low - t) / 2)
    calm = 1 / (1 + v / 4)
    clear = np.clip(1 - sky / 100, 0, 1)
    matrix = np.stack(
        [
            np.ones_like(t),
            temp,
            wind,
            cloud,
            dry,
            spread,
            p,
            sun,
            clock,
            hour,
            dep,
            span,
            trend,
            trough,
            calm * clear,
            dry * clear,
            calm * dry,
            calm * trough,
            cloud * dep,
            hour * temp,
            hour * dep,
            sun * wind,
        ],
        axis=-1,
    )
    if matrix.shape[-1] != len(FEATURES) or not np.isfinite(matrix).all():
        raise ValueError("Feature mismatch")
    return matrix, gate0


def training_y(root: Path, z: dict) -> np.ndarray:
    if not np.array_equal(z["issues"], nd.calendar(root, "training")):
        raise ValueError("Only 2025 development forecasts are allowed")
    receipt = f.check(nd.ex.home(root) / "2025/labels.json", fit.EARLY)
    path = records.PROCESSED / "surface-2025.npy"
    if f.hash_file(path) != receipt["original"]:
        raise ValueError("Development thermometers changed")
    obs = np.load(path, mmap_mode="r", allow_pickle=False)
    init = z["issues"] - gauges.start(2025)
    valid = init[:, None, None] + np.arange(1, 61)[None, :, None]
    if valid.min() < 1 or valid.max() >= len(obs) - 1:
        raise ValueError("Labels outside year")
    np.testing.assert_array_equal(obs[init[:, None], z["ids"], 0], z["start"][:, :, 0])
    y = obs[valid, z["ids"][None, None, :], 0].astype("d")
    if f.hash_file(path) != receipt["original"] or np.isinf(y).any():
        raise ValueError("Bad temperature archive")
    return y


def estimate(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Iteratively reweighted ridge, residuals in Fahrenheit."""
    if (
        not np.isfinite(y).all()
        or not np.isfinite(x).all()
        or x.shape != (len(y), len(FEATURES))
        or len(y) == 0
    ):
        raise ValueError("Need complete training sample")
    ridge = np.eye(x.shape[1]) * len(y) * RIDGE
    ridge[0, 0] *= 0.05
    beta = np.zeros(x.shape[1])
    for _ in range(ITERATIONS):
        weights = 1 / np.hypot(1.0, y - x @ beta)
        beta = np.linalg.solve(
            x.T @ (x * weights[:, None]) + ridge, x.T @ (y * weights)
        )
    return beta


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    def stats(u: np.ndarray, v: np.ndarray) -> dict:
        e = (v - u)[np.isfinite(u)]
        return {
            "n": len(e),
            "abs": float(np.abs(e).mean()),
            "bias": float(e.mean()),
        }

    return {
        "hourly": stats(y, p),
        "low1": stats(y[:, :24].min(1), p[:, :24].min(1)),
        "low2": stats(y[:, 24:48].min(1), p[:, 24:48].min(1)),
    }


def training(root: Path) -> str:
    m, z = nd.read(root, "training", TRAIN)
    y = training_y(root, z)
    lon, lat = coords(m, z)
    features = z["fields"]
    temp = features[:, 0].astype("d")
    dew = features[:, 1].astype("d")
    rows = []
    response = []
    steps = []
    for i in range(len(y)):
        x, k = predictors(features[i : i + 1], z["issues"][i : i + 1], lon, lat)
        ok = np.isfinite(y[i]) & (k[0] > 0)
        rows.append(x[0][ok] * k[0][ok, None])
        response.append((y[i] - temp[i])[ok])
        steps.extend([i] * int(ok.sum()))
    x = np.concatenate(rows)
    error = np.concatenate(response)
    step = np.asarray(steps)
    del rows, response, steps
    diff = y[:, :24].min(1) - temp[:, :24].min(1)
    days, day = np.unique(z["issues"] // 24, return_inverse=True)
    if len(days) != 24 or not np.all(np.bincount(day) == 6):
        raise ValueError("Development starts changed")
    forecast = np.full_like(temp, np.nan)
    simple = forecast.copy()
    folds = []
    for side in (0, 1):
        inside = day % 2 == side
        use = ~inside[step]
        beta = estimate(x[use], error[use])
        mean = float(np.nanmean(diff[~inside]))
        for j in np.flatnonzero(inside):
            features_j, k = predictors(
                features[j : j + 1], z["issues"][j : j + 1], lon, lat
            )
            forecast[j] = apply(temp[j], dew[j], features_j[0] @ beta, k[0])
            simple[j] = apply(temp[j], dew[j], mean, k[0])
        folds.append(
            {"held_out": days[side::2].tolist(), "n": int(use.sum()), "mean": mean}
        )
    if not np.isfinite(forecast + simple).all():
        raise ValueError("Incomplete cross-validation")
    beta = estimate(x, error)
    mean = float(np.nanmean(diff))
    return f.record(
        nd.folder(root, "training") / "fit.json",
        {
            "source": TRAIN,
            "code": f.hash_file(Path(__file__)),
            "interpolation": nd.FIELDS,
            "catalog": CATALOG,
            "training": fit.EARLY,
            "names": FEATURES,
            "beta": beta.tolist(),
            "mean": mean,
            "samples": len(error),
            "folds": folds,
            "development": {
                "model": metrics(y, temp),
                "shift": metrics(y, simple),
                "estimate": metrics(y, forecast),
            },
        },
    )


def predict(root: Path, pin: str) -> str:
    study = f.check(nd.folder(root, "training") / "fit.json", pin)
    m, z = nd.read(root, "separate", TEST)
    if (
        study["source"] != TRAIN
        or study["code"] != f.hash_file(Path(__file__))
        or tuple(study["names"]) != FEATURES
    ):
        raise ValueError("Changed correction")
    lon, lat = coords(m, z)
    beta = np.asarray(study["beta"])
    temp = z["fields"][:, 0].astype("d")
    dew = z["fields"][:, 1].astype("d")
    adjusted = np.empty_like(temp)
    shift = np.empty_like(temp)
    for j in range(len(temp)):
        features, k = predictors(
            z["fields"][j : j + 1], z["issues"][j : j + 1], lon, lat
        )
        adjusted[j] = apply(temp[j], dew[j], features[0] @ beta, k[0])
        shift[j] = apply(temp[j], dew[j], study["mean"], k[0])
    folder = nd.folder(root, "separate")
    sig = f.arrays(
        folder / "cool.npz",
        {
            "candidate": adjusted.astype("f"),
            "shift": shift.astype("f"),
            "issues": z["issues"],
        },
    )
    return f.record(
        folder / "cool.json",
        {
            "model": pin,
            "code": study["code"],
            "inputs": TEST,
            "data": sig,
            "max_abs_f": float(np.max(np.abs(adjusted - temp))),
            "mean_abs_f": float(np.mean(np.abs(adjusted - temp))),
            "n": int(temp.size),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fit")
    arg = p.parse_args()
    LOG.info(
        "Cooling %s", predict(arg.root, arg.fit) if arg.fit else training(arg.root)
    )
