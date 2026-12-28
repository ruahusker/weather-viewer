"""Issue 24-hour temperature distributions without altering the hourly curve."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from scripts.fart_agent import files as f
from scripts.fart_windows import cooling as model
from scripts.fart_windows import new_dates as nd

LOG = logging.getLogger(__name__)
FIT = "233ec421691fdddc9a45cf7ced61959a6b23eeebd3e68342b8f03437678ea5b4"
PROB = np.array(
    [
        0.01,
        0.025,
        0.05,
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        0.95,
        0.975,
        0.99,
    ]
)
FEATURES = (
    "constant",
    "low",
    "range",
    "flat_hours",
    "end",
    "scatter",
    "change",
    "wind",
    "sky",
    "wet",
    "dry",
    "clear_calm",
    "sun",
    "clock",
    "cold",
    "spread",
    "spread_mean",
    "trend",
    "deviation",
    "cloud_change",
)
OFFSETS = (0, 24)
SHRINK = 0.003
SOFT = 0.06


def design(
    fields: np.ndarray,
    stamps: np.ndarray,
    offset: int,
    lon: np.ndarray,
    lat: np.ndarray,
) -> tuple:
    """Use only this FART forecast and geometry for the selected 24 hours."""
    if (
        offset not in OFFSETS
        or fields.shape != (len(stamps), 7, 60, len(lon))
        or len(lon) != len(lat)
    ):
        raise ValueError("Wrong forecast fields")
    valid = stamps[:, None] + np.arange(offset + 1, offset + 25)
    a = fields[:, :, offset : offset + 24]
    if not np.isfinite(a).all():
        raise ValueError("Incomplete forecast")
    t = a[:, 0].astype("d")
    rank = np.argmin(t, axis=1)[:, None]

    def near(x: np.ndarray) -> np.ndarray:
        return np.take_along_axis(x, rank, axis=1)[:, 0].astype("d")

    low = near(t)
    delta = t - low[:, None]
    dry = low - near(a[:, 1])
    wind = near(a[:, 2])
    sky = near(a[:, 3])
    spread = near(a[:, 4])
    wet = near(a[:, 5])
    sun, clock = model.geometry(valid, lon, lat)
    tmean = t.mean(1)
    local = np.clip(1.0 - delta / 4.0, 0, 1).sum(1)
    cv = (1.0 - sky / 100) / (1.0 + wind / 5.0)
    x = np.stack(
        [
            np.ones_like(low),
            (low - 45) / 25,
            (np.ptp(t, axis=1) - 15) / 10,
            (local - 4) / 4,
            np.minimum(rank[:, 0], 23 - rank[:, 0]) <= 1,
            t.std(1) / 5 - 1.0,
            (t[:, -1] - t[:, 0]) / 15,
            (wind - 7) / 7,
            sky / 50 - 1,
            wet,
            (dry - 5) / 10,
            cv,
            near(sun),
            near(clock),
            np.maximum(0, 32.0 - low) / 15,
            spread / 4 - 1,
            a[:, 4].mean(1) / 4 - 1,
            np.abs(np.diff(t, axis=1)).mean(1) - 1,
            (tmean - low) / 7 - 1,
            np.ptp(a[:, 3], axis=1) / 50,
        ],
        axis=-1,
    )
    if x.shape[-1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("Bad low estimate")
    return low, x.clip(-3, 3)


def objective(beta: np.ndarray, x: np.ndarray, y: np.ndarray, q: float) -> tuple:
    """Smooth the pinball loss in a small interval around zero."""
    v = x @ beta - y
    absval = np.hypot(v, SOFT)
    value = np.mean(0.5 * absval + (0.5 - q) * v) + 0.5 * SHRINK * (beta[1:] @ beta[1:])
    grad = x.T @ ((0.5 * v / absval + 0.5 - q) / len(y))
    grad[1:] += SHRINK * beta[1:]
    return value, grad


def train(x: np.ndarray, y: np.ndarray) -> tuple:
    if (
        x.shape != (len(y), len(FEATURES))
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or len(y) < 100
    ):
        raise ValueError("Invalid training rows")
    base = np.quantile(y, PROB)
    batch = []
    for q, b in zip(PROB, base, strict=True):
        init = np.zeros(x.shape[1])
        init[0] = b
        fit = minimize(
            objective,
            init,
            args=(x, y, q),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 300, "ftol": 1.0e-11, "gtol": 1.0e-7},
        )
        if not fit.success or not np.isfinite(fit.x).all():
            raise ValueError(f"Quantile fit failed: {fit.message}")
        batch.append(fit.x)
    return base, np.stack(batch)


def train_period(z: dict, y: np.ndarray, coordinates: tuple, offset: int) -> dict:
    low, x = design(z["fields"], z["issues"], offset, *coordinates)
    outcome = y[:, offset : offset + 24].min(1)
    ok = np.isfinite(outcome)
    base, coef = train(x[ok], (outcome - low)[ok])
    return {
        "start": offset + 1,
        "end": offset + 24,
        "samples": int(ok.sum()),
        "fixed": base.tolist(),
        "conditional": coef.tolist(),
    }


def fit(root: Path) -> str:
    m, z = nd.read(root, "training", model.TRAIN)
    folder = nd.folder(root, "training")
    hourly = f.check(folder / "fit.json", FIT)
    if hourly["code"] != f.hash_file(Path(model.__file__)):
        raise ValueError("Unexpected features")
    y = model.training_y(root, z)
    coordinates = model.coords(m, z)
    return f.record(
        folder / "low-fit.json",
        {
            "code": f.hash_file(Path(__file__)),
            "development": model.TRAIN,
            "grid": FIT,
            "features": FEATURES,
            "prob": PROB.tolist(),
            "shrink": SHRINK,
            "soft": SOFT,
            "periods": [train_period(z, y, coordinates, t) for t in OFFSETS],
        },
    )


def curves(z: dict, meta: dict, study: dict) -> dict:
    out = {"issues": z["issues"]}
    coord = model.coords(meta, z)
    for offset, entry in zip(OFFSETS, study["periods"], strict=True):
        low, x = design(z["fields"], z["issues"], offset, *coord)
        truth = offset // 24 + 1
        effect = x @ np.asarray(entry["conditional"]).T
        if not np.isfinite(effect).all() or effect.shape != (*low.shape, len(PROB)):
            raise ValueError("Invalid quantile forecasts")
        # Rearrangement makes quantiles monotone without consulting observations.
        out[f"vary{truth}"] = (low[..., None] + np.sort(effect, axis=-1)).astype("f")
        out[f"fixed{truth}"] = (low[..., None] + np.asarray(entry["fixed"])).astype("f")
    return out


def issue(root: Path, pin: str) -> str:
    source = f.check(nd.folder(root, "training") / "low-fit.json", pin)
    if (
        source["code"] != f.hash_file(Path(__file__))
        or source["grid"] != FIT
        or source["prob"] != PROB.tolist()
        or source["development"] != model.TRAIN
    ):
        raise ValueError("Unrecognized calibration")
    m, z = nd.read(root, "separate", model.TEST)
    folder = nd.folder(root, "separate")
    x = curves(z, m, source)
    data = f.arrays(folder / "low.npz", x)
    return f.record(
        folder / "low.json",
        {
            "inputs": model.TEST,
            "fit": pin,
            "data": data,
            "code": source["code"],
            "shape": list(x["vary1"].shape),
            "hours": [[1, 24], [25, 48]],
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fit")
    args = p.parse_args()
    LOG.info("Minimum %s", issue(args.root, args.fit) if args.fit else fit(args.root))
