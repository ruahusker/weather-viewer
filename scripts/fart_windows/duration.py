"""Estimate which half of a six-hour wet episode is affected, using FART alone."""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from scripts.fart_agent import files as f
from scripts.fart_windows import coherence as coh
from scripts.fart_windows import cooling, fit, gauges, verify
from scripts.fart_windows import new_dates as nd
from scripts.fart_windows import wet_replay as replay

LOG = logging.getLogger(__name__)
TRIAL = "57a377389516b51f03944ad38204dab2e5e1faf74fa769d9f43fd6c303ea74c9"
FEATURES = (
    "constant",
    "any",
    "any_squared",
    "mean",
    "sum_vs_six",
    "peak",
    "first",
    "last",
    "difference",
    "relative",
    "mean_difference",
    "slope",
    "before",
    "after",
    "before_after",
    "lead",
    "temp",
    "dry",
    "cloud",
    "wind",
    "lead_any",
    "cloud_trend",
    "dry_trend",
)
RIDGE = 0.001
LABELS = ("first", "last", "both")


def state(three: np.ndarray) -> np.ndarray:
    """0 dry, 1 earlier, 2 later, 3 both. Missing means either half incomplete."""
    if np.isinf(three).any() or not np.isin(three[np.isfinite(three)], [0, 1]).all():
        raise ValueError("Bad observed event")
    z = coh.matrix(three)
    return z[:, :, 0] + 2 * z[:, :, 1]


def classic(fields: np.ndarray, coefficients: dict) -> tuple:
    h = fields[:, 5]
    six = nd.six(fields)[:, ::6]
    a, b = fit.endpoints(h, 3)
    for lo, hi in fit.PARTS:
        pos = np.s_[:, lo // 3 : hi // 3]
        w = coefficients[fit.key(lo, hi)]["weight"]
        a[pos] = a[pos] * (1 - w) + b[pos] * w
    return coh.project(h, a, six)[:2]


def features(fields: np.ndarray, whole: np.ndarray) -> np.ndarray:
    if (
        fields.shape != (whole.shape[0], 7, 60, whole.shape[-1])
        or whole.shape[1] != 10
        or not np.isfinite(fields).all()
    ):
        raise ValueError("Expected all 60 hours")

    def series(i: int) -> np.ndarray:
        return fit.group(fields[:, i].astype("d"), 6)

    h = series(5)
    a = h[:, :, :3]
    b = h[:, :, 3:]
    p = a.max(2)
    q = b.max(2)
    temp = series(0)
    cloud = series(3) / 100
    dry = np.maximum(temp - series(1), 0) / 10
    wind = series(2).mean(2) / 8
    prior = np.concatenate([h[:, :1, 0], h[:, :-1, -1]], axis=1)
    later = np.concatenate([h[:, 1:, 0], h[:, -1:, -1]], axis=1)
    scale = 0.015 + whole
    lead = np.broadcast_to((np.arange(10)[None, :, None] - 4.5) / 4.5, whole.shape)
    cols = [
        np.ones_like(whole),
        whole,
        whole**2,
        h.mean(2),
        h.sum(2) / scale - 2,
        h.max(2) / scale,
        p,
        q,
        p - q,
        (p - q) / scale,
        (a.mean(2) - b.mean(2)) / scale,
        (h[:, :, 0] - h[:, :, -1]) / scale,
        prior,
        later,
        (prior - later) / scale,
        lead,
        (temp.mean(2) - 50) / 25,
        dry.mean(2),
        cloud.mean(2),
        wind,
        lead * whole,
        cloud[:, :, -1] - cloud[:, :, 0],
        dry[:, :, -1] - dry[:, :, 0],
    ]
    x = np.stack(cols, axis=-1).clip(-4.0, 4.0)
    if x.shape != (*whole.shape, len(FEATURES)) or not np.isfinite(x).all():
        raise ValueError("Incomplete event features")
    return x


def objective(flat: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple:
    w = flat.reshape(x.shape[-1], 3)
    logits = x @ w
    n = len(y)
    ll = log_softmax(logits, axis=1)
    value = -ll[np.arange(n), y].mean() + 0.5 * RIDGE * np.square(w[1:]).sum()
    err = np.exp(ll)
    err[np.arange(n), y] -= 1
    g = x.T @ err / n
    g[1:] += RIDGE * w[1:]
    return value, g.ravel()


def learn(x: np.ndarray, labels: np.ndarray) -> tuple:
    if x.shape[:-1] != labels.shape:
        raise ValueError("Labels must match six-hour events")
    ok = np.isfinite(labels) & (labels > 0)
    events = labels[ok]
    if not np.array_equal(np.unique(events), [1, 2, 3]) or not np.isfinite(x[ok]).all():
        raise ValueError("Need examples of each wet-period outcome")
    y = events.astype(int) - 1
    result = minimize(
        objective,
        np.zeros(x.shape[-1] * 3),
        args=(x[ok], y),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 2e-7, "ftol": 1.0e-11, "maxiter": 400},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Failed duration fit")
    return result.x.reshape(-1, 3), {
        k: int((y == j).sum()) for j, k in enumerate(LABELS)
    }


def generate(fields: np.ndarray, six: np.ndarray, weights: np.ndarray) -> tuple:
    x = features(fields, six)
    conditional = softmax(x @ weights, axis=-1)
    if conditional.shape != (*six.shape, 3):
        raise ValueError("Invalid fitted outcome dimension")
    # First-half odds include both the first-only and both cases.
    guess = np.stack([six * (1 - conditional[..., i]) for i in (1, 0)], axis=2)
    new, s, checks = coh.project(
        fields[:, 5], guess.reshape(len(x), 20, x.shape[2]), six
    )
    if not np.allclose(s, six, rtol=0, atol=1.0e-12):
        raise ValueError("Six-hour forecast changed")
    return new, checks


def development(root: Path) -> str:
    _, z = nd.read(root, "training", cooling.TRAIN)
    prior = gauges.forecasts(root, 2025)
    labels = fit.verified(root, 2025, fit.EARLY, prior)
    np.testing.assert_array_equal(z["ids"], prior["ids"])
    np.testing.assert_array_equal(z["issues"], prior["issues"])
    np.testing.assert_array_equal(z["fields"][:, 5], prior["prob"])
    target = state(fit.evaluate_target(labels, prior["launch"], 3))
    original = f.check(nd.ex.home(root) / "issued.json", verify.ISSUE)
    _, s = classic(z["fields"], original["weights"]["3"])
    w, counts = learn(features(z["fields"], s), target)
    return f.record(
        replay.location(root) / "coefficients.json",
        {
            "inputs": cooling.TRAIN,
            "measurements": fit.EARLY,
            "weights": w.tolist(),
            "states": LABELS,
            "terms": FEATURES,
            "regularization": RIDGE,
            "events": counts,
            "source": f.hash_file(Path(__file__)),
        },
    )


def weather(root: Path, signature: str) -> tuple:
    path = replay.location(root)
    meta = f.check(path / "weather.json", signature)
    orig = f.check(path / "check.json", TRIAL)
    if (
        meta["check"] != TRIAL
        or meta["code"] != orig["code"]
        or meta["code"] != f.hash_file(Path(replay.__file__))
        or meta["data"] != f.hash_file(path / "weather.npz")
        or tuple(meta["fields"]) != nd.FIELDS
    ):
        raise ValueError("Unknown forecast sample")
    with np.load(path / "weather.npz", allow_pickle=False) as data:
        values = dict(data)
    np.testing.assert_array_equal(values["issues"], replay.times(root))
    np.testing.assert_array_equal(values["ids"], nd.ex.sites(root)["station_ids"])
    return meta, values


def issue(root: Path, forecast: str, pin: str) -> str:
    path = replay.location(root)
    model = f.check(path / "coefficients.json", pin)
    _, z = weather(root, forecast)
    w = nd.ex.home(root)
    rule = f.check(w / "issued.json", verify.ISSUE)
    if (
        model["inputs"] != cooling.TRAIN
        or model["source"] != f.hash_file(Path(__file__))
        or tuple(model["terms"]) != FEATURES
        or rule["code"] != f.hash_file(Path(fit.__file__))
    ):
        raise ValueError("Unknown method")
    previous, total = classic(z["fields"], rule["weights"]["3"])
    new, stats = generate(z["fields"], total, np.array(model["weights"]))
    data = f.arrays(
        path / "issued.npz",
        {"previous": previous, "new": new, "total": total, "dates": z["issues"]},
    )
    return f.record(
        path / "issued.json",
        {
            "fit": pin,
            "forecast": forecast,
            "old": verify.ISSUE,
            "data": data,
            "source": model["source"],
            "coherence": f.hash_file(Path(coh.__file__)),
            "changes": stats,
            "saved": datetime.now(UTC).isoformat(),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--forecast")
    arg = parser.parse_args()
    LOG.info(
        "Duration %s",
        issue(arg.root, arg.forecast, arg.pin) if arg.pin else development(arg.root),
    )
