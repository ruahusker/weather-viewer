"""Compare first-freeze timing, rolling minima and low-temperature intervals."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_windows import cooling, minimum, verify
from scripts.fart_windows import new_dates as nd
from scripts.fart_windows import replay_metrics as rm
from scripts.fart_windows import temp_change as tc

LOG = logging.getLogger(__name__)


def net(x: np.ndarray) -> np.ndarray:
    return verify.reduce_by_issue(x)


def paired(losses: dict, ok: np.ndarray, boot: np.ndarray) -> dict:
    """Report paired differences against each previous column."""
    n = net(ok)
    out = {}
    old = {}
    if ok.dtype != bool:
        raise ValueError("Need explicit eligibility mask")
    for name, x in losses.items():
        if x.shape != ok.shape or not np.isfinite(x[ok]).all():
            raise ValueError("Missing paired measurement")
        total = net(np.where(ok, x, 0))
        out[name] = {
            "mean": verify.interval(total, n, boot),
            "minus": {k: verify.interval(total - y, n, boot) for k, y in old.items()},
        }
        old[name] = total
    return {"n": int(n.sum()), "results": out}


def point(
    y: np.ndarray, pred: dict, boot: np.ndarray, mask: np.ndarray | None = None
) -> dict:
    ok = np.isfinite(y)
    if mask is not None:
        ok = ok & mask
    rel = {k: p - y for k, p in pred.items()}
    errors = paired({k: np.abs(q) for k, q in rel.items()}, ok, boot)
    for k, r in errors["results"].items():
        v = rel[k]
        r["bias"] = verify.divide(np.where(ok, v, 0).sum(), ok.sum())
        r["within_three_f"] = verify.divide((ok & (np.abs(v) <= 3)).sum(), ok.sum())
    return errors


def quantile(x: np.ndarray, p: float) -> np.ndarray:
    return x[..., list(minimum.PROB).index(p)]


def probability(x: np.ndarray, threshold: float = 32.0) -> np.ndarray:
    """Interpolate the forecast CDF between quantiles, bounding both tails at 1%."""
    levels = minimum.PROB
    if (
        not np.isfinite(x).all()
        or x.shape[-1] != len(levels)
        or np.any(np.diff(x, axis=-1) < 0)
    ):
        raise ValueError("Quantile order")
    n = (x <= threshold).sum(-1)
    hi = n.clip(1, len(levels) - 1)
    lo = hi - 1
    a = np.take_along_axis(x, lo[..., None], axis=-1)[..., 0]
    b = np.take_along_axis(x, hi[..., None], axis=-1)[..., 0]
    fraction = np.divide(
        threshold - a, b - a, out=np.zeros_like(a, dtype="d"), where=b > a
    ).clip(0, 1)
    inside = levels[lo] + (levels[hi] - levels[lo]) * fraction
    return np.where(n == 0, levels[0], np.where(n == len(levels), levels[-1], inside))


def interval_loss(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Central 80% interval score in F. Miss distance costs ten times width."""
    if (lo > hi).any():
        raise ValueError("Reversed interval")
    return (hi - lo) + 10 * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def ranges(y: np.ndarray, curves: dict, boot: np.ndarray) -> dict:
    ok = np.isfinite(y)
    loss = {}
    brier = {}
    fields = {}
    for k, x in curves.items():
        lo = quantile(x, 0.1)
        hi = quantile(x, 0.9)
        loss[k] = interval_loss(y, lo, hi)
        risk = probability(x)
        brier[k] = (risk - (y <= 32)) ** 2
        fields[k] = {
            "mean_width": float((hi - lo)[ok].mean()),
            "coverage": float(((y >= lo) & (y <= hi))[ok].mean()),
            "cold_tail": float((y < lo)[ok].mean()),
            "warm_tail": float((y > hi)[ok].mean()),
            "mean_freeze": float(risk[ok].mean()),
            "reliability": verify.reliability((y[ok] <= 32).astype("d"), risk[ok]),
        }
    return {
        "interval": paired(loss, ok, boot),
        "brier": paired(brier, ok, boot),
        "observed_freeze": float((y[ok] <= 32).mean()),
        "details": fields,
    }


def freeze_h(y: np.ndarray, curve: dict, boot: np.ndarray) -> dict:
    complete = np.isfinite(y).all(1)
    start = np.where(complete, y[:, 23], 32)
    warm = complete & (start > 32)
    truth = (np.where(complete[:, None], y[:, 24:], 32) - 32) / 1.8
    preds = {k: (v - 32) / 1.8 for k, v in curve.items()}
    result = tc.event_metrics(truth, preds, (start - 32) / 1.8, warm, "freeze2", boot)
    observed = tc.first(truth, (start - 32) / 1.8, "freeze2")
    no = net(warm & (observed == 0))
    false = {}
    for k, p in preds.items():
        issued = tc.first(p, (start - 32) / 1.8, "freeze2")
        false[k] = net(warm & (observed == 0) & (issued > 0))
    result["extra_false_per_1000"] = {
        k: verify.interval(1000 * (v - false["fart"]), no, boot)
        for k, v in false.items()
        if k != "fart"
    }
    return result


def measurements(
    temperatures: np.ndarray, p: dict, curves: dict, boot: np.ndarray, sun: np.ndarray
) -> dict:
    truth = temperatures[:, 24:].astype("d")
    if not all(a.shape == truth.shape and np.isfinite(a).all() for a in p.values()):
        raise ValueError("Forecast grid mismatch")
    freeze = freeze_h(temperatures.astype("d"), p, boot)
    hourly = {
        "all": point(truth, p, boot),
        "day": point(truth, p, boot, sun >= 0.25),
        "night": point(truth, p, boot, sun <= -0.10),
        "near_32": point(truth, p, boot, np.abs(truth - 32) <= 5),
        "warm": point(truth, p, boot, truth >= 65),
    }
    periods = {}
    for j, offset in enumerate(minimum.OFFSETS, 1):
        ix = np.s_[:, offset : offset + 24]
        minimum_y = truth[ix].min(1)
        forecast = {k: v[ix].min(1) for k, v in p.items()}
        distributions = {k: curves[f"{k}{j}"] for k in ("fixed", "vary")}
        forecast.update({k: quantile(x, 0.5) for k, x in distributions.items()})
        periods[f"{offset + 1}-{offset + 24}"] = {
            "all": point(minimum_y, forecast, boot),
            "near_32": point(minimum_y, forecast, boot, np.abs(minimum_y - 32) <= 5),
            "cold": point(minimum_y, forecast, boot, minimum_y <= 32),
            "warm": point(minimum_y, forecast, boot, minimum_y >= 65),
            "distribution": ranges(minimum_y, distributions, boot),
        }
    return {
        "active": int(np.isfinite(truth).any((0, 1)).sum()),
        "hours": hourly,
        "first": freeze,
        "low": periods,
    }


def run(root: Path) -> str:
    m, z, obs, boot = rm.values(root)
    path = nd.folder(root, "separate")
    data = {}
    for name in ("cool", "low"):
        with np.load(path / (name + ".npz"), allow_pickle=False) as v:
            np.testing.assert_array_equal(v["issues"], z["issues"])
            data.update({k: v[k].astype("d") for k in v if k != "issues"})
    base = z["fields"][:, 0].astype("d")
    times = z["issues"][:, None] + np.arange(1, 61)
    sun, _ = cooling.geometry(times, *cooling.coords(m, z))
    out = {}
    for network, ix in rm.NETWORKS.items():
        curve = {
            "fart": base[..., ix],
            "shift": data["shift"][..., ix],
            "estimate": data["candidate"][..., ix],
        }
        dist = {
            k: x[:, ix]
            for k, x in data.items()
            if x.ndim == 3 and x.shape[-1] == len(minimum.PROB)
        }
        out[network] = measurements(
            obs["temp"][..., ix], curve, dist, boot, sun[..., ix]
        )
        LOG.info("Checked %s", network)
    return rm.receipt(root, "thermals", out, Path(__file__))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Temperature scores %s", run(parser.parse_args().root))
