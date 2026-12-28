"""Paired, first-event timing against hourly ASOS thermometers.

Crossing a temperature threshold does not imply ice, precipitation or a front.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import extract, verify
from scripts.fart_windows import thermometers as th

LOG = logging.getLogger(__name__)
TOL = 1.0e-8
BANDS = ((1, 12), (13, 36), (37, 60))


def first(x: np.ndarray, start: np.ndarray, event: str) -> np.ndarray:
    """One time in hours per launch and station. Zero means no event."""
    if x.ndim != 3 or x.shape[1] < 3 or start.shape != x[:, 0].shape:
        raise ValueError("Expected matching issue, hour and station dimensions")
    if not np.isfinite(x).all() or not np.isfinite(start).all():
        raise ValueError("Require complete meteorological records")
    if event == "freeze2":
        frozen = x <= TOL
        ok = frozen[:, :-1] & frozen[:, 1:]
        lo = 1
    elif event == "freeze1":
        ok = x <= TOL
        lo = 1
    elif event == "drop":
        base = np.concatenate([start[:, None], x[:, :-3]], axis=1)
        ok = 1.8 * (base - x[:, 2:]) >= 10 - TOL
        lo = 3
    else:
        raise ValueError("Unknown event")
    return np.where(ok.any(1), ok.argmax(1) + lo, 0)


def period(x: np.ndarray) -> np.ndarray:
    """Repeat each local clock hour on its previous UTC day, through F60."""
    if x.ndim != 3 or x.shape[1] != 24 or np.isinf(x).any():
        raise ValueError("Expected day ending at launch")
    return x[:, np.arange(60) % 24]


def reduce(a: np.ndarray) -> np.ndarray:
    return a.sum(1, dtype="d")


def timed(t: np.ndarray, u: np.ndarray, eligible: np.ndarray, boot: np.ndarray) -> dict:
    """Account for first-event errors even when the issue never calls the event."""
    if (
        t.shape != u.shape
        or eligible.shape != t.shape
        or t.ndim != 2
        or eligible.dtype != bool
    ):
        raise ValueError("Incompatible event arrays")
    obs = eligible & (t > 0)
    call = eligible & (u > 0)
    common = obs & call
    misses = obs & ~call
    false = call & ~obs
    dt = u - t
    err = np.abs(dt)
    yes = common & (err <= 3)

    def frac(a: np.ndarray, b: np.ndarray) -> dict:
        return verify.interval(reduce(a), reduce(b), boot)

    breakdown = {}
    for a, b in BANDS:
        m = obs & (t >= a) & (t <= b)
        breakdown[f"{a}-{b}"] = {
            "events": int(m.sum()),
            "found": int((m & call).sum()),
            "within_three": int((m & yes).sum()),
            "rate": frac(m & yes, m),
        }
    return {
        "n": int(eligible.sum()),
        "events": int(obs.sum()),
        "calls": int(call.sum()),
        "hits": int(common.sum()),
        "misses": int(misses.sum()),
        "false": int(false.sum()),
        "correct_none": int((eligible & ~obs & ~call).sum()),
        "detection": frac(common, obs),
        "false_share": frac(false, call),
        "per_thousand_clear": frac(false * 1000, eligible & ~obs),
        "csi": frac(common, obs | call),
        "within_three": int(yes.sum()),
        "within_three_precision": frac(yes, call),
        "within_three_csi": frac(yes, obs | call),
        "timing": {str(h): frac(common & (err <= h), obs) for h in (0, 1, 3, 6)},
        "matched_mae_h": frac(np.where(common, err, 0), common),
        "matched_signed_h": frac(np.where(common, dt, 0), common),
        "matched_median_h": float(np.median(err[common])) if common.any() else None,
        "observed_first": breakdown,
        "issue_counts": {
            "observed": reduce(obs).astype(int).tolist(),
            "predicted": reduce(call).astype(int).tolist(),
            "within_three": reduce(yes).astype(int).tolist(),
        },
    }


def event_metrics(
    y: np.ndarray,
    x: dict,
    start: np.ndarray,
    eligible: np.ndarray,
    event: str,
    boot: np.ndarray,
) -> dict:
    t = first(y, start, event)
    events = eligible & (t > 0)
    valid = reduce(events)
    models = {k: timed(t, first(p, start, event), eligible, boot) for k, p in x.items()}

    def correct(k: str) -> np.ndarray:
        return np.asarray(models[k]["issue_counts"]["within_three"])

    return {
        "n": int(eligible.sum()),
        "events": int(events.sum()),
        "starts_with_events": int(np.sum(valid > 0)),
        "models": models,
        "timed_recall_fart_minus_other": {
            k: verify.interval(correct("fart") - correct(k), valid, boot)
            for k in models
            if k != "fart"
        },
    }


def low(
    y: np.ndarray, x: dict, eligible: np.ndarray, boot: np.ndarray, begin: int
) -> dict:
    stop = begin + 24
    target = y[:, begin:stop].min(1)
    count = reduce(eligible)
    output = {}
    allerr = {}
    for name, p in x.items():
        change = (p[:, begin:stop].min(1) - target) * 1.8
        error = reduce(np.where(eligible, np.abs(change), 0))
        allerr[name] = error
        output[name] = {
            "abs_f": verify.interval(error, count, boot),
            "bias_f": verify.interval(reduce(change * eligible), count, boot),
            "within_3f": verify.interval(
                reduce((np.abs(change) <= 3 + TOL) & eligible), count, boot
            ),
        }
    return {
        "hours": [begin + 1, stop],
        "n": int(count.sum()),
        "models": output,
        "fart_minus_other_f": {
            k: verify.interval(allerr["fart"] - e, count, boot)
            for k, e in allerr.items()
            if k != "fart"
        },
    }


def score(measured: np.ndarray, models: dict) -> dict:
    if measured.ndim != 3 or measured.shape[1] != 84 or np.isinf(measured).any():
        raise ValueError("Need 24 previous reports followed by 60 verification reports")
    mask = np.isfinite(measured).all(1)
    if any(
        p.shape != measured[:, 24:].shape or not np.isfinite(p).all()
        for p in models.values()
    ):
        raise ValueError("Model data do not match")
    # All incomplete series are excluded before evaluating any statistic.
    known = np.where(mask[:, None], measured, 0)
    start = known[:, 23]
    y = known[:, 24:]
    x = {**models, "yesterday": period(known[:, :24])}
    boot = verify.draws(len(known))
    warm = mask & (start > 0)
    return {
        "all": int(mask.size),
        "complete": int(mask.sum()),
        "incomplete": int((~mask).sum()),
        "warm_start": int(warm.sum()),
        "freeze2": event_metrics(y, x, start, warm, "freeze2", boot),
        "freeze1": event_metrics(y, x, start, warm, "freeze1", boot),
        "drop": event_metrics(y, x, start, mask, "drop", boot),
        "minimum": [low(y, x, mask, boot, t) for t in (0, 24)],
    }


def run(root: Path, pin: str) -> str:
    z = th.load(root, pin)
    values = z["forecast"]
    results = score(
        z["temperature"], {k: values[:, i] for i, k in enumerate(th.MODELS)}
    )
    return f.record(
        extract.home(root) / "temperature/report.json",
        {
            "start_hours": z["dates"].tolist(),
            "forecast": pin,
            "summary": results,
            "bootstrap": {"draws": verify.N, "seed": verify.SEED, "unit": "launch"},
            "code": f.hash_file(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    LOG.info("Temperature events %s", run(**vars(p.parse_args())))
