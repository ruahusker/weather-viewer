"""Paired evaluation of precipitation timing and reliability on fixed 2026 days."""

from __future__ import annotations

import argparse
import itertools
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import extract as ex
from scripts.fart_windows import fit
from scripts.fart_windows import gauges as g

LOG = logging.getLogger(__name__)
ISSUE = "dd3e91558c2d74bf912c4bd83ee2ff8a16b8de75f3afecbb23517fe71551abe8"
LABELS = "e08292714c47020c1efbaa8914406e96b70c8640d7e357c40d9433f2cbb63a38"
NAMES = ("forecast", "climate", "hold", "max", "independent")
BINS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
N = 10000
SEED = 28730312


def draws(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1.0 / n), size=N)


def divide(a: float, b: float) -> float | None:
    return float(a / b) if b else None


def interval(num: np.ndarray, den: np.ndarray, boot: np.ndarray) -> dict:
    """One draw includes every station, lead and report in each sampled launch."""
    if (
        num.shape != den.shape
        or num.shape != (boot.shape[1],)
        or not np.isfinite(num + den).all()
        or (den < 0).any()
    ):
        raise ValueError("Paired blocks changed")
    total = boot @ den
    ok = total > 0
    r = (boot @ num)[ok] / total[ok]
    bounds = np.quantile(r, [0.025, 0.975]).tolist() if r.size else [None, None]
    return {
        "value": divide(num.sum(), den.sum()),
        "bounds": bounds,
        "valid_draws": int(r.size),
    }


def reduce_by_issue(x: np.ndarray) -> np.ndarray:
    return x.reshape(len(x), -1).sum(1, dtype="d")


def loss(y: np.ndarray, p: np.ndarray, ok: np.ndarray) -> np.ndarray:
    if (
        p.shape != y.shape
        or y.shape != ok.shape
        or not np.isfinite(p[ok]).all()
        or np.any((p[ok] < 0) | (p[ok] > 1))
    ):
        raise ValueError("Probability support mismatch")
    return reduce_by_issue(np.where(ok, (p.astype("d") - y) ** 2, 0.0))


def reliability(y: np.ndarray, p: np.ndarray) -> list:
    # Upper endpoint included in the last bin.
    bucket = np.searchsorted(BINS[1:-1], p, side="right")
    records = []
    for i, (a, b) in enumerate(itertools.pairwise(BINS)):
        select = bucket == i
        n = int(select.sum())
        records.append(
            {
                "low": a,
                "high": b,
                "n": n,
                "expected": divide(p[select].sum(dtype="d"), n),
                "actual": divide(y[select].sum(dtype="d"), n),
                "wet": int(y[select].sum()),
            }
        )
    if sum(row["n"] for row in records) != len(y):
        raise ValueError("Lost reliability cases")
    return records


def probability(y: np.ndarray, pred: dict, boot: np.ndarray) -> dict:
    ok = np.isfinite(y)
    n = reduce_by_issue(ok)
    wet = reduce_by_issue(y == 1)
    losses = {k: loss(y, v, ok) for k, v in pred.items()}
    tables = {}
    for k, v in losses.items():
        gap = v - losses["forecast"]
        base = losses["climate"]
        tables[k] = {
            "brier": divide(v.sum(), n.sum()),
            "mean": divide(pred[k][ok].sum(dtype="d"), n.sum()),
            "skill_vs_climate": interval(base - v, base, boot),
            "loss_minus_forecast": interval(gap, n, boot),
        }
    return {
        "n": int(n.sum()),
        "wet": int(wet.sum()),
        "actual": divide(wet.sum(), n.sum()),
        "arms": tables,
        "reliability": reliability(y[ok], pred["forecast"][ok]),
        "wins_over_climate": int((losses["forecast"] < losses["climate"]).sum()),
        "groups": {
            "n": n.tolist(),
            "wet": wet.tolist(),
            "loss": {k: v.tolist() for k, v in losses.items()},
        },
    }


def top_credit(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Tie-aware choice for a single wet slot, last dimension is time."""
    if y.shape != p.shape or y.shape[-1] != 4 or not np.isfinite(p).all():
        raise ValueError("Incomplete 12 hour series")
    if not np.isin(y, [0, 1]).all() or not np.all(y.sum(-1) == 1):
        raise ValueError("Need exactly one event")
    top = p == p.max(axis=-1, keepdims=True)
    return (top * y).sum(-1) / top.sum(-1)


def slots(a: np.ndarray) -> np.ndarray:
    if a.ndim != 3 or a.shape[1] % 4:
        raise ValueError("Require complete four-slot groups")
    return a.reshape(len(a), -1, 4, a.shape[2]).swapaxes(-1, -2)


def timing(y: np.ndarray, pred: dict, previous: np.ndarray, boot: np.ndarray) -> dict:
    z = slots(y)
    valid = np.isfinite(z).all(-1)
    if previous.shape != valid.shape:
        raise ValueError("Unpaired start")
    n = reduce_by_issue(valid)
    candidate = slots(pred["forecast"])
    models = {
        "forecast": candidate,
        "flat": np.broadcast_to(candidate.mean(-1, keepdims=True), candidate.shape),
        "reversed": candidate[..., ::-1],
        "climate": slots(pred["climate"]),
        "max": slots(pred["max"]),
    }
    ok = np.broadcast_to(valid[..., None], z.shape)
    losses = {k: loss(z, v, ok) for k, v in models.items()}
    scores = {
        k: {
            "brier": divide(v.sum(), 4 * n.sum()),
            "loss_minus_forecast": interval(v - losses["forecast"], 4 * n, boot),
            "skill": interval(v - losses["forecast"], v, boot),
            "forecast_wins": int((v > losses["forecast"]).sum()),
        }
        for k, v in losses.items()
    }
    counts = {"n": n.tolist(), "loss": {k: v.tolist() for k, v in losses.items()}}
    checks = {}
    for title, filter_ in (("any", valid), ("dry_at_start", valid & (previous == 0))):
        subset = filter_ & (z.sum(-1) == 1)
        count = reduce_by_issue(subset)
        correct = {}
        for k, prob in models.items():
            credits = top_credit(z[subset], prob[subset])
            correct[k] = np.bincount(
                np.nonzero(subset)[0], weights=credits, minlength=len(y)
            )
        checks[title] = {
            "single_wet": int(count.sum()),
            "complete": int(filter_.sum()),
            "chance": 0.25,
            "top": {k: interval(v, count, boot) for k, v in correct.items()},
            "forecast_minus_climate": interval(
                correct["forecast"] - correct["climate"], count, boot
            ),
            "forecast_minus_reversed": interval(
                correct["forecast"] - correct["reversed"], count, boot
            ),
        }
        counts[title] = {
            "n": count.tolist(),
            "correct": {k: v.tolist() for k, v in correct.items()},
        }
    return {
        "groups": counts,
        "complete": int(n.sum()),
        "timing": scores,
        "top_slot": checks,
    }


def run(root: Path) -> str:
    home = ex.home(root)
    meta = f.check(home / "issued.json", ISSUE)
    if meta["code"] != f.hash_file(Path(fit.__file__)) or meta[
        "forecast"
    ] != f.hash_file(home / "issued.npz"):
        raise ValueError("Forecast changed")
    fc = g.forecasts(root, 2026)
    dates = fc["issues"]
    if len(dates) != 30 or np.min(np.diff(dates)) <= 60:
        raise ValueError("Overlapping test windows")
    climate = fit.history(root, fc)
    outcome = fit.verified(root, 2026, LABELS, fc)
    previous = np.concatenate(
        (g.wet(fc["launch"])[:, None], outcome[:, 11:-1:12]), axis=1
    )
    boot = draws(len(dates))
    table = {}
    diagnostic = {}
    with np.load(home / "issued.npz", allow_pickle=False) as data:
        if not np.array_equal(dates, data["issues"]) or not np.array_equal(
            fc["ids"], data["ids"]
        ):
            raise ValueError("Changed support")
        for w in g.WIDTHS:
            y = fit.evaluate_target(outcome, fc["launch"], w)
            tab = {}
            pred = fit.make(fc, w, meta["weights"], climate)
            for name in NAMES:
                if not np.array_equal(pred[name], data[f"w{w}_{name}"], equal_nan=True):
                    raise ValueError("Recount mismatch")
            for a, b in fit.BANDS:
                ix = np.s_[:, a // w : b // w]
                forecasts = {k: v[ix] for k, v in pred.items()}
                tag = fit.key(a, b)
                tab[tag] = probability(y[ix], forecasts, boot)
                if w == 3:
                    diagnostic[tag] = timing(
                        y[ix], forecasts, previous[:, a // 12 : b // 12], boot
                    )
            table[str(w)] = tab
    return f.record(
        home / "report.json",
        {
            "issue": ISSUE,
            "observations": LABELS,
            "code": f.hash_file(Path(__file__)),
            "dates": dates.tolist(),
            "draws": N,
            "seed": SEED,
            "gauge_stations": int(fc["gauges"].sum()),
            "probability": table,
            "ordering": diagnostic,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    LOG.info("Window check %s", run(**vars(p.parse_args())))
