"""Check whether hourly FART precipitation guidance can locate a wet window.

Freeze interpolation on 2025. The 2026 issue clocks and FART outputs are
available here, but no 2026 verification reports are read by the fit.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import extract as ex
from scripts.fart_windows import gauges as g

CLIMATE = "901f024aa6c22be8c393dadaea9b683f0c50ab7b4a3a69bcc4ec85e15618d134"
EARLY = "dcb3d1b9618c45a6049141e41d68799cee3cb910223f5c6e62d23b1cc8bbb2b1"
PARTS = ((0, 12), (12, 36), (36, 60))
BANDS = (*PARTS, (12, 60))
LOG = logging.getLogger(__name__)


def verified(root: Path, year: int, pin: str, fc: dict) -> np.ndarray:
    folder = ex.home(root) / str(year)
    meta = f.check(folder / "labels.json", pin)
    if (
        meta["year"] != year
        or meta["forecast"] != g.LABEL_PINS[year]
        or meta["code"] != f.hash_file(Path(g.__file__))
        or meta["file"] != f.hash_file(folder / "labels.npz")
        or (year == 2025 and pin != EARLY)
    ):
        raise ValueError("Labels changed")
    with np.load(folder / "labels.npz", allow_pickle=False) as z:
        if any(
            not np.array_equal(z[k], fc[n])
            for k, n in (("issue", "issues"), ("ids", "ids"))
        ):
            raise ValueError("Incorrect gauge join")
        y = z["y"]
    if (
        y.shape != fc["prob"].shape
        or y.shape[1] != 60
        or np.isinf(y).any()
        or (np.isfinite(y) & (y != 0) & (y != 1)).any()
    ):
        raise ValueError("Unexpected target")
    return y


def history(root: Path, fc: dict) -> np.ndarray:
    h = ex.home(root)
    meta = f.check(h / "climate.json", CLIMATE)
    if (
        meta["code"] != f.hash_file(Path(g.__file__))
        or meta["through"] >= 2025
        or meta["file"] != f.hash_file(h / "climate.npz")
    ):
        raise ValueError("Unrecognized baseline")
    with np.load(h / "climate.npz", allow_pickle=False) as z:
        if not np.array_equal(z["ids"], fc["ids"]) or not np.array_equal(
            z["widths"], g.WIDTHS
        ):
            raise ValueError("Inconsistent history")
        expected = np.stack([g.frequency(a) for a in z["counts"]])
        if not np.array_equal(expected, z["rate"]):
            raise ValueError("Invalid rate")
        return expected


def group(x: np.ndarray, w: int) -> np.ndarray:
    if x.ndim != 3 or x.shape[1] != 60 or w not in g.WIDTHS:
        raise ValueError("Bad window")
    return x.reshape(len(x), 60 // w, w, x.shape[-1])


def closes(initial: np.ndarray, width: int) -> np.ndarray:
    if width not in g.WIDTHS or initial.ndim != 1:
        raise ValueError("Unknown endpoints")
    return initial[:, None] + np.arange(width, 61, width)


def endpoints(pop: np.ndarray, width: int) -> tuple:
    if not np.isfinite(pop).all() or (pop < 0).any() or (pop > 1).any():
        raise ValueError("Unexpected hourly probabilities")
    a = group(pop.astype("d"), width)
    low = a.max(axis=2)
    independent = np.maximum(1 - np.prod(1 - a, axis=2), low)
    return low, independent


def evaluate_target(y: np.ndarray, latest: np.ndarray, w: int) -> np.ndarray:
    """NaN if ANY observation in the window or the persistence check is missing."""
    z = group(y, w)
    if latest.shape != (z.shape[0], z.shape[-1]) or np.isinf(latest).any():
        raise ValueError("Missing launch array")
    return np.where(np.isfinite(latest[:, None]), np.max(z, axis=2), np.nan)


def fit_weight(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    if (
        not lo.shape == hi.shape == y.shape
        or np.any(hi < lo)
        or not np.isfinite(lo + hi).all()
        or np.isinf(y).any()
    ):
        raise ValueError("Invalid weight inputs")
    ok = np.isfinite(y)
    if not ok.any():
        raise ValueError("No reports")
    slope = hi[ok] - lo[ok]
    denom = np.sum(slope**2)
    w = (
        0.0
        if denom == 0
        else np.clip(np.sum(slope * (y[ok] - lo[ok])) / denom, 0.0, 1.0)
    )
    return {"weight": float(w), "n": int(ok.sum()), "events": int(y[ok].sum())}


def key(lo: int, hi: int) -> str:
    return f"{lo + 1}-{hi}"


def fit(fc: dict, y: np.ndarray) -> dict:
    fit = {}
    for width in (3, 12):
        truth = evaluate_target(y, fc["launch"], width)
        low, high = endpoints(fc["prob"], width)
        values = {}
        for a, b in PARTS:
            ix = np.s_[:, a // width : b // width]
            values[key(a, b)] = fit_weight(truth[ix], low[ix], high[ix])
        fit[str(width)] = values
    return fit


def make(fc: dict, width: int, coef: dict, clim: np.ndarray) -> dict:
    """Construct window forecasts using only launch observations and prior data."""
    times = closes(fc["issues"], width)
    loc = clim[g.WIDTHS.index(width)][g.buckets(times)]
    initial = g.wet(fc["launch"])
    hold = np.broadcast_to(initial[:, None], loc.shape)
    low, high = endpoints(fc["prob"], width)
    if width == 1:
        p = low
    elif width == 6:
        p = fc["six"][:, ::6].astype("d")
        if (
            p.shape != low.shape
            or (p < low - 1e-6).any()
            or np.any(p > group(fc["prob"], width).sum(2) + 1.0e-6)
        ):
            raise ValueError("Implausible 6-hour forecast")
    else:
        p = np.full_like(low, np.nan)
        for a, b in PARTS:
            w = coef[str(width)][key(a, b)]["weight"]
            j = np.s_[:, a // width : b // width]
            p[j] = low[j] + w * (high[j] - low[j])
    if (
        not np.isfinite(loc + p).all()
        or p.shape != loc.shape
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Invalid window probabilities")
    return {
        "forecast": p,
        "climate": loc,
        "hold": hold,
        "max": low,
        "independent": high,
    }


def run(root: Path) -> str:
    dev = g.forecasts(root, 2025)
    outcome = verified(root, 2025, EARLY, dev)
    coeff = fit(dev, outcome)
    fc = g.forecasts(root, 2026)
    if (
        dev["issues"].max() + 60 >= fc["issues"].min()
        or np.min(np.diff(fc["issues"])) <= 60
    ):
        raise ValueError("Target period overlap")
    climate = history(root, fc)
    lookup = {}
    for w in g.WIDTHS:
        v = make(fc, w, coeff, climate)
        lookup.update({f"w{w}_{k}": a for k, a in v.items()})
    home = ex.home(root)
    sig = f.arrays(
        home / "issued.npz", {"ids": fc["ids"], "issues": fc["issues"], **lookup}
    )
    return f.record(
        home / "issued.json",
        {
            "development": EARLY,
            "forecasts": {str(k): v for k, v in g.LABEL_PINS.items()},
            "base": CLIMATE,
            "weights": coeff,
            "forecast": sig,
            "code": f.hash_file(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    LOG.info("Forecast bands %s", run(**vars(parser.parse_args())))
