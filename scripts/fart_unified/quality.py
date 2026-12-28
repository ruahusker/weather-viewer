"""Evaluate sealed forecasts at measured pixels, within scenes, and for development."""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import uniform_filter

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm.archive import read
from scripts.fart_unified import arrays, forecast, local, train

LOG = logging.getLogger(__name__)
RANGES = (
    (1, 6),
    (7, 12),
    (7, 18),
    (13, 23),
    (24, 35),
    (36, 47),
    (48, 60),
    (36, 60),
    (1, 60),
)
BINS = [
    0,
    0.01,
    0.02,
    0.04,
    0.06,
    0.08,
    0.10,
    0.125,
    0.15,
    0.175,
    0.20,
    0.225,
    0.25,
    0.30,
    0.35,
    0.40,
    0.50,
    0.60,
    0.75,
    1,
]
DRAWS = 8000
SEED = 346801


class Sealed:
    """Use a single immutable forecast inventory and check label identities at the join."""

    def __init__(self, root: Path, trial: str, group: str, pin: str) -> None:
        if group not in ("development", "extra", "fit"):
            raise ValueError("Development only")
        self.group = group
        self.trial = trial
        self.dest = train.folder(root, trial) / group
        self.rec = read(self.dest / "receipt.json", pin)
        self.info = read(self.dest / "method.json", self.rec["method"])
        if (
            self.info["group"] != group
            or self.info["outputs"] != list(forecast.NAMES)
            or self.info["inputs"] != arrays.INPUTS[group]
        ):
            raise ValueError("Wrong forecast group")
        self.early = self.info["daily_short_only"]
        self.arms = self.info["arms"]
        self.issues = sorted(int(x) for x in self.rec["files"])
        self.folder = root / "unified" / group
        self.labels = arrays.receipt(root, group, "outcomes", arrays.OUTCOMES[group])
        self.kind = "initial" if self.early and group == "development" else "radar"
        self.radars = arrays.receipt(root, group, self.kind, self.info["radar"])
        if self.rec["files"].keys() != self.labels["files"].keys():
            raise ValueError("Forecast and truth mismatch")

    def load(self, t: int) -> tuple:
        file = self.dest / f"{t}.npz"
        if digest(file) != self.rec["files"][str(t)]:
            raise ValueError("Forecast changed")
        with np.load(file, allow_pickle=False) as z:
            if str(z["method"]) != self.rec["method"] or int(z["issue"]) != t:
                raise ValueError("Different forecast clocks")
            keys = z["site"], z["lead"]
            change = z["delta"]
            p = z["p"].astype("f")
            forecast.check(p)
        _, y = arrays.read_file(self.folder / "outcomes", self.labels, t, "y", keys)
        _, radar = arrays.read_file(
            self.folder / self.kind, self.radars, t, "features", keys
        )
        if self.early:
            radar[keys[1] > 12] = 0
        return *keys, p, y, radar, change


def grid_mean(x: np.ndarray) -> np.ndarray:
    return uniform_filter(x.astype("f"), size=(1, 3, 3), mode="constant")


def events(y: np.ndarray, radar: np.ndarray) -> tuple:
    """Counts on 12 km blocks, and forecast-development outcomes on 36 km neighborhoods."""
    cells = arrays.fractions(y).astype("f")
    n = cells.sum(-1)
    k = cells[..., 2:].sum(-1)
    valid = grid_mean(n)
    organized = grid_mean(k) >= valid * 0.1
    ok = valid >= 12
    seen = grid_mean(radar[..., 0])
    active = grid_mean(radar[..., local.CHANNELS.index("echo20")]) >= seen * 0.1
    recorded = ok & (seen >= 0.75)
    weights = np.stack([n, n, n, ok, recorded & ~active, recorded & active], axis=-1)
    counts = np.stack(
        (cells[..., 1:].sum(-1), k, cells[..., 3], organized, organized, organized),
        axis=-1,
    )
    counts[..., 3:] *= weights[..., 3:]
    return weights, counts


def scores(p: np.ndarray, y: np.ndarray, radar: np.ndarray) -> tuple:
    n, k = events(y, radar)
    q = np.moveaxis(p, 1, -1)
    axes = (1, 2)

    def total(v: np.ndarray) -> np.ndarray:
        return v.sum(axes, dtype="d")

    cases = total(n)
    wet = total(k)
    forecasts = total(n[..., None] * q)
    brier = total(n[..., None] * q * q + (1 - 2 * q) * k[..., None])
    # Squared-error decomposition around each scene's forecast / observed fraction.
    # Between scenes, a perfect area forecast alone is sufficient. Within scenes
    # only differences relative to each scene mean contribute.
    obs = wet[..., None] / np.maximum(cases[..., None], 1)
    pred = forecasts / np.maximum(cases[..., None], 1)
    area_error = cases[..., None] * (obs - pred) ** 2
    variance = cases[..., None] * obs * (1 - obs)
    local_gain = variance + area_error - brier
    return cases, wet, forecasts, brier, area_error, variance, local_gain


@lru_cache(maxsize=80)
def resample(n: int) -> np.ndarray:
    return np.random.default_rng(SEED + n).multinomial(n, np.full(n, 1 / n), DRAWS)


def summary(v: np.ndarray) -> list:
    return np.round(
        np.stack([v[0], *np.quantile(v[1:], [0.025, 0.975], axis=0)]), 9
    ).tolist()


def boot(blocks: np.ndarray, v: np.ndarray) -> np.ndarray:
    names, idx = np.unique(blocks, return_inverse=True)
    sums = np.zeros((len(names), v.shape[1]), "d")
    np.add.at(sums, idx, v)
    return np.vstack((sums.sum(0), resample(len(names)) @ sums))


def group_stats(group: str, days: np.ndarray, leads: np.ndarray, table: tuple) -> dict:
    out = {}
    # Daily forecasts of a repeated target stay in the same valid-week block.
    blocks = (days + leads) // 168 if group == "development" else days // 168
    for lo, hi in RANGES:
        selected = (leads >= lo) & (leads <= hi)
        if not selected.any():
            continue
        report = {
            "maps": int(selected.sum()),
            "blocks": len(np.unique(blocks[selected])),
        }
        for j, name in enumerate(forecast.NAMES):
            n, k, p, brier, area, variance, gain = (x[selected, j] for x in table)
            if not n.sum():
                continue
            valid = n > 0
            n, k, p, brier, area, variance, gain = (
                x[valid] for x in (n, k, p, brier, area, variance, gain)
            )
            grouped = boot(blocks[selected][valid], np.column_stack((n, brier)))
            loss = grouped[:, 1:] / grouped[:, :1]
            report[name] = {
                "n": int(n.sum()),
                "hits": int(k.sum()),
                "measured": float(k.sum() / n.sum()),
                "forecast": (p.sum(0) / n.sum()).round(8).tolist(),
                "brier": loss[0].round(9).tolist(),
                "area_mse": (area.sum(0) / n.sum()).round(9).tolist(),
                "local_brier_skill": (gain.sum(0) / max(1.0, float(variance.sum())))
                .round(8)
                .tolist(),
                "delta_vs_first": summary(loss - loss[:, 0:1]),
            }
        out[f"{lo}-{hi}"] = report
    return out


def bins(lead: np.ndarray, values: np.ndarray, y: np.ndarray) -> dict:
    parts = arrays.fractions(y).astype("f")
    z = parts.sum(-1)
    k = parts[..., 2:].sum(-1)
    result = {}
    for lo, hi in ((1, 6), (7, 18), (19, 35), (36, 60)):
        idx = (lead >= lo) & (lead <= hi)
        if not idx.any():
            continue
        n, m = z[idx].ravel(), k[idx].ravel()
        totals = []
        for q in values[idx, ..., 1].transpose(1, 0, 2, 3):
            v = q.ravel()
            label = np.searchsorted(BINS[1:-1], v, side="right")
            totals.append(
                np.stack(
                    [
                        np.bincount(label, weights=w, minlength=len(BINS) - 1)
                        for w in (n, m, n * v)
                    ],
                    -1,
                )
            )
        result[f"{lo}-{hi}"] = np.stack(totals)
    return result


def evaluate(root: Path, trial: str, group: str, pin: str) -> str:
    cv2.setNumThreads(1)
    sealed = Sealed(root, trial, group, pin)
    terms = []
    leads = []
    days = []
    change = []
    histogram = defaultdict(list)
    for t in sealed.issues:
        _, h, p, y, radar, delta = sealed.load(t)
        good = np.isfinite(y).any((1, 2))
        leads.append(h[good])
        days.append(np.full(int(good.sum()), t))
        for key, v in bins(h, p, y).items():
            histogram[key].append(v)
        change.append(delta[good])
        terms.append(scores(p[good], y[good], radar[good]))
    day, lead, diff = map(np.concatenate, (days, leads, change))
    if len(day) != sealed.labels["count"]:
        raise ValueError("Incorrect count of measured scans")
    tab = tuple(np.concatenate(v) for v in zip(*terms, strict=True))
    groups = group_stats(group, day, lead, tab)
    step = {}
    for j in (5, 6, 7, 8, 16, 17, 18, 19, 20, 21):
        d = diff[lead == j]
        if len(d):
            step[str(j)] = {
                "n": len(d),
                "mean": d[..., 0].mean(0).round(7).tolist(),
                "max": d[..., 1].max(0).round(7).tolist(),
            }
    result = {
        "trial": trial,
        "group": group,
        "pin": pin,
        "truth": arrays.OUTCOMES[group],
        "arms": sealed.arms,
        "switch": step,
        "code": digest(Path(__file__)),
        "scores": groups,
        "bins": BINS,
        "histograms": {
            key: np.sum(v, axis=0).round(5).tolist() for key, v in histogram.items()
        },
        "draws": DRAWS,
        "seed": SEED,
    }
    for k in ("1-6", "7-18", "36-60"):
        if k in groups:
            LOG.info("%s F%s %s", group, k, groups[k]["p20"]["brier"])
    return freeze(sealed.dest / "quality.json", result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial")
    parser.add_argument("group", choices=("extra", "fit", "development"))
    parser.add_argument("--pin", required=True)
    a = parser.parse_args()
    LOG.info("%s quality %s", a.group, evaluate(a.root, a.trial, a.group, a.pin))
