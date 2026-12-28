"""Measure placement at r29a's own coverage, independently of how echoes are drawn.

The equal-area ranking here is diagnostic only. Radar coverage and issued
counts can define a score, never a model feature or operational threshold.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, upstream
from scripts.fart_storm import displacement as d
from scripts.fart_unified import arrays, quality, satellite

LOG = logging.getLogger(__name__)
CONTROLS = {
    "extra": "87e3144565d9bbc345ab5b6b81edccc1bd322635667282a8933934a563149a62",
    "fit": "623d538ac912b630aeb60aa21fdea773e0ce5ca704b51ad0e771ce1a2ba610c5",
}
BANDS = ((13, 23), (24, 35), (36, 47), (48, 60), (13, 35), (36, 60))
MODES = ("per_site", "same_hour")


class Reference:
    def __init__(self, root: Path, group: str) -> None:
        if group not in CONTROLS:
            raise ValueError("No unregistered control")
        self.dir = root / "storm" / group / "control"
        self.meta = archive.read(self.dir / "receipt.json", CONTROLS[group])
        method = archive.read(self.dir / "method.json", self.meta["method"])
        if method["r29a"] != cases.REF or method["plan"] != satellite.PLANS[group]:
            raise ValueError("Wrong reference launch calendar")
        self.info = cases.load(root, group, satellite.PLANS[group])

    def load(self, t: int) -> tuple:
        file = self.dir / f"{t}.npz"
        if digest(file) != self.meta["files"][str(t)]:
            raise ValueError("Changed r29a")
        with np.load(file, allow_pickle=False) as z:
            archive.aligned(z, self.info, t, self.meta["method"])
            site, lead = z["site"], z["lead"]
            return (
                np.repeat(site, 3),
                np.repeat(lead, 3) + np.tile(np.arange(3), len(lead)),
                z["base"].reshape(-1, 128, 128),
                z["dry"].reshape(-1, 128, 128),
            )

    def aligned(self, t: int, sites: np.ndarray, leads: np.ndarray) -> tuple:
        s, h, base, dry = self.load(t)
        if not np.array_equal(s, sites) or not np.array_equal(h, leads):
            raise ValueError("Different baseline and neural cases")
        return base, dry


def enlarge(x: np.ndarray) -> np.ndarray:
    """Bilinear expansion of 4 by 4 block probabilities to the measured 3 km lattice."""
    if x.shape != (32, 32):
        raise ValueError("Invalid grid")
    return cv2.resize(x.astype("f"), (128, 128), interpolation=cv2.INTER_LINEAR)


def ranks(y: np.ndarray, base: np.ndarray, score: np.ndarray, seed: int) -> np.ndarray:
    if len(y) != len(base) or y.ndim != 3 or score.shape[1:] != y.shape:
        raise ValueError("Radar tile layout")
    ok = np.isfinite(y)
    measured = y >= 20
    fields = np.concatenate([base[None], score])
    choice, budget = upstream.rank(fields, ok, seed)
    result = np.zeros((len(MODES), len(fields), len(d.SCORES)), "d")
    for i in range(len(y)):
        if not ok[i].any():
            continue
        reference = d.counts(measured[i], choice[0, 0, i], ok[i])
        result[:, 0] += reference
        for k in range(1, len(fields)):
            for j in range(len(MODES)):
                result[j, k] += d.counts(measured[i], choice[j, k, i], ok[i])
    if not np.all(result[:, :, 2] == budget.sum()):
        raise ValueError("Unequal area")
    return result


def evaluate(job: tuple) -> tuple:
    root, trial, group, pin, t = job
    cv2.setNumThreads(1)
    forecasts = quality.Sealed(root, trial, group, pin)
    sites, h, p, y, _, _ = forecasts.load(t)
    base, _ = Reference(root, group).aligned(t, sites, h)
    result = []
    for lead in sorted(set(h.tolist())):
        ix = np.flatnonzero(h == lead)
        if len(ix) != cases.COUNT:
            raise ValueError("Missing radar roster")
        fields = np.stack(
            [[enlarge(row[k, ..., 1]) for row in p[ix]] for k in range(p.shape[1])]
        )
        result.append(
            (t, int(lead), ranks(y[ix], base[ix], fields, 100 * t + int(lead)))
        )
    return result


def analyze(terms: np.ndarray, ticks: np.ndarray) -> dict:
    n_methods = terms.shape[1]
    total = terms.sum(0)
    if not np.all(total[:, :3] == total[:1, :3]) or total[0, 2] <= 0:
        raise ValueError("Invalid comparison budget")
    sums = quality.boot(ticks // 168, terms[:, :, 4:].reshape(len(ticks), -1)).reshape(
        -1, n_methods, 2
    )
    fss = sums[..., 0] / np.maximum(1.0e-9, sums[..., 1])
    return {
        "cells": int(total[0, 0]),
        "wet": int(total[0, 1]),
        "coverage": int(total[0, 2]),
        "hits": total[:, 3].astype(int).tolist(),
        "fss": fss[0].round(8).tolist(),
        "delta_vs_r29a": quality.summary(fss - fss[:, 0:1]),
    }


def run(root: Path, trial: str, group: str, pin: str, workers: int) -> None:
    fc = quality.Sealed(root, trial, group, pin)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for scores in pool.map(
            evaluate, [(root, trial, group, pin, t) for t in fc.issues]
        ):
            rows.extend(scores)
    t, h, fields = map(np.stack, zip(*rows, strict=True))
    result = {}
    for low, high in BANDS:
        valid = (h >= low) & (h <= high)
        result[f"{low}-{high}"] = {
            name: analyze(fields[valid, j], t[valid]) for j, name in enumerate(MODES)
        }
    report = {
        "arms": ["r29a", *fc.arms],
        "scores": result,
        "prediction": pin,
        "reference": CONTROLS[group],
        "labels": arrays.OUTCOMES[group],
        "draws": quality.DRAWS,
        "source": digest(Path(__file__)),
        "rank": digest(Path(upstream.__file__)),
        "score": digest(Path(d.__file__)),
    }
    LOG.info("F36–60 %s", result["36-60"])
    LOG.info("Placement %s", freeze(fc.dest / "placement.json", report))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("trial")
    p.add_argument("group", choices=tuple(CONTROLS))
    p.add_argument("--pin", required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args.root, args.trial, args.group, args.pin, args.workers)
