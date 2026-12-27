"""Test the chance of an echo within 30 km before rendering, on 2025 dates only.

Score 20 and 35 dBZ at the valid hour. A reference network has access only to
the same-issue r29 map and lead. The two forecast networks cannot see that map.
Folds, architecture, seeds, class weights and prior correction are identical.
Each weighted center must have the complete forecast disk and at least 90%
measured coverage. Missing measurements are never converted to dry labels.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import development, ingredients, rain_fields
from scripts.fart_analysis import moist_learn as learn
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.diagnostics import SUBSET

LOG = logging.getLogger(__name__)
XY = np.arange(-10, 11)
DISK = ((XY[:, None] ** 2 + XY**2) <= 100).astype("f")
POINTS = int(DISK.sum())
MODES = ("map", "columns", "moist")
CUTS = (20, 35)
BINS = (0.0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.00001)
PAIRS = ((0, 1), (0, 2), (1, 2), (2, 3), (1, 3))


def sums(x: np.ndarray) -> np.ndarray:
    return cv2.filter2D(x.astype("f"), -1, DISK, borderType=cv2.BORDER_CONSTANT)[
        SUBSET
    ].round()


def event(y: np.ndarray) -> np.ndarray:
    """Count measured cells in the 3 km disk. Do not sample a dry halo."""
    if y.shape != (128, 128) or np.isinf(y).any():
        raise ValueError("Invalid radar scan")
    valid = np.isfinite(y)
    seen = sums(valid)
    wet = sums(np.stack([(y >= k) & valid for k in CUTS], axis=-1))
    keep = (seen >= 0.90 * POINTS) & valid[SUBSET]
    return np.concatenate((wet > 0, keep[..., None]), axis=-1).astype("f")


def features(r: np.ndarray, support: np.ndarray, lead: int) -> tuple:
    """Reference only. This array is never joined to the atmospheric controls."""
    if (
        r.shape != (128, 128)
        or r.shape != support.shape
        or not np.isfinite(r[support]).all()
    ):
        raise ValueError("Invalid map")
    v = np.where(support, r, -32.0).astype("f")
    mask = sums(support) == POINTS
    peak = cv2.dilate(
        v, DISK.astype("u1"), borderType=cv2.BORDER_CONSTANT, borderValue=-32
    )[SUBSET]
    binary = np.stack([v >= k for k in CUTS], axis=-1).astype("f")
    density = sums(binary) / POINTS
    local = cv2.boxFilter(binary, -1, (5, 5), borderType=cv2.BORDER_CONSTANT)[SUBSET]
    z = np.concatenate(
        (
            density,
            np.sqrt(density),
            local,
            peak[..., None] / 35,
            (peak[..., None] >= CUTS),
            v[SUBSET][..., None] / 35,
            np.full((*mask.shape, 1), (lead - 36) / 24, dtype="f"),
        ),
        axis=-1,
    )
    return np.where(mask[..., None], z, 0).astype("f2"), mask


def prepare(root: Path, a: dict) -> np.ndarray:
    folder = ingredients.source(root, 2025)
    if (
        digest(folder / "receipt.json") != learn.BASE
        or digest(ingredients.records(root, 2025) / "labels/receipt.json") != learn.OBS
    ):
        raise ValueError("Outside development dates")
    rec = ingredients.read(folder / "receipt.json")
    labels = {k: event(v) for k, v in development.read(root).items()}
    target = np.zeros_like(a["y"])
    pred = np.zeros((*target.shape[:-1], 11), dtype="f2")
    start = 0
    for i, (k, d) in enumerate(sorted(rec["files"].items())):
        u = rain_fields.read(
            folder / k,
            d,
            rec["manifest"],
            ("base", "support", "coarse", "lead", "valid", "name"),
        )
        end = start + len(u["lead"])
        if not np.all(a["key"][start:end] == k) or any(
            not np.array_equal(a[x][start:end], u[y])
            for x, y in (("lead", "lead"), ("valid", "valid"), ("site", "name"))
        ):
            raise ValueError("Mismatched issues")
        for j, ix in enumerate(range(start, end)):
            z, mask = features(u["base"][j], u["support"][j], int(u["lead"][j]))
            pred[ix] = z
            key = str(u["name"][j]), int(u["valid"][j])
            if key in labels:
                target[ix] = labels[key]
                target[ix, ..., 2] *= mask & u["coarse"][j]
        start = end
        if i % 180 == 0:
            LOG.info("Paired %d of %d maps", start, len(target))
    if start != len(target) or np.any(target[..., 1] > target[..., 0]):
        raise ValueError("Incomplete sample")
    a["y"] = target
    return pred


def frequency(a: dict) -> np.ndarray:
    """Reference forecast of constant event frequency by lead bin from the other dates."""
    y = a["y"]
    out = np.full(y[..., :2].shape, np.nan, dtype="f")
    early = a["lead"] < 36
    for k in range(learn.N_FOLDS):
        train, test = learn.folds(a, k)
        for m in (early, ~early):
            z = y[train[m[train]]]
            w = z[..., 2:]
            total = w.sum(dtype="d")
            if total <= 0:
                raise ValueError("No training centers")
            out[test[m[test]]] = (z[..., :2] * w).sum((0, 1, 2), dtype="d") / total
    if not np.isfinite(out).all():
        raise ValueError("Incomplete prior")
    return out


def reliability(obs: np.ndarray, prob: np.ndarray) -> list:
    if (
        obs.shape != prob.shape
        or not np.isfinite(prob).all()
        or np.min(prob) < 0
        or np.max(prob) > 1
    ):
        raise ValueError("Invalid probabilities")
    counts = np.digitize(prob, BINS) - 1
    table = np.stack(
        [
            np.bincount(counts, weights=w, minlength=len(BINS) - 1)
            for w in (None, prob, obs)
        ],
        axis=-1,
    )
    return [
        [int(n), float(x / n), float(y / n)] if n else [0, None, None]
        for n, x, y in table
    ]


def score(a: dict, p: np.ndarray) -> dict:
    y = a["y"]
    if p.shape != (*y.shape[:-1], 4, 2) or not np.isfinite(p).all():
        raise ValueError("Missing participant")
    w = y[..., 2].astype(bool)
    losses = ((p - y[..., None, :2]) ** 2 * w[..., None, None]).sum((1, 2), dtype="d")
    draws = np.random.default_rng(782).multinomial(24, [1 / 24] * 24, 8000)
    reports = {}
    for name, m in (("F13-35", a["lead"] < 36), ("F36-60", a["lead"] >= 36)):
        weights = m[:, None, None] & w
        counts = weights.sum((1, 2))
        group = np.eye(24)[a["group"][m]].T
        n = group @ counts[m]
        if np.any(n <= 0):
            raise ValueError("Missing dates")
        stats = np.einsum("di,ijk->djk", group, losses[m])
        mean = stats.sum(0) / n.sum()
        samples = np.einsum("rd,djk->rjk", draws, stats) / (draws @ n)[:, None, None]
        methods = ("frequency", *MODES)
        deltas = {}
        for i, j in PAIRS:
            delta = mean[j] - mean[i]
            ci = np.quantile(samples[:, j] - samples[:, i], [0.025, 0.975], axis=0)
            deltas[f"{methods[j]} minus {methods[i]}"] = np.vstack(
                [delta, ci]
            ).T.tolist()
        obs = y[weights][:, :2]
        fc = p[weights]
        reports[name] = {
            "cases": int(np.count_nonzero(counts)),
            "centers": int(n.sum()),
            "observed": obs.mean(0, dtype="d").tolist(),
            "brier": dict(zip(methods, mean.tolist(), strict=True)),
            "mean_probability": dict(
                zip(methods, fc.mean(0, dtype="d").tolist(), strict=True)
            ),
            "change": deltas,
            "reliability": {
                k: [reliability(obs[:, j], fc[:, i, j]) for j in range(2)]
                for i, k in enumerate(methods)
            },
        }
    return reports


def run(root: Path, device: str) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder = root / "moist/nearby"
    folder.mkdir(exist_ok=True)
    a = learn.prepare(root, "plume30")
    a["pin"] = freeze(
        folder / "method.json",
        {
            "input": a["pin"],
            "forecast": "probability at the hour within 30 km, 2025 only",
            "cutoffs": CUTS,
            "radius_cells": 10,
            "min_observed": 0.90,
            "points": POINTS,
            "modes": MODES,
            "code": digest(Path(__file__)),
            "base": digest(Path(learn.__file__)),
            "reliability_bands": BINS,
            "bins": ["count", "mean forecast", "observed frequency"],
            "changes": ["delta Brier score", "lower 95%", "upper 95%"],
            "seeds": learn.SEEDS,
        },
    )
    x = prepare(root, a)
    results = [frequency(a)]
    for mode in MODES:
        pack = a
        if mode == "map":
            pack = {**a, "x": np.zeros_like(a["x"])}
            pack["x"][..., : x.shape[-1]] = x
        results.append(learn.predict(pack, mode, device, folder))
        del pack
    p = np.stack(results, axis=-2)
    path = folder / "predictions.npz"
    if not path.exists():
        with path.with_suffix(".tmp").open("wb") as f:
            np.savez(f, p=p, **{k: v for k, v in a.items() if k not in ("x", "y")})
        path.with_suffix(".tmp").replace(path)
    with np.load(path, allow_pickle=False) as saved:
        if str(saved["pin"]) != a["pin"] or not np.allclose(saved["p"], p, atol=2e-6):
            raise ValueError("Forecast changed")
        p = saved["p"]
    report = score(a, p)
    for k, v in report.items():
        LOG.info("%s %s", k, v["brier"])
    LOG.info(
        "Completed %s",
        freeze(
            folder / "report.json",
            {
                "method": a["pin"],
                "forecast": digest(path),
                "results": report,
                "weights": {w.name: digest(w) for w in folder.glob("*.pt")},
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    args = parser.parse_args()
    run(args.root, args.device)
