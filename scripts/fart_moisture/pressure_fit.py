"""Develop a pressure correction from forecast wind, temperature and gradients.

Each pressure report contributes once in training. Hold 2025 for method
choice and withhold 2026 until the method, constraints and inputs are locked.
No learned forecast errors from a test date enter the predictor.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.archive import catalog
from pipeline.plains.records import coordinates
from scripts.fart_moisture import barometer_samples as archive
from scripts.fart_moisture import pressure_dynamics as dyn
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
CAP = 2.5
RIDGE = (0.02, 0.24, 1.4)
METHODS = ("offset", "point", "wind", "gradient", "coupled")


def basis(x: np.ndarray, names: list[str], mode: str) -> np.ndarray:
    if (
        mode not in METHODS
        or x.shape[-1] != len(names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Unknown forecast features")
    core = names.index("now_curvature")
    if mode == "offset":
        k = 1
    elif mode == "point":
        k = core
    elif mode == "wind":
        k = names.index("init_curvature")
    else:
        k = len(names)
    f = x[..., :k].astype("d")
    if mode == "coupled":
        scale = (x[..., 0:1] - 36.0) / 24.0
        f = np.concatenate((f, f[..., 5:] * scale), axis=-1)
    return f


@dataclass
class Normal:
    n: int
    sx: np.ndarray
    xx: np.ndarray
    sy: float
    xy: np.ndarray

    @classmethod
    def empty(cls, size: int) -> Normal:
        return cls(0, np.zeros(size), np.zeros((size, size)), 0.0, np.zeros(size))

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        if x.shape[:-1] != y.shape or x.shape[-1] != len(self.sx):
            raise ValueError("Mismatched regression features")
        rows = np.isfinite(y)
        a = x[rows].astype("d")
        # Winsorize the very largest pressure errors only in training.
        b = y[rows].astype("d").clip(-18.0, 18.0)
        if not np.isfinite(a).all():
            raise ValueError("Missing station features")
        self.n += len(b)
        self.sx += a.sum(axis=0)
        self.xx += a.T @ a
        self.sy += b.sum()
        self.xy += a.T @ b

    def solve(self, ridge: float) -> np.ndarray:
        if self.n <= len(self.sx) or ridge <= 0:
            raise ValueError("Insufficient data or regularization")
        mu = self.sx / self.n
        y = self.sy / self.n
        cov = self.xx / self.n - np.outer(mu, mu)
        scale = np.sqrt(np.diag(cov).clip(1.0e-8))
        regular = cov / scale[:, None] / scale + np.eye(len(mu)) * ridge
        coefs = np.linalg.solve(regular, (self.xy / self.n - mu * y) / scale) / scale
        return np.r_[y - mu @ coefs, coefs]


def batches(d: archive.Forecast, ops: dyn.Predictors):
    for j in range(0, len(d.valid), dyn.BLOCK):
        s = slice(j, j + dyn.BLOCK)
        x, names = ops.matrix(d.values[s], d.lead[s], d.valid[s])
        yield s, x[:, d.home], names


def fit(root: Path, ops: dyn.Predictors) -> dict:
    start = time.monotonic()
    reg = {}
    for year in range(2020, 2025):
        d = archive.read(root, year)
        y = archive.reports(year, d.valid, d.ids[d.home])[..., 6]
        delta = y - d.values[:, -1, :, 6][:, d.home]
        for s, x, names in batches(d, ops):
            for mode in METHODS:
                m = basis(x, names, mode)
                if mode not in reg:
                    reg[mode] = Normal.empty(m.shape[-1])
                reg[mode].add(m, delta[s])
        LOG.info(
            "through %s: %s reports %.1f s",
            year,
            reg["offset"].n,
            time.monotonic() - start,
        )
    return {
        "n": reg["offset"].n,
        "training": {str(k): v for k, v in archive.TRAINING.items() if k <= 2024},
        "code": {
            p.name: sha(p)
            for p in (Path(__file__), Path(archive.__file__), Path(dyn.__file__))
        },
        "columns": names,
        "models": {
            k: {str(r): a.solve(r).tolist() for r in RIDGE} for k, a in reg.items()
        },
    }


def correction(
    x: np.ndarray, names: list[str], recipe: dict, mode: str, ridge: float
) -> np.ndarray:
    if names != recipe["columns"]:
        raise ValueError("Unexpected predictors")
    beta = np.asarray(recipe["models"][mode][str(ridge)])
    a = basis(x, names, mode)
    y = beta[0] + a @ beta[1:]
    if not np.isfinite(y).all():
        raise ValueError("Invalid pressure estimate")
    return y.clip(-CAP, CAP).astype("f")


def evaluation(root: Path, ops: dyn.Predictors, recipe: dict, dest: Path) -> None:
    d = archive.read(root, 2025)
    pred = d.values[:, -1, :, 6][:, d.home]
    obs = archive.reports(2025, d.valid, d.ids[d.home])[..., 6]
    y = pred - obs
    rows = []
    for s, x, names in batches(d, ops):
        errors = [y[s]]
        labels = ["core"]
        for mode in METHODS:
            for r in RIDGE:
                errors.append(y[s] + correction(x, names, recipe, mode, r))
                labels.append(mode + str(r))
        a = np.stack(errors, axis=-1)
        valid = np.isfinite(a)
        sums = np.stack(
            (
                valid.sum(1),
                np.nansum(a, axis=1, dtype=float),
                np.nansum(abs(a), axis=1, dtype=float),
                np.nansum(a**2, axis=1, dtype=float),
            ),
            axis=-1,
        )
        rows.append(sums)
    with dest.with_suffix(".part").open("wb") as out:
        np.savez(
            out,
            names=labels,
            lead=d.lead,
            valid=d.valid,
            issue=d.issue,
            observed=archive.TRAINING[2025],
            stats=np.concatenate(rows),
            fit=json.dumps(recipe, allow_nan=False),
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("Saved %s %s", dest, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    if args.dest.exists():
        raise FileExistsError(args.dest)
    ids, _ = archive.history.stations()
    ops = dyn.Predictors(coordinates(catalog()["surface"])[ids])
    recipe = fit(args.root, ops)
    evaluation(args.root, ops, recipe, args.dest)
