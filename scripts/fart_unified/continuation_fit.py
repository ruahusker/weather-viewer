"""Fit and seal the conditional survival control on 2024 r29a hits only."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime import scoring
from scripts.fart_storm import archive
from scripts.fart_unified import (
    arrays,
    formation_fit,
    lagged,
    opportunities,
    patch_store,
    timing_paths,
    timing_skill,
    timing_stability,
    window_maps,
)
from scripts.fart_unified import continuation as net

LOG = logging.getLogger(__name__)
RIDGE = 0.02
GROUP = "extra"


@dataclass
class Example:
    issue: int
    end: int
    point: net.Points
    prior_hit: np.ndarray
    common: np.ndarray
    target: np.ndarray
    base: np.ndarray
    gentle: np.ndarray
    gap: np.ndarray


def example(
    issue: int,
    end: int,
    row: net.Points,
    old: np.ndarray,
    obs: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    proposed: np.ndarray,
    middle: np.ndarray | None,
) -> Example:
    if (
        any(z.shape != (128, 128) for z in (old, obs, b, c, proposed))
        or ((middle is None) != (row.lag == 1))
        or np.isinf(old).any()
        or np.isinf(obs).any()
    ):
        raise ValueError("Unmatched transition target")
    idx = row.cells
    take = (old.ravel()[idx] >= 20) & np.isfinite(obs.ravel()[idx])
    return Example(
        issue,
        end,
        row,
        take,
        take & (proposed.ravel()[idx] >= 20),
        obs.ravel()[idx] >= 20,
        b.ravel()[idx],
        c.ravel()[idx],
        np.zeros(len(idx), bool) if middle is None else (middle.ravel()[idx] < 20),
    )


def examples(root: Path, group: str, pool: str | None) -> Iterator[Example]:
    if group not in timing_paths.CENTER or (pool and group == "triplets"):
        raise ValueError("Unknown forecasts")
    forecasts = window_maps.folder(root, group, "centered")
    meta = archive.read(forecasts / "receipt.json", timing_paths.CENTER[group])
    rows, _ = timing_skill.read(root, group)
    physical = patch_store.Source(root, group, pool) if pool else None
    for t, h, y, b, c in rows:
        if (
            arrays.training_split(t, h) != (2024 if group == GROUP else 2025)
            or len(h) % 3
            or not (np.diff(h.reshape(-1, 3), axis=1) == 1).all()
        ):
            raise ValueError("Incomplete time sequence")
        path = forecasts / f"{t}.npz"
        if digest(path) != meta["files"][str(t)]:
            raise ValueError("Forecast changed")
        with np.load(path, allow_pickle=False) as f:
            sites, mask = f["site"], f["mask"]
            if (
                not np.array_equal(h, f["lead"])
                or not (sites.reshape(-1, 3) == sites[::3, None]).all()
                or mask.shape != (len(h) // 3, 128, 128)
                or mask.dtype != bool
            ):
                raise ValueError("Mismatched forecast geography")
        z, v = (
            opportunities.signals(physical.read(t, sites, h))
            if physical
            else (None, None)
        )
        previous = lagged.encode(b, mask.repeat(3, 0))
        for k, j in enumerate(range(0, len(h), 3)):
            for left, right in scoring.SPANS:
                a, d = j + left, j + right
                weather = (z[d], v[d]) if physical else None
                row = net.features(
                    int(h[d]), d - a, previous[a:d], b[d], c[d], mask[k], weather
                )
                yield example(
                    t,
                    t + int(h[j + 2]),
                    row,
                    y[a],
                    y[d],
                    b[d],
                    c[d],
                    c[a],
                    c[a + 1] if d - a == 2 else None,
                )


def solve(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """Regularize normalized predictors, leaving the intercept unpenalized."""
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or w.shape != y.shape
        or not np.isfinite(x).all()
        or not np.isfinite(w).all()
        or not (w > 0).all()
        or y.dtype != bool
        or not (y.any() and not y.all())
    ):
        raise ValueError("Insufficient training support")
    x = x.astype("d")
    w = w.astype("d") / w.sum(dtype="d")
    z = y.astype("d")
    mu = w @ x
    sigma = np.sqrt(w @ (x - mu) ** 2).clip(min=0.05)
    q = np.column_stack([np.ones(len(y)), np.clip((x - mu) / sigma, -4, 4)])
    center = float(w @ z)
    start = np.zeros(q.shape[1])
    start[0] = np.log(center / (1 - center))

    def objective(beta: np.ndarray) -> tuple:
        a = q @ beta
        reg = beta.copy()
        reg[0] = 0
        loss = w @ (np.logaddexp(0, a) - z * a) + (RIDGE / 2) * (reg @ reg)
        grad = (w * (expit(a) - z)) @ q + RIDGE * reg
        return loss, grad

    opt = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-12, "gtol": 1e-7},
    )
    if not opt.success or not np.isfinite(opt.x).all() or np.max(abs(opt.jac)) > 1e-5:
        raise ValueError("Fit failed")
    return {
        "beta": opt.x.tolist(),
        "mean": mu.tolist(),
        "scale": sigma.tolist(),
        "n": len(y),
        "rate": center,
        "loss": float(opt.fun),
    }


def train(data: list[Example], extended: bool) -> dict:
    """Each prediction uses cases from other months, or all starts for 2025."""
    arms = net.FIT + (net.NATIVE if extended else ())
    folds = {a.issue: formation_fit.split(a.issue) for a in data}
    result = {
        str(k): {"issues": sorted(t for t, g in folds.items() if g != k)}
        for k in (-1, *range(formation_fit.FOLDS))
    }
    for lag in (1, 2):
        items = [a for a in data if a.point.lag == lag and a.prior_hit.any()]
        count = np.array([a.prior_hit.sum() for a in items])
        if not len(items):
            raise ValueError("Both horizons are required")
        w = np.repeat(1 / np.sqrt(count), count)
        group = np.repeat([folds[a.issue] for a in items], count)
        y = np.concatenate([a.target[a.prior_hit] for a in items])
        for k, fold in result.items():
            fold[str(lag)] = {}
        for arm in arms:
            x = np.concatenate([a.point.x(arm)[a.prior_hit] for a in items])
            for k, fold in result.items():
                use = group != int(k)
                fold[str(lag)][arm] = solve(x[use], y[use], w[use])
    return result


def folder(root: Path, extended: bool) -> Path:
    return (
        root
        / "unified"
        / "models"
        / "continuation"
        / ("native" if extended else "echo")
    )


def policy(pool: str | None) -> dict:
    return {
        "source": digest(Path(__file__)),
        "maps": timing_paths.CENTER[GROUP],
        "labels": arrays.OUTCOMES[GROUP],
        "reference": timing_stability.BASELINE[GROUP],
        "pool": pool,
        "penalty": RIDGE,
        "modules": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                net,
                formation_fit,
                lagged,
                opportunities,
                patch_store,
                timing_paths,
                timing_skill,
            )
        },
    }


def read(root: Path, extended: bool, pin: str) -> dict:
    rec = archive.read(folder(root, extended) / "fit.json", pin)
    pool = rec["method"]["pool"]
    if bool(pool) != extended or rec["method"] != policy(pool):
        raise ValueError("Changed survival model")
    return rec["models"]


def run(root: Path, pool: str | None) -> None:
    cv2.setNumThreads(1)
    data = list(examples(root, GROUP, pool))
    if len(data) != 1344 * 3 or len({a.issue for a in data}) != 12:
        raise ValueError("Need all 2024 cases")
    fits = train(data, bool(pool))
    out = folder(root, bool(pool))
    out.mkdir(exist_ok=True, parents=True)
    key = freeze(out / "fit.json", {"method": policy(pool), "models": fits})
    LOG.info("Confirmed survival %s", key)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pool")
    a = p.parse_args()
    run(a.root, a.pool)
