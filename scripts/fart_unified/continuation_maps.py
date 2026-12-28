"""Test whether conditional survival can protect prior rain while retaining new echoes.

Infer using only the issued maps and optional physics from the same launch.
Never select a cell by a radar observation, scored coverage or probability at
a later hour. Preserve the visible footprint and all strong intensities.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit

from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import render
from scripts.fart_unified import (
    arrays,
    choices,
    formation_fit,
    history_maps,
    lagged,
    opportunities,
    overlap,
    patch_store,
    protect,
    timing_paths,
    window_maps,
)
from scripts.fart_unified import continuation as net
from scripts.fart_unified import continuation_fit as fit

LOG = logging.getLogger(__name__)
FIXED = {"half": 0.5, "tenth": 0.1}
ECHO = (*FIXED, "area", "area-rotated")
PREFIX = "stay-"


def confidence(
    h: int,
    old: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    mask: np.ndarray,
    fitted: dict,
    arms: tuple,
    weather: tuple | None = None,
) -> dict:
    """Compare estimated survival with the training frequency for that lag."""
    if (
        old.shape != (2, 128, 128)
        or old.dtype != np.uint8
        or mask.shape != b.shape
        or b.shape != c.shape
        or b.shape != (128, 128)
        or mask.dtype != bool
        or not 16 <= h <= 60
        or not arms
        or len(arms) != len(set(arms))
        or not set(arms) <= set(ECHO + net.EXTENDED)
        or (weather is None and any(k in net.EXTENDED for k in arms))
    ):
        raise ValueError("Expected two prior forecasts and a long lead")
    known = mask & (old != lagged.UNKNOWN).all(0)
    exposed = render.smooth((old.max(0).astype("f") - 20) / 60) * known
    cond = [k for k in arms if k not in FIXED]
    strength = {k: np.zeros(b.size, "f") for k in cond}
    den = np.zeros(b.size, "f")
    for lag, weight in ((1, 2), (2, 1)):
        if not cond:
            break
        point = net.features(h, lag, old[-lag:], b, c, mask, weather)
        if not len(point.cells):
            continue
        den[point.cells] += weight
        for arm in cond:
            prior = fitted[str(lag)][arm.removesuffix("-rotated")]["rate"]
            if not 0 < prior < 1:
                raise ValueError("Unknown training frequency")
            d = overlap.odds(net.probability(point, fitted, arm)) - np.log(
                prior / (1 - prior)
            )
            strength[arm][point.cells] += weight * d
    answer = {}
    direction = np.tanh((c - b) / 2.5)
    for arm in arms:
        if arm in FIXED:
            take = FIXED[arm]
        else:
            delta = (strength[arm] / np.maximum(den, 1)).reshape(b.shape)
            if arm in net.EXTENDED:
                available = weather[1].repeat(4, 0).repeat(4, 1)
                delta = np.where(available, delta, 0)
            take = expit(direction * delta)
        answer[arm] = np.where(known, (1 - take) * exposed, 0).astype("f")
    return answer


def blend(b: np.ndarray, c: np.ndarray, w: np.ndarray) -> np.ndarray:
    """w is the share of r29a to use in areas with a previous forecast echo."""
    use = (c >= 5) & (c < 35)
    base = np.where(use, b.clip(min=5), c)
    x = protect.mix(c, base, w)
    if not np.array_equal(x >= 5, c >= 5) or not np.array_equal(x[~use], c[~use]):
        raise ValueError("Footprint or intensity changed")
    return x


def forecasts(
    x: choices.Pair,
    old: np.ndarray,
    fitted: dict,
    arms: tuple,
    weather: tuple | None = None,
) -> dict:
    if (
        old.shape != (len(x.h), 2, 128, 128)
        or old.dtype != np.uint8
        or x.t in fitted["issues"]
        or np.any((x.h < 13) | (x.h > 60))
    ):
        raise ValueError("Invalid antecedent or self-prediction")
    x.validate(x.m)
    out = {k: x.m.copy() for k in arms}
    for j, h in enumerate(x.h):
        if h <= 15:
            continue
        b, c = x.b[j], x.m[j]
        if not np.any(x.mask[j] & (b != c) & (c >= 5) & (c < 35)):
            continue
        inputs = None if weather is None else (weather[0][j], weather[1][j])
        wt = confidence(int(h), old[j], b, c, x.mask[j], fitted, arms, inputs)
        for k, v in wt.items():
            out[k][j] = blend(b, c, v)
    for m in out.values():
        x.validate(m)
    return out


def run(root: Path, group: str, pin: str, pool: str | None) -> None:
    if group not in history_maps.PRIOR or (pool and group == "triplets"):
        raise ValueError("Wrong calendar")
    cv2.setNumThreads(1)
    models = fit.read(root, bool(pool), pin)
    native = patch_store.Source(root, group, pool) if pool else None
    arms = net.EXTENDED if native else ECHO
    source = history_maps.Forecasts(root, group)
    targets = {}
    for k in arms:
        recipe = {
            "arm": k,
            "fit": pin,
            "center": timing_paths.CENTER[group],
            "prior": history_maps.PRIOR[group],
            "pool": pool,
            "code": digest(Path(__file__)),
            "sources": {
                m.__name__: digest(Path(m.__file__))
                for m in (
                    fit,
                    net,
                    history_maps,
                    lagged,
                    opportunities,
                    overlap,
                    protect,
                    render,
                )
            },
        }
        targets[k] = window_maps.Writer(root, group, PREFIX + k, recipe, source.issues)
    for j, t in enumerate(source.issues, 1):
        row, prior = source.get(t)
        expected = 2024 if group == fit.GROUP else 2025
        if arrays.training_split(t, row.h) != expected:
            raise ValueError("Wrong forecast year")
        key = str(formation_fit.split(t)) if group == fit.GROUP else "-1"
        if len(models[key]["issues"]) != (9 if group == fit.GROUP else 12):
            raise ValueError("Incomplete training")
        inputs = opportunities.signals(native.read(t, row.s, row.h)) if native else None
        maps = forecasts(row, prior, models[key], arms, inputs)
        for k, writer in targets.items():
            writer.save(row, maps[k])
        if j == 1 or j % 20 == 0:
            LOG.info("Issued %d/%d", j, len(source.issues))
    for writer in targets.values():
        writer.finish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=history_maps.PRIOR)
    parser.add_argument("fit")
    parser.add_argument("--pool")
    a = parser.parse_args()
    run(a.root, a.group, a.fit, a.pool)
