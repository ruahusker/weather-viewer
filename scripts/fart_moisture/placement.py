"""Measure echo placement after removing the advantage of a larger wet area.

For each radar volume and each pair of forecasts retain the same number of
strongest echoes. The budget is the smaller of the two forecast areas above
the threshold. The observed values never set the budget. Evaluate separately
from ordinary fixed-threshold forecast skill, including newly initiated echoes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.fart_moisture.metrics import Match, box
from scripts.fart_moisture.surface_scores import records

NAMES = (
    "common_cells",
    "hits_ref",
    "hits_other",
    "cross_ref",
    "cross_other",
    "scale_ref",
    "scale_other",
)


def matched(pair: Match, forecast: np.ndarray) -> np.ndarray:
    """Return pair, threshold and count components for 20 and 35 dBZ."""
    valid = pair.valid
    if (
        forecast.ndim != 3
        or forecast.shape[1:] != valid.shape
        or len(forecast) < 2
        or not np.isfinite(forecast[:, valid]).all()
    ):
        raise ValueError("Invalid placement support")
    keep, divisor, target = pair.boxes[11]
    rows = np.zeros((len(forecast) - 1, 2, len(NAMES)), dtype=np.float64)
    for j, level in enumerate((20.0, 35.0)):
        indices = np.flatnonzero(valid & (forecast[0] >= level))
        if not len(indices):
            continue
        for k, x in enumerate(forecast[1:]):
            other = np.flatnonzero(valid & (x >= level))
            n = min(len(indices), len(other))
            if not n:
                continue
            active = np.zeros((*valid.shape, 2), np.uint8)
            for idx, (loc, field) in enumerate(((indices, forecast[0]), (other, x))):
                if len(loc) > n:
                    tie = (loc.astype(np.uint64) * 2654435761) % 2**32
                    loc = loc[np.lexsort((tie, -field.ravel()[loc]))[:n]]
                active[..., idx].flat[loc] = 1
            y = pair.target[..., j + 1]
            f = box(active, 11)[keep] / divisor
            g = target[:, j + 1, None]
            rows[k, j] = [
                n,
                *active[y].sum(0),
                *(2 * f * g).sum(0, dtype=float),
                *(f * f + g * g).sum(0, dtype=float),
            ]
    return rows


def compute(x: np.ndarray) -> np.ndarray:
    den = x[..., 5:7]
    return np.divide(
        x[..., 3:5], den, out=np.full_like(den, np.nan, dtype=float), where=den > 0
    )


def report(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        methods, leads, valid, values = (
            f["methods"],
            f["leads"],
            f["valid"],
            f["placement"],
        )
    out = {}
    for name, ix in {
        "all": leads > 0,
        "late": leads >= 36,
        "short": leads < 36,
    }.items():
        blocks, draws = records(valid[ix])
        out[name] = section = {}
        for j, level in enumerate((20, 35)):
            section[level] = table = {}
            for k, method in enumerate(methods[1:]):
                support = values[ix, k, j]
                grouped = np.zeros((draws.shape[1], len(NAMES)), float)
                np.add.at(grouped, blocks, support)
                total = grouped.sum(0)
                forecast = compute(total)
                if not np.isfinite(forecast).all():
                    continue
                diff = np.diff(compute(draws @ grouped), axis=1).ravel()
                table[str(method)] = {
                    "pairs": int((support[:, 0] > 0).sum()),
                    "cells": int(total[0]),
                    "hits": total[1:3].astype(int).tolist(),
                    "fss33": forecast.tolist(),
                    "gain": float(forecast[1] - forecast[0]),
                    "interval": np.quantile(diff, [0.025, 0.975]).tolist()
                    if np.isfinite(diff).all()
                    else None,
                }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    path = parser.parse_args().input
    path.with_suffix(".placement.json").write_text(
        json.dumps(report(path), allow_nan=False, indent=1)
    )
