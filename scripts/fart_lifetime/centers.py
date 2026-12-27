"""Reproduce the hybrid reference curves with 2025 development forecasts.

Read only the frozen training/development outputs. Radar coverage selects
usable blocks. The curves summarize predicted probabilities, without a fit
to measured echo frequency. The forecast path uses only fixed numbers.
"""

from __future__ import annotations

import argparse
import logging
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from scripts.fart_lifetime import (
    inventory,
    labels,
    lifecycle,
    long_fit,
    predict,
    train,
    weather,
)
from scripts.fart_moisture import storm_fit

LOG = logging.getLogger(__name__)
LIMITS = (0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.40, 1.0)
BATCH = 65536


def curves(area: np.ndarray, vectors: np.ndarray, lead: np.ndarray) -> list:
    if (
        area.shape != lead.shape
        or area.ndim != 1
        or vectors.shape != (len(area), 8)
        or any(
            not np.isfinite(v).all() or v.min() < 0 or v.max() > 1
            for v in (area, vectors)
        )
    ):
        raise ValueError("Misaligned or invalid forecasts")
    v = vectors.T
    signals = np.stack(
        [
            area,
            0.55 * v[2] + 0.45 * v[5],
            0.55 * v[3] + 0.45 * v[6],
            0.28 * v[4] + 0.72 * v[7],
        ],
        axis=1,
    )
    result = []
    for i, (a, b) in enumerate(pairwise(LIMITS)):
        ok = (
            (lead >= 36)
            & (area >= a)
            & (area <= b if i == len(LIMITS) - 2 else area < b)
        )
        if ok.sum() < 100:
            raise ValueError("Insufficient development support")
        means = signals[ok].mean(axis=0, dtype=np.float64)
        # The original inspection output was displayed to four decimals.
        grid = [round(float(means[0]), 3)] + [
            float(
                Decimal(f"{x:.4f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
            )
            for x in means[1:]
        ]
        result.append({"cells": int(ok.sum()), "center": grid, "means": means.tolist()})
    return result


@torch.inference_mode()
def check(root: Path, seal: str, out: Path) -> None:
    raw, _, index, dates, leads = long_fit.read(root / "physical", "dev", long_fit.DEV)
    table = labels.read(root / "fit/data", train.SEAL)
    mask = (table["counts"][..., 0, :, :].sum(axis=(-2, -1)) >= 20) & table["support"]
    if not (
        np.array_equal(np.nonzero(mask)[0], index)
        and np.array_equal(table["valid"], dates)
        and np.array_equal(table["lead"], leads)
    ):
        raise ValueError("Inconsistent 2025 archives")
    hours = dates[index]
    x = table["raw"][mask]
    model = lifecycle.Learner.open(root, "hybrid", True, seal)
    if not isinstance(model.extra, lifecycle.Hybrid) or not isinstance(
        model.field, predict.Model
    ):
        raise TypeError("Unexpected weights")
    p = np.empty((len(index), 8), "f")
    group = storm_fit.group(hours)
    for k in range(storm_fit.K):
        hold = np.flatnonzero(group == k)
        for i in range(0, len(hold), BATCH):
            take = hold[i : i + BATCH]
            p[take] = model.field.points(x[take], hours[take], k)
    area = 0.75 * x[:, 0].astype("f") + 0.25 * p[:, 1]
    values = np.concatenate(
        [
            model.extra(torch.from_numpy(raw[i : i + BATCH]))[0].sigmoid().numpy()
            for i in range(0, len(index), BATCH)
        ]
    )
    data = curves(area, values, leads[index])
    weather.keyfile(
        out,
        {
            "development": long_fit.DEV,
            "field": inventory.FIELD,
            "training": seal,
            "curves": data,
        },
    )
    LOG.info(
        "Area, onset, intensification, persistence %s", [row["center"] for row in data]
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seal")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.root, args.seal, args.out)
