"""Test one-hour breaks in the previous FART forecast, on development only.

The local coverage parent is fixed. No radar coverage or future launch is used
to decide when to ease the extra reflectivity after a break in the forecast.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    choices,
    history_maps,
    lagged,
    nearby_flow,
    transport,
    trio_score,
    wind_archive,
    window_maps,
)

LOG = logging.getLogger(__name__)
PARENT = "nearby-count"
START = 36
METHODS = ("half", "static", "wind", "reverse")
WIDTH = 11
PREFIX = "revival-"
INPUTS = {
    "extra": (
        "2f5687e0105dbc9615312fbe2f8f52dfd5b3ff538635d0817185d2935fac20c3",
        "92869f549d12e9dce247d92333de430ea534d16fa4e15b9751743cacb9db9aef",
    ),
    "fit": (
        "6eadba2da53d8fa41176cbf837ede12c7feedc6e7232b47ceb0e05af9692d09f",
        "f3fc2dee59628d5941b5a3aaf6ac426c9093044bbf9955f6647ef6e04b19059f",
    ),
    "triplets": (
        "19b9b6f53fcb5805947a38bc19d89df7352c0c69e951cbe39faecb63d805501f",
        "8e0ae96d80f771f40e19f349163c3f0f255265c5ed1609d6f2d3d6542eaba216",
    ),
}


def eligible(
    old: np.ndarray, b: np.ndarray, m: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    if (
        old.shape != (2, 128, 128)
        or old.dtype != np.uint8
        or np.any((old != lagged.UNKNOWN) != mask[None])
        or mask.shape != (128, 128)
        or mask.dtype != bool
        or np.any((old > 0) & (old < 20))
        or any(
            x.shape != mask.shape or x.dtype != np.float32 or not np.isfinite(x).all()
            for x in (b, m)
        )
    ):
        raise ValueError("Unmatched earlier forecasts")
    return (
        mask
        & (old[0] >= 80)
        & (old[1] == 0)
        & (b < 20)
        & (m < 35)
        & (m > np.maximum(5.0, b))
    )


def release(old: np.ndarray, mask: np.ndarray, v: np.ndarray, m: np.ndarray) -> tuple:
    speed, valid = wind_archive.expand(v, m)
    wet = mask[None] & (old >= 80)
    field = nearby_flow.sums(np.stack((mask, *wet), -1), WIDTH)
    rates = []
    n = WIDTH * WIDTH
    known = mask & (field[..., 0] == n)
    rates.append((field[..., 1] + 2 * field[..., 2]) / (3 * n))
    for backwards in (False, True):
        pos = transport.departure(speed, valid, backwards)
        one, two = [
            cv2.remap(field, z, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            for z in pos
        ]
        known &= (one[..., 0] == n) & (two[..., 0] == n)
        rates.append((two[..., 1] + 2 * one[..., 2]) / (3 * n))
    return known, dict(
        zip(
            METHODS[1:],
            [np.where(known, x, 0.0).astype("f") for x in rates],
            strict=True,
        )
    )


def adjust(base: np.ndarray, current: np.ndarray, rain: np.ndarray) -> np.ndarray:
    if (
        base.shape != current.shape
        or base.shape != rain.shape
        or not np.all((rain >= 0) & (rain <= 1))
        or not np.all((base < 20) & (current > np.maximum(5, base)) & (current < 35))
    ):
        raise ValueError("Invalid recovery or threshold")
    low = np.maximum(base, 5)
    # Interpolate toward existing 5+ dBZ support, preserving all strong cells.
    return current - (0.5 * (1.0 - rain)) * (current - low)


def apply(row: choices.Pair, old: np.ndarray, wind: tuple) -> tuple:
    row.validate(row.m)
    idx, speed, valid = wind
    if (
        not np.array_equal(idx, np.flatnonzero(row.h >= START))
        or speed.shape != (len(idx), 32, 32, 2)
        or valid.shape != speed.shape[:-1]
        or old.shape != (len(row.h), 2, 128, 128)
    ):
        raise ValueError("Misaligned steering and original history")
    output = {k: row.m.copy() for k in METHODS}
    stats = np.zeros((len(METHODS), 6), "d")
    for i, v, ok in zip(idx, speed, valid, strict=True):
        mask = row.mask[i]
        cells = eligible(old[i], row.b[i], row.m[i], mask)
        if not cells.any():
            continue
        known, rates = release(old[i], mask, v, ok)
        base, current = row.b[i, cells], row.m[i, cells]
        for j, key in enumerate(METHODS):
            rain = np.zeros_like(base) if key == "half" else rates[key][cells]
            value = adjust(base, current, rain)
            output[key][i, cells] = value
            stats[j] += [
                len(value),
                known[cells].sum(),
                (current >= 20).sum(),
                (value >= 20).sum(),
                rain.sum(),
                (current - value).sum(),
            ]
    for values in output.values():
        row.validate(values)
        if (
            not np.array_equal(values >= 5, row.m >= 5)
            or not np.array_equal(values[row.h < START], row.m[row.h < START])
            or np.any((values < output["half"]) | (values > row.m))
            or np.any((values < row.b) & (values != row.m))
        ):
            raise ValueError("Protected or previously unmodified location changed")
    return output, stats


def issue(root: Path, g: str) -> None:
    parent, pin = INPUTS[g]
    cv2.setNumThreads(1)
    reader = history_maps.Forecasts(root, g)
    wind = wind_archive.Source(root, g, pin, reader.issues)
    folder = window_maps.folder(root, g, PARENT)
    meta = archive.read(folder / "receipt.json", parent)
    if set(meta["files"]) != set(map(str, reader.issues)):
        raise ValueError("Different parent issues")
    info = {
        "file": digest(Path(__file__)),
        "start": START,
        "parent": parent,
        "older": history_maps.PRIOR[g],
        "velocity": pin,
        "scale": WIDTH,
        "versions": {
            a.__name__: digest(Path(a.__file__))
            for a in (
                history_maps,
                lagged,
                nearby_flow,
                transport,
                trio_score,
                wind_archive,
            )
        },
    }
    writers = {
        k: window_maps.Writer(root, g, PREFIX + k, {**info, "mode": k}, reader.issues)
        for k in METHODS
    }
    totals = np.zeros((len(METHODS), 6), "d")
    for i, t in enumerate(reader.issues, 1):
        row, prev = reader.get(t)
        row.m = trio_score.additional(folder, meta, t, row)
        fields, stats = apply(row, prev, wind.get(row))
        totals += stats
        for k, w in writers.items():
            w.save(row, fields[k])
        if i % 10 == 0 or i == 1:
            LOG.info("Checked %d/%d", i, len(reader.issues))
    result = {
        "method": info,
        "maps": {k: w.finish() for k, w in writers.items()},
        "metrics": ["eligible", "covered", "initial", "remaining", "release", "change"],
        "counts": dict(zip(METHODS, totals.tolist(), strict=True)),
    }
    LOG.info(
        "Revival %s %s",
        g,
        freeze(wind_archive.folder(root, g).parent / "revival.json", result),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=INPUTS)
    args = parser.parse_args()
    issue(args.root, args.group)
