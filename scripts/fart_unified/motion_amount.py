"""Reconcile increases and decreases with earlier simulated 20 dBZ states.

Use the original r29a prior trajectory throughout. No verifying labels,
masks, or future issue can be read to construct a forecast.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    choices,
    detail_model,
    history_maps,
    lagged,
    motion_features,
    motion_maps,
    motion_net,
    motion_score,
    revival,
    trio_score,
    wind_archive,
    window_maps,
)
from scripts.fart_unified import motion_calibrate as cal

LOG = logging.getLogger(__name__)
METHODS = ("constant", "wind", "still", "reverse", "raw")
PREFIX = "survival-"
STATS = ("changed", "cross_up", "cross_down", "left_increases", "left_decreases")


def survival(z: np.ndarray, code: np.ndarray, settings: dict) -> dict:
    """Average just the lags with a forecast wet cell. Index 1 is t−1."""
    if (
        code.dtype != np.int8
        or np.any((code < 1) | (code > 3))
        or code.ndim != 1
        or z.shape != (len(motion_score.METHODS), len(motion_net.LABELS), len(code))
        or not np.all((z >= 0) & (z <= 1))
    ):
        raise ValueError("Require forecast rain at one or both prior hours")
    out = {"constant": np.full(len(code), 0.5, "f")}
    for key in METHODS[1:]:
        arm = "wind" if key == "raw" else key
        x = z[motion_score.METHODS.index(arm)]
        weights = []
        for d in cal.DELAYS:
            y = x[d] if key == "raw" else cal.adjust(x[d], settings[arm][d - 1])
            weights.append(y)
        a, b = weights
        out[key] = np.where(code == 1, a, np.where(code == 2, b, (a + b) * 0.5))
    return out


def adjust(base: np.ndarray, current: np.ndarray, p: np.ndarray) -> np.ndarray:
    """A convex move from the original toward the count forecast in dBZ."""
    if (
        base.shape != current.shape
        or p.shape != current.shape
        or base.dtype != np.float32
        or current.dtype != np.float32
        or not np.all((p >= 0) & (p <= 1))
        or not np.isfinite(base).all()
        or not np.all((current >= 5) & (current < 35) & (base < 35))
    ):
        raise ValueError("Unmatched or protected forecast cell")
    lo = np.maximum(base, 5.0)
    weight = np.where(current >= lo, p, 1 - p)
    mixed = (lo + weight * (current - lo)).astype("f")
    return np.clip(mixed, np.minimum(lo, current), np.maximum(lo, current))


def choose(code: np.ndarray, b: np.ndarray, m: np.ndarray) -> np.ndarray:
    if b.shape != m.shape or b.shape != code.shape or np.any((code < -1) | (code > 3)):
        raise ValueError("Unknown history")
    return (code > 0) & (m >= 5) & (m < 35) & (b < 35) & (np.maximum(b, 5) != m)


def fields(
    row: choices.Pair, prior: np.ndarray, speed: tuple, nets: dict, settings: dict
) -> tuple:
    row.validate(row.m)
    ids, v, ok = speed
    if (
        not np.array_equal(ids, np.flatnonzero(row.h >= revival.START))
        or v.shape != (len(ids), 32, 32, 2)
        or ok.shape != v.shape[:-1]
        or prior.shape != (len(row.h), 2, 128, 128)
    ):
        raise ValueError("Different trajectory")
    out = {k: row.m.copy() for k in METHODS}
    stats = np.zeros((len(METHODS), 3, len(STATS)), "i8")
    if not len(ids):
        return out, stats
    x = np.concatenate(
        (prior[ids], lagged.encode(row.b[ids], row.mask[ids])[:, None]), 1
    )
    selected = []
    cells = {}
    for j, i in enumerate(ids):
        code = motion_maps.groups(x[j], row.mask[i])
        use = choose(code, row.b[i], row.m[i])
        if use.any():
            cells[int(i)] = use, code[use]
            selected.append(j)
    size = motion_score.BATCH
    for start in range(0, len(selected), size):
        pos = np.asarray(selected[start : start + size], int)
        idx = ids[pos]
        old = x[pos]
        clock = detail_model.clock(np.full(len(pos), row.t, "i8"), row.h[idx])
        forward = motion_features.pack(old, v[pos], ok[pos])
        reverse = motion_features.pack(old, v[pos], ok[pos], True)
        zz = motion_score.forecast(nets, old, forward, reverse, clock, "cpu")
        for i, z in zip(idx, zz, strict=True):
            use, c = cells[int(i)]
            prob = survival(z[:, :, use], c, settings)
            base, main = row.b[i, use], row.m[i, use]
            for j, key in enumerate(METHODS):
                adjusted = adjust(base, main, prob[key])
                out[key][i, use] = adjusted
                for k in (1, 2, 3):
                    hit = c == k
                    stats[j, k - 1] += np.sum(
                        [
                            hit & p
                            for p in (
                                adjusted != main,
                                (adjusted >= 20) & (main < 20),
                                (adjusted < 20) & (main >= 20),
                                (adjusted >= 20) & (base < 20),
                                (adjusted < 20) & (base >= 20),
                            )
                        ],
                        axis=1,
                    )
    for values in out.values():
        row.validate(values)
        if not np.array_equal(values >= 5, row.m >= 5) or not np.array_equal(
            values[row.h < revival.START], row.m[row.h < revival.START]
        ):
            raise ValueError("Early or visible footprint changed")
    return out, stats


def issue(root: Path, g: str, pin: str, check: str, scaling: str) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    nets = motion_maps.restore(root, pin, check)
    settings = cal.read(root, pin, check, scaling)
    parent, steering = revival.INPUTS[g]
    reader = history_maps.Forecasts(root, g)
    wind = wind_archive.Source(root, g, steering, reader.issues)
    folder = window_maps.folder(root, g, revival.PARENT)
    meta = archive.read(folder / "receipt.json", parent)
    if sorted(map(int, meta["files"])) != reader.issues:
        raise ValueError("Unmatched count parent")
    info = {
        "code": digest(Path(__file__)),
        "trained": pin,
        "check": check,
        "calibration": scaling,
        "runtime": str(torch.__version__),
        "first": revival.START,
        "velocity": steering,
        "older": history_maps.PRIOR[g],
        "parent": parent,
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in [
                cal,
                detail_model,
                motion_net,
                motion_maps,
                motion_score,
                motion_features,
                history_maps,
                revival,
                trio_score,
                lagged,
                wind_archive,
                window_maps,
            ]
        },
    }
    writers = {
        k: window_maps.Writer(root, g, PREFIX + k, {**info, "mode": k}, reader.issues)
        for k in METHODS
    }
    counts = np.zeros((len(METHODS), 3, len(STATS)), "i8")
    for j, t in enumerate(reader.issues, 1):
        row, prior = reader.get(t)
        row.m = trio_score.additional(folder, meta, t, row)
        changed, n = fields(row, prior, wind.get(row), nets, settings)
        counts += n
        for k, w in writers.items():
            w.save(row, changed[k])
        if j == 1 or j % 30 == 0:
            LOG.info(
                "Changed %d/%d, crossed down %s",
                j,
                len(reader.issues),
                counts[:, :, 2].sum(1).tolist(),
            )
    rec = {
        "method": info,
        "forecasts": {k: w.finish() for k, w in writers.items()},
        "terms": list(STATS),
        "histories": ["one", "two", "both"],
        "counts": dict(zip(METHODS, counts.tolist(), strict=True)),
    }
    return freeze(wind_archive.folder(root, g).parent / "survival.json", rec)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=revival.INPUTS)
    ap.add_argument("trained")
    ap.add_argument("check")
    ap.add_argument("scaling")
    args = ap.parse_args()
    LOG.info(
        "Amount receipt %s",
        issue(args.root, args.group, args.trained, args.check, args.scaling),
    )
