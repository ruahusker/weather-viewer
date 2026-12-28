"""Test whether the conditional path probabilities improve short local exchanges.

The network works from the same three originally-issued simulated echoes and
FART pressure winds. Its exchange rankings can never move a 20 dBZ cell
between distinct forecast histories. No radar measurements select revisions.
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
    motion_net,
    motion_score,
    nearby_flow,
    revival,
    trio_score,
    wind_archive,
    window_maps,
)
from scripts.fart_unified import motion_fit as fit

LOG = logging.getLogger(__name__)
PREFIX = "sequence-"
METHODS = (*motion_score.METHODS, "marginal")
TRAINING = "485b0155eb0b8640e49f81ece6b59f6d66044b305638f9661d829127cfb64f01"
MOTION = "7e5882725ffe481f88025c15b692c89b0b37e28a6c4149a559c9ddc83dad18b9"
START = 36


def restore(root: Path, pin: str, prior: str) -> dict:
    """Recheck the exact M1 fit, allowing the same PyTorch release on CPU."""
    home = fit.folder(root)
    rc = archive.read(home / "receipt.json", pin)
    check = archive.read(home / "check-report.json", prior)
    if (
        rc["method"] != TRAINING
        or check["models"] != pin
        or check["group"] != "check"
        or check["code"] != digest(Path(motion_score.__file__))
    ):
        raise ValueError("Missing matched 2024 path evidence")
    cfg = archive.read(home / "method.json", TRAINING)
    policy = fit.policy(MOTION)
    version = str(torch.__version__)
    if version not in (cfg["version"], cfg["version"] + "+cpu") or policy != {
        **cfg,
        "version": version,
    }:
        raise ValueError("Changed path training or runtime")
    return {
        k: [
            fit.restore(home, k, s, TRAINING, rc["members"][fit.key(k, s)], "cpu")
            for s in fit.SEEDS
        ]
        for k in motion_features.ARMS
    }


def groups(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Encode both original earlier calls at every location, including clear."""
    if (
        x.dtype != np.uint8
        or x.shape != (3, *ok.shape)
        or ok.dtype != bool
        or ok.ndim != 2
        or not np.array_equal(x != lagged.UNKNOWN, np.broadcast_to(ok, x.shape))
        or ((x > 0) & (x < 20)).any()
    ):
        raise ValueError("Inconsistent lagged maps")
    return np.where(ok, 2 * (x[0] >= 80) + (x[1] >= 80), -1).astype("i1")


def rates(z: np.ndarray, code: np.ndarray) -> dict:
    """Average the relevant conditionals only within an equal-history group."""
    if (
        code.ndim != 2
        or code.dtype != np.int8
        or code.max() > 3
        or code.min() < -1
        or z.shape != (len(motion_score.METHODS), len(motion_net.LABELS), *code.shape)
        or not np.all((z >= 0) & (z <= 1))
    ):
        raise ValueError("Missing forecast-only path probabilities")
    eye1 = ((code == 1) | (code == 3)).astype("f")
    eye2 = (code >= 2).astype("f")
    out = {
        key: (v[0] + eye1 * v[1] + eye2 * v[2]) / (1 + eye1 + eye2)
        for key, v in zip(motion_score.METHODS, z, strict=True)
    }
    out["marginal"] = z[motion_score.METHODS.index("wind"), 0]
    return out


def opportunities(a: np.ndarray, code: np.ndarray) -> list:
    if a.shape != code.shape or not np.isfinite(a).all() or a.dtype != np.float32:
        raise ValueError("Invalid local forecast")
    old = (a >= 20) & (a < 35)
    new = (a >= 5) & (a < 20)
    return [
        k for k in range(4) if ((code == k) & old).any() and ((code == k) & new).any()
    ]


def revise(a: np.ndarray, code: np.ndarray, z: np.ndarray) -> tuple:
    """Use the original 33 km two-pass assignment within four disjoint sets."""
    strata = opportunities(a, code)
    forecasts = rates(z, code)
    result = {k: a.copy() for k in METHODS}
    stats = np.zeros((len(METHODS), 4, 5), "d")
    for label in strata:
        area = (code == label) & (a >= 5) & (a < 35)
        for j, key in enumerate(METHODS):
            moved, count = nearby_flow.exchange(a, area, forecasts[key])
            if not np.array_equal(moved[~area], a[~area]) or not np.array_equal(
                np.sort(moved[area]), np.sort(a[area])
            ):
                raise ValueError("An exchange changed intensities or history group")
            result[key][area] = moved[area]
            stats[j, label] = count
    return result, stats


def fields(row: choices.Pair, prior: np.ndarray, speed: tuple, models: dict) -> tuple:
    row.validate(row.m)
    ids, v, ok = speed
    if (
        not np.array_equal(ids, np.flatnonzero(row.h >= START))
        or v.shape != (len(ids), 32, 32, 2)
        or ok.shape != v.shape[:-1]
        or prior.shape != (len(row.h), 2, 128, 128)
    ):
        raise ValueError("Wrong wind or history batch")
    result = {k: row.m.copy() for k in METHODS}
    stats = np.zeros((len(METHODS), 4, 5), "d")
    if len(ids):
        x = np.concatenate(
            (prior[ids], lagged.encode(row.b[ids], row.mask[ids])[:, None]), 1
        )
        selected = []
        codes = []
        for j, i in enumerate(ids):
            code = groups(x[j], row.mask[i])
            if opportunities(row.m[i], code):
                selected.append(j)
                codes.append(code)
        for left in range(0, len(selected), motion_score.BATCH):
            sl = slice(left, left + motion_score.BATCH)
            at = np.asarray(selected[sl], int)
            idx = ids[at]
            old = x[at]
            clock = detail_model.clock(np.full(len(at), row.t, "i8"), row.h[idx])
            a = motion_features.pack(old, v[at], ok[at])
            rev = motion_features.pack(old, v[at], ok[at], True)
            prediction = motion_score.forecast(models, old, a, rev, clock, "cpu")
            for i, code, z in zip(idx, codes[sl], prediction, strict=True):
                revised, tally = revise(row.m[i], code, z)
                stats += tally
                for k in METHODS:
                    result[k][i] = revised[k]
    for values in result.values():
        row.validate(values)
        if not np.array_equal(values >= 5, row.m >= 5) or not np.array_equal(
            values[row.h < START], row.m[row.h < START]
        ):
            raise ValueError("Early forecast or light footprint changed")
    return result, stats


def issue(root: Path, g: str, pin: str, previous: str) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    model = restore(root, pin, previous)
    parent, steering = revival.INPUTS[g]
    reader = history_maps.Forecasts(root, g)
    wind = wind_archive.Source(root, g, steering, reader.issues)
    folder = window_maps.folder(root, g, revival.PARENT)
    meta = archive.read(folder / "receipt.json", parent)
    if sorted(map(int, meta["files"])) != reader.issues:
        raise ValueError("Inconsistent parent")
    info = {
        "code": digest(Path(__file__)),
        "trained": pin,
        "check": previous,
        "runtime": str(torch.__version__),
        "first": START,
        "velocity": steering,
        "older": history_maps.PRIOR[g],
        "parent": parent,
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in [
                detail_model,
                motion_net,
                motion_score,
                motion_features,
                nearby_flow,
                history_maps,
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
    counts = np.zeros((len(METHODS), 4, 5), "d")
    for j, t in enumerate(reader.issues, 1):
        row, prior = reader.get(t)
        row.m = trio_score.additional(folder, meta, t, row)
        changed, n = fields(row, prior, wind.get(row), model)
        counts += n
        for k, w in writers.items():
            w.save(row, changed[k])
        if j == 1 or j % 10 == 0:
            LOG.info(
                "Exchanged %d/%d, pairs %s",
                j,
                len(reader.issues),
                counts[:, :, 2].sum(1).astype("i8").tolist(),
            )
    rec = {
        "method": info,
        "forecasts": {k: w.finish() for k, w in writers.items()},
        "terms": ["eligible", "wet", "pairs", "distance", "squared"],
        "counts": dict(zip(METHODS, counts.tolist(), strict=True)),
    }
    LOG.info(
        "Motion assignments %s %s",
        g,
        freeze(wind_archive.folder(root, g).parent / "sequence.json", rec),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=revival.INPUTS)
    p.add_argument("trained")
    p.add_argument("check")
    args = p.parse_args()
    issue(args.root, args.group, args.trained, args.check)
