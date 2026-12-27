"""Fast development-only evaluation of the paired radar learner at 3 km.

Use the stored 2025 folds. Forecasts for the later confirmation and the
national grid are scored independently at full precision. These are diagnostic
arrays before removing small speckles. Clear pixels count toward false alarms.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_moisture import echo_fit, metrics, storm_scores
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
SHIFTS = (0.0, 1.0, 2.0, 3.0, 4.0)
LABELS = ("previous", *(f"cool{int(k)}" for k in SHIFTS))


def score(
    y: np.ndarray, before: np.ndarray, after: np.ndarray, level: float
) -> np.ndarray:
    """33 km FSS, pixel contingency table and edge counts."""
    ok = np.isfinite(y).all(0)
    if (
        not ok.any()
        or len(y) != 2
        or before.shape != after.shape
        or y.shape[1:] != before.shape[1:]
    ):
        raise ValueError("Invalid shared area")
    image = (y[1] >= level) & ok
    test = np.moveaxis(np.concatenate((after, before)) >= level, 0, -1) & ok[..., None]
    density = metrics.box(ok, 11)
    use = ok & (density >= 0.9 * 121)
    actual = metrics.box(image, 11)[use] / density[use]
    values = metrics.box(test, 11)[use] / density[use, None]
    size = len(before)
    rows = np.zeros((2 * size, len(metrics.TOTALS)), float)
    rows[:, 0] = ok.sum()
    rows[:, 1] = image.sum()
    rows[:, 2] = test.sum((0, 1))
    rows[:, 3] = test[image].sum(0)
    rows[:, 4] = 2.0 * np.sum(values * actual[:, None], axis=0, dtype=float)
    rows[:, 5] = np.sum(actual[:, None] ** 2 + values**2, axis=0, dtype=float)
    for dim in (0, 1):
        adjacent = np.diff(ok.astype("i1"), axis=dim) == 0
        rows[:, 13] += np.sum((np.diff(image, axis=dim)) & adjacent)
        rows[:, 14] += np.sum(
            np.diff(test, axis=dim) & adjacent[..., None], axis=(0, 1)
        )
    rows[:, 15] = use.sum()
    return rows.reshape(2, size, -1)


def measures(y: np.ndarray, maps: np.ndarray) -> dict:
    if maps.ndim != 4 or len(maps) != 2 or not np.isfinite(maps).all():
        raise ValueError("Invalid prediction pair")
    before, after = maps
    where = storm_scores.compare(before, after, y, 0)
    both = np.isfinite(y).all(0)
    first, second = (maps >= 20.0) & both
    x0, x1 = (y >= 20.0) & both
    event = np.stack([(~x0 & x1), (x0 & ~x1)], axis=0)[None]
    issued = np.stack([(~first & second), (first & ~second)], axis=1)

    def counts(a: np.ndarray) -> np.ndarray:
        return np.count_nonzero(a, axis=(-2, -1))

    actual = np.broadcast_to(counts(event), issued.shape[:2])
    timing = np.stack([actual, counts(issued), counts(event & issued)], axis=-1)
    stacked = np.zeros((len(before), 4, len(metrics.TOTALS)))
    stacked[:, 0] = score(y, before, after, 5.0)[0]
    stacked[:, 1], frozen = score(y, before, after, 20.0)
    return {
        "prior": where,
        "transition": timing,
        "scores": stacked,
        "static": frozen,
        "wet": counts(first),
        "carry": counts(first & second),
        "reference": np.array([counts(x0), counts(x0 & x1)]),
    }


def transform(dbz: np.ndarray, old: np.ndarray, offset: float) -> np.ndarray:
    a = ((old - 20.0) / 15.0).clip(0.0, 1.0)
    anchor = a * a * (3.0 - 2.0 * a)
    return np.where(old >= 35.0, old, np.minimum(dbz - offset * (1.0 - anchor), 34.999))


@torch.inference_mode()
def check(
    graph: echo_fit.Dataset, folder: Path, dest: Path, folds: list[int], device: str
) -> None:
    if dest.exists() or not folds or len(set(folds)) != len(folds):
        raise ValueError("Use a fresh report")
    start = time.monotonic()
    values = []
    meta = {"model": {}, "code": sha(Path(__file__)), "training": echo_fit.RECEIPT}
    for k in folds:
        path = folder / f"f{k}.npz"
        rec, model = echo_fit.restored(path)
        if rec["fold"] != k or rec["steps"] != 0 or k not in range(4):
            raise ValueError("Use only complete out-of-fold fits")
        if meta.setdefault("config", rec["config"]) != rec["config"]:
            raise ValueError("Mixed training configuration")
        model = model.to(device)
        meta["model"][str(k)] = sha(path)
        test = np.flatnonzero(graph.group == k)
        for i in range(0, len(test), 24):
            indices = test[i : i + 24]
            x, mask, pixels, _labels = graph.batch(indices, device)
            prediction = (
                model(x, mask, pixels).cpu().numpy().reshape(len(indices), 2, 105, 105)
            )
            old = graph.arrays["pixels"][indices, ..., 4].astype("f") * 0.5
            truth = np.array([-32.0, 5.0, 20.0, 35.0, 45.0, np.nan], "f")[
                graph.arrays["labels"][indices]
            ]
            for j, r in enumerate(indices):
                maps = np.stack(
                    [old[j], *(transform(prediction[j], old[j], b) for b in SHIFTS)],
                    axis=1,
                )
                values.append(
                    {
                        "valid": graph.valid[r],
                        "leads": graph.leads[r],
                        "fold": k,
                        "row": r,
                        **measures(truth[j], maps),
                    }
                )
            if i % 480 == 0 or i + 24 >= len(test):
                LOG.info(
                    "fold %d %d pairs %.1fs", k, len(values), time.monotonic() - start
                )
    if len(folds) == 4 and len({a["row"] for a in values}) != len(graph.valid):
        raise ValueError("Wrong comparison count")
    values.sort(key=lambda x: x["row"])
    with dest.with_suffix(".part").open("wb") as out:
        np.savez_compressed(
            out,
            methods=LABELS,
            info=json.dumps(meta, allow_nan=False),
            **{k: np.stack([s[k] for s in values]) for k in values[0]},
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("Saved %s %s", dest, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tensor", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3])
    a = p.parse_args()
    check(echo_fit.Dataset(a.tensor), a.model, a.dest, a.folds, a.device)
