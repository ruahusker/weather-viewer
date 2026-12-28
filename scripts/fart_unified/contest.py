"""Paired validation of neural forecasts on the same measured weather.

Score every eligible pixel, then ask a distinct question within one launch
and lead. Of a wet area and a similar quiet one, which got the higher score?
Neither an evaluation pair nor a threshold calibrated on its outcomes may be
read by a forecast process.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import cdist

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import arrays, forecast, quality
from scripts.fart_unified import lookalikes as lk

LOG = logging.getLogger(__name__)
KINDS = ("within", "across")
BANDS = ((1, 6), (7, 18), (13, 35), (36, 47), (48, 60), (36, 60))


def choices(
    sites: np.ndarray,
    leads: np.ndarray,
    desc: np.ndarray,
    wet: np.ndarray,
    dry: np.ndarray,
) -> dict:
    """For every wet area, pick the closest dry area available in this hour."""
    if (
        desc.shape != (*wet.shape, len(lk.NAMES))
        or wet.shape != dry.shape
        or len(sites) != len(wet)
        or len(leads) != len(wet)
        or np.any(wet & dry)
    ):
        raise ValueError("Unaligned areas")
    local = np.repeat(sites, wet.shape[1])
    h = np.repeat(leads, wet.shape[1])
    # The fixed scale here applies to already normalized features. Never fit
    # distribution statistics on development labels or mix prediction hours.
    features = desc.reshape(-1, len(lk.NAMES)) * lk.WEIGHT
    wet_id, dry_id = np.flatnonzero(wet), np.flatnonzero(dry)
    output = {k: [] for k in KINDS}
    for step in np.unique(leads):
        a = wet_id[h[wet_id] == step]
        b = dry_id[h[dry_id] == step]
        if not len(a) or not len(b):
            continue
        d = cdist(features[a], features[b])
        same = local[a, None] == local[b][None]
        for key, mask in zip(KINDS, (same, ~same), strict=True):
            ids = np.flatnonzero(mask.any(1))
            if not len(ids):
                continue
            j = np.argmin(np.where(mask[ids], d[ids], np.inf), axis=1)
            output[key].append(np.stack([a[ids], b[j], np.full(len(ids), step)], 1))
    return {
        k: np.concatenate(v) if v else np.empty((0, 3), np.int64)
        for k, v in output.items()
    }


def order(p: np.ndarray, counts: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    n = lk.tiles(counts.sum(-1))
    f = lk.tiles(p * counts.sum(-1)[..., None]) / np.maximum(1, n[..., None])
    f = f.reshape(-1, p.shape[-1])
    gap = f[pairs[:, 0]] - f[pairs[:, 1]]
    return (gap > 0).astype("d") + 0.5 * (gap == 0)


def by_band(h: np.ndarray, blocks: np.ndarray, hits: np.ndarray) -> dict:
    result = {}
    for lo, hi in BANDS:
        ok = (h >= lo) & (h <= hi)
        if not ok.any():
            continue
        a = quality.boot(blocks[ok], np.column_stack((np.ones(ok.sum()), hits[ok])))
        v = a[:, 1:] / a[:, :1]
        result[f"{lo}-{hi}"] = {
            "pairs": int(ok.sum()),
            "blocks": len(np.unique(blocks[ok])),
            "fraction": quality.summary(v),
            "change": quality.summary(v - v[:, :1]),
            "vs_second": quality.summary(v - v[:, 1:2]),
        }
    return result


def compare_scores(root: Path, group: str, models: list[str], pins: list[str]) -> dict:
    cv2.setNumThreads(1)
    if (
        group not in ("development", "fit", "extra")
        or len(models) < 2
        or len(set(models)) != len(models)
    ):
        raise ValueError("Distinct development forecasts required")
    readers = []
    for name, pin in zip(models, pins, strict=True):
        trial, arm = name.split("/")
        reader = quality.Sealed(root, trial, group, pin)
        readers.append((reader, reader.arms.index(arm)))
    base = readers[0][0]
    if any(r.issues != base.issues for r, _ in readers):
        raise ValueError("Calendar mismatch")
    inputs = arrays.receipt(root, group, "inputs", arrays.INPUTS[group])
    days, leads, terms = [], [], []
    pairwise = {k: [] for k in KINDS}
    for t in base.issues:
        s, h, first, y, radar, _ = base.load(t)
        _, x = arrays.read_file(base.folder / "inputs", inputs, t, "features", (s, h))
        fields = [first[:, readers[0][1]]]
        for other, index in readers[1:]:
            _, p = arrays.read_file(other.dest, other.rec, t, "p", (s, h))
            sample = p[:, index].astype("f")
            forecast.check(sample)
            fields.append(sample)
        p = np.stack(fields, axis=1)
        keep = np.isfinite(y).any((1, 2))
        days.append(np.full(keep.sum(), t))
        leads.append(h[keep])
        terms.append(quality.scores(p[keep], y[keep], radar[keep]))
        target = arrays.fractions(y)
        desc, wet, dry = lk.labels(x, target)
        pairs = choices(s, h, desc, wet, dry)
        for kind, rows in pairs.items():
            if len(rows):
                values = order(np.moveaxis(p[..., 1], 1, -1), target, rows)
                week = (
                    (t + rows[:, 2]) // 168
                    if group == "development"
                    else np.full(len(rows), t // 168)
                )
                pairwise[kind].append((rows[:, 2], week, values))
    t, h = map(np.concatenate, (days, leads))
    table = tuple(np.concatenate(v) for v in zip(*terms, strict=True))
    scores = quality.group_stats(group, t, h, table)
    blocks = (t + h) // 168 if group == "development" else t // 168
    for lo, hi in quality.RANGES:
        ok = (h >= lo) & (h <= hi)
        if not ok.any():
            continue
        count = table[0][ok, 1]
        sums = quality.boot(blocks[ok], np.column_stack((count, table[3][ok, 1])))
        b = sums[:, 1:] / sums[:, :1]
        scores[f"{lo}-{hi}"]["p20"]["vs_second"] = quality.summary(b - b[:, 1:2])
    result = {}
    for k, v in pairwise.items():
        result[k] = (
            by_band(*[np.concatenate(w) for w in zip(*v, strict=True)]) if v else {}
        )
    return {
        "group": group,
        "models": models,
        "predictions": pins,
        "inputs": arrays.INPUTS[group],
        "labels": arrays.OUTCOMES[group],
        "auxiliary_radar": base.info["radar"],
        "auxiliary_near_only": base.early,
        "code": digest(Path(__file__)),
        "matching": digest(Path(lk.__file__)),
        "scoring": digest(Path(quality.__file__)),
        "draws": quality.DRAWS,
        "scores": scores,
        "ordering": result,
    }


def run(root: Path, tag: str, group: str, models: list[str], pins: list[str]) -> None:
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,48}", tag):
        raise ValueError("Unregistered tag")
    result = compare_scores(root, group, models, pins)
    dest = root / "unified" / "contests" / tag
    dest.mkdir(parents=True, exist_ok=True)
    LOG.info("%s %.8s %s", group, tag, freeze(dest / f"{group}.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag")
    p.add_argument("group", choices=("development", "extra", "fit"))
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--pins", nargs="+", required=True)
    a = p.parse_args()
    run(a.root, a.tag, a.group, a.models, a.pins)
