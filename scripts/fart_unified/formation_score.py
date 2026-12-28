"""Paired proof of dry-cell and initiation signal, separate from map skill.

Keep original 3 km pixel counts for proper scoring even though the forecast
is a probability on 12 km blocks. Compare tail features directly with point,
mean, no-physics and reversed-geometry controls by whole launch weeks.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import arrays, quality, risk_maps
from scripts.fart_unified import formation as f
from scripts.fart_unified import formation_maps as maps

LOG = logging.getLogger(__name__)
SOURCES = ("matched", *f.MODES)


def terms(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    if (
        p.ndim != 5
        or p.shape[1:] != (len(SOURCES), 32, 32, len(f.TARGETS))
        or not np.all((p >= 0) & (p <= 1))
        or y.shape != (len(p), 32, 32, 2 * len(f.TARGETS))
        or (y[..., 1::2] > y[..., ::2]).any()
    ):
        raise ValueError("Invalid dry-cell scoring")
    n = y[:, None, ..., ::2].astype("f")
    b = y[:, None, ..., 1::2].astype("f")
    rows = np.broadcast_arrays(n, b, n * p, n * p * p + (1 - 2 * p) * b)
    return np.stack([v.sum((2, 3), dtype="d") for v in rows], axis=-1)


def interval(v: np.ndarray) -> dict:
    if not np.isfinite(v).all():
        raise ValueError("Incomplete sample")
    return {
        "estimate": float(v[0]),
        "interval": np.quantile(v[1:], [0.025, 0.975]).tolist(),
    }


def summarize(stats: np.ndarray, h: np.ndarray, t: np.ndarray) -> dict:
    results = {}
    for lo, hi in ((16, 35), (24, 35), (36, 47), (48, 60), (36, 60)):
        use = (h >= lo) & (h <= hi)
        sampled = quality.boot(
            t[use] // 168, stats[use].reshape(int(use.sum()), -1)
        ).reshape(-1, len(SOURCES), len(f.TARGETS), 4)
        band = {}
        for i, key in enumerate(f.TARGETS):
            area, hits, pred, loss = sampled[:, :, i].transpose(2, 0, 1)
            if (area <= 0).any() or (hits < 0).any() or (area != area[:, :1]).any():
                raise ValueError("Coverage differs")
            errors = loss / area
            ratios = {}
            for j, name in enumerate(SOURCES):
                if not np.all(errors[:, j] > 0):
                    raise ValueError("Degenerate baseline")
                ratios[name] = {
                    "estimate": float(pred[0, j] / area[0, j]),
                    "brier": float(errors[0, j]),
                    "change": interval(errors[:, j] - errors[:, 0]),
                    "tail_relative": interval(
                        errors[:, SOURCES.index("tail")] / errors[:, j] - 1
                    ),
                }
            band[key] = {
                "measured": int(area[0, 0]),
                "wet": int(hits[0, 0]),
                "observed_fraction": float(hits[0, 0] / area[0, 0]),
                "arms": ratios,
            }
        results[f"{lo}-{hi}"] = band
    return results


def evaluate(root: Path, g: str, pin: str) -> None:
    home, rec, _ = maps.lock(root, g, pin)
    fc = risk_maps.Parents(root, g)
    labels = arrays.receipt(root, g, "outcomes", arrays.OUTCOMES[g])
    table = []
    for t in fc.issues:
        pair, _ = fc.get(t)
        keys = (pair.s, pair.h)
        _, dry = fc.parent.ref.aligned(t, *keys)
        _, p = arrays.read_file(home, rec, t, "prob", keys)
        _, y = arrays.read_file(root / "unified" / g / "outcomes", labels, t, "y", keys)
        truth = f.supervision(y, dry, pair.mask, pair.h, pair.s)
        base = np.repeat(pair.p[:, None, ..., 1:2], len(f.TARGETS), -1)
        combined = np.concatenate((base, p), 1).astype("f")
        table.append((terms(combined, truth), pair.h, np.full(len(p), t)))
    results = summarize(*(np.concatenate(v) for v in zip(*table, strict=True)))
    LOG.info(
        "Probability %s %s",
        g,
        freeze(
            home / "dry.json",
            {
                "forecast": pin,
                "source": digest(Path(__file__)),
                "labels": arrays.OUTCOMES[g],
                "bands": results,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("fit", "extra"))
    p.add_argument("pin")
    a = p.parse_args()
    evaluate(a.root, a.group, a.pin)
