"""Prior echo support and 2025 learned transition probabilities by strength.

Use this diagnostic only to set sensible development ranges, never on the
reserved observations. It cannot issue a model or decide a comparison.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_lifetime import predict
from scripts.fart_moisture import echo_tables, episode_pairs

LOG = logging.getLogger(__name__)
FIELD = "acd87d6fdfb91490e302203433545cff261b011129dde4773eb99a0d80ebf801"
SUPPLY = "a3f6c0e94dfa3957f16a462397579e60e567512704f9a905c4a38fa3bcd26a84"
P = np.array(
    [
        0,
        0.04,
        0.08,
        0.10,
        0.12,
        0.14,
        0.16,
        0.18,
        0.20,
        0.22,
        0.24,
        0.26,
        0.28,
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.60,
        1.01,
    ]
)
Z = np.array([-50, 5, 15, 20, 25, 30, 35, 100])
STATS = (
    "n",
    "real",
    "prev",
    "continued",
    "p5",
    "p20",
    "q20",
    "p5c",
    "p20c",
    "new",
    "intensify",
    "stay",
    "arrive",
    "deepen",
    "survive",
)


def add(bins: np.ndarray, x: np.ndarray, cats: np.ndarray, data: np.ndarray) -> None:
    j = np.searchsorted(P[1:-1], x, side="right") * (len(Z) - 1) + cats
    for k, col in enumerate(data.T):
        bins[..., k] += np.bincount(
            j, weights=col, minlength=bins.shape[0] * bins.shape[1]
        ).reshape(bins.shape[:2])


def run(root: Path, output: Path) -> None:
    t = time.monotonic()
    model = predict.Model.open(root / "lifetime/fit/field.npz", FIELD, True)
    result = np.zeros((2, 2, len(P) - 1, len(Z) - 1, len(STATS)), "d")
    for i, (pair, y) in enumerate(episode_pairs.development(root / "episodes")):
        row = pair[1]
        ok = np.isfinite(y).all(0)
        strength = row["reference"][0][ok]
        q = np.searchsorted(Z[1:-1], strength, side="right")
        sample = Interpolation(row["coarse"], row["support"].shape, 4)
        fine = predict.expand(row["forecast"][1].astype("f"), sample)[ok]
        raw = echo_tables.diagnostic(row)
        v = model.grid(raw, sample, int(row["valid"]), predict.key(row, True))[ok]
        old, new = y[:, ok] >= 20
        data = np.column_stack(
            (np.ones_like(new), new, old, old & new, fine[:, [0, 1, 5]], v)
        )
        j = int(row["lead"] >= 36)
        add(result[j, 0], fine[:, 1], q, data)
        add(result[j, 1], 0.65 * fine[:, 1] + 0.35 * v[:, 1], q, data)
        if i % 600 == 0:
            LOG.info("%d in %.1fs", i, time.monotonic() - t)
    if i + 1 != 6576 or not np.allclose(result[:, 0].sum(1), result[:, 1].sum(1)):
        raise ValueError("Incomplete diagnostic")
    with output.open("xb") as f:
        np.savez(f, p=P, z=Z, stats=STATS, hist=result)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    run(a.root, a.root / "lifetime/dev/inventory.npz")
