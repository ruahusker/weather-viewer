"""Match rainy and quiet weather examples inside a training minibatch.

The matching descriptors contain only issued FART weather. Radar verification
selects the training outcomes, and is never an input to the inference path.
The control shuffles the *same negative examples* within a lead band.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch.nn import functional as F

from scripts.fart_unified import arrays, features

TILE = 8
PER_SIDE = 32 // TILE
COUNT = PER_SIDE**2
MIN_FRACTION = 0.60
POSITIVE = 0.10
NEGATIVE = 0.01
# Group weather signals in physical families. Exact location and candidate
# model probability are deliberately omitted. Include time and season.
NAMES = (
    "pop",
    "rate",
    "p20",
    "dew",
    "depression",
    "rh850",
    "rh700",
    "omega700",
    "shear",
    "unstable",
    "local_sin",
    "local_cos",
    "year_sin",
    "year_cos",
    "lead",
)
COLUMNS = tuple(features.WX.index(name) for name in NAMES)
WEIGHT = np.array(
    [1.0, 1.0, 1.0, 0.7, 0.85, 0.8, 0.8, 1.0, 0.5, 0.6, 0.25, 0.25, 0.35, 0.35, 0.6],
    "f",
)
BANDS = (6, 18, 35)
MODES = ("matched", "shuffled")


def tiles(x: np.ndarray) -> np.ndarray:
    if x.ndim < 3 or x.shape[1:3] != (32, 32):
        raise ValueError("Bad map")
    return (
        x.reshape(len(x), PER_SIDE, TILE, PER_SIDE, TILE, *x.shape[3:])
        .sum((2, 4), dtype="f")
        .reshape(len(x), COUNT, *x.shape[3:])
    )


def labels(x: np.ndarray, y: np.ndarray) -> tuple:
    """Spatial means of predictor signals and independently measured events."""
    if (
        x.ndim != 4
        or x.shape[1:3] != (32, 32)
        or y.shape != (len(x), 32, 32, 4)
        or x.shape[3] < len(features.WX)
        or not np.isfinite(x[..., COLUMNS]).all()
        or np.any(y < 0)
        or np.any(y.sum(-1) > 16)
    ):
        raise ValueError("Training layout")
    # Compute matching descriptors across the *issued* weather tile.
    good = x[..., features.WX.index("valid")].astype("f")
    size = tiles(good)
    z = (
        tiles(x[..., COLUMNS].astype("f") * good[..., None])
        / np.maximum(1, size)[..., None]
    )
    outcome = tiles(y)
    count = outcome.sum(-1)
    area = outcome[..., 2:].sum(-1) / np.maximum(1, count)
    use = (count >= 16 * TILE**2 * MIN_FRACTION) & (size >= TILE**2 * MIN_FRACTION)
    return z, use & (area >= POSITIVE), use & (area <= NEGATIVE)


@dataclass
class Matches:
    wet: np.ndarray
    dry: np.ndarray
    shuffled: np.ndarray
    distance: np.ndarray

    def indices(self, mode: str) -> np.ndarray:
        if mode not in MODES:
            raise ValueError("Unknown pairing")
        return np.stack((self.wet, self.dry if mode == "matched" else self.shuffled))

    def stats(self) -> np.ndarray:
        return np.array(
            [
                len(self.wet),
                np.count_nonzero(self.dry != self.shuffled),
                *self.distance.sum(0),
            ],
            "d",
        )


@dataclass
class Index:
    descriptors: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    band: np.ndarray

    @classmethod
    def fit(cls, data: arrays.Corpus) -> Index:
        where = np.flatnonzero(data.year < 2024)
        if (
            not len(where)
            or not np.array_equal(where, np.arange(len(where)))
            or np.any(data.year[where] < 2020)
        ):
            raise ValueError("Only the chronological training prefix can be matched")
        parts = []
        for start in range(0, len(where), 128):
            chunk = slice(start, min(start + 128, len(where)))
            parts.append(labels(data.x[chunk], data.target[chunk]))
        a, w, d = map(np.concatenate, zip(*parts, strict=True))
        eligible = w | d
        if not w.any() or not d.any() or np.any(w & d):
            raise ValueError("No eligible training contrasts")
        sample = a[eligible]
        mean, scale = sample.mean(0, dtype="d"), sample.std(0, dtype="d")
        z = np.clip((a - mean) / np.maximum(scale, 0.05), -4, 4) * WEIGHT
        band = np.searchsorted(BANDS, data.lead[where])
        return cls(z.astype("f"), w, d, band)

    def pairs(self, ids: np.ndarray, rng: np.random.Generator) -> Matches:
        if (
            ids.ndim != 1
            or len(set(ids.tolist())) != len(ids)
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= len(self.band)
        ):
            raise ValueError("Non-training row")
        band = np.repeat(self.band[ids], COUNT)
        w = np.flatnonzero(self.positive[ids])
        d = np.flatnonzero(self.negative[ids])
        desc = self.descriptors[ids].reshape(-1, len(NAMES))
        wet, dry, other, dist = [], [], [], []
        for b in range(len(BANDS) + 1):
            pos = w[band[w] == b]
            neg = d[band[d] == b]
            if not len(pos) or not len(neg):
                continue
            distances = cdist(desc[pos], desc[neg])
            closest = np.argmin(distances, axis=1)
            shuffle = rng.permutation(closest)
            rows = np.arange(len(pos))
            wet.append(pos)
            dry.append(neg[closest])
            other.append(neg[shuffle])
            dist.append(
                np.stack((distances[rows, closest], distances[rows, shuffle]), axis=1)
            )
        if not wet:
            empty = np.empty(0, np.int64)
            return Matches(empty, empty, empty, np.zeros((0, 2), "d"))
        return Matches(*(np.concatenate(v) for v in (wet, dry, other, dist)))


def loss(p: torch.Tensor, y: torch.Tensor, indices: np.ndarray) -> torch.Tensor:
    """Optimize the ordering of occupied fractions, in addition to proper scores."""
    if indices.ndim != 2 or indices.shape[0] != 2:
        raise ValueError("Pair indices")
    if indices.shape[1] == 0:
        return p.sum() * 0
    weight = y.sum(1, keepdim=True)
    wet = p[:, 2:4].sum(1, keepdim=True)
    den = F.avg_pool2d(weight, TILE, TILE)
    pooled = F.avg_pool2d(wet * weight, TILE, TILE) / den.clamp_min(1.0e-5)
    logits = torch.logit(pooled.flatten().clamp(1.0e-5, 1 - 1.0e-5))
    ids = torch.from_numpy(indices.ravel()).to(device=p.device)
    a, b = logits.index_select(0, ids).reshape(2, -1).unbind(0)
    return F.softplus(b - a).mean()
