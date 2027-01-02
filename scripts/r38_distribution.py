"""Learn decision levels from the 2025 Pacific radar development sample.

A deterministic map needs a decision rule in addition to an exceedance
distribution. For each event use observed development cases to locate the
probability cuts spanning a range of recalls and predicted areas. Select by
neighborhood placement and point overlap subject to detection constraints.
No case receives a preset amount of rain or a case-specific threshold.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import pacific_structure as spatial
from scripts.r38_verify import EVENTS, box
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)
GROUPS = (slice(0, 3), slice(3, 12), slice(12, 18))
# The same physical operating point is applied at every site. The minimum
# hit fractions are a development screen. Final decisions use both controls.
RECALL = np.array(
    [[0.59, 0.43, 0.06, 0.012], [0.60, 0.48, 0.11, 0.02], [0.46, 0.21, 0.04, 0.01]]
)
# The one-dimensional screen precedes nesting, the coastal transition,
# despeckling and hour interpolation. Leave some room for losses at those
# stages. Verification always uses the complete transformation and masks.
SENSITIVE = np.array(
    [[0.59, 0.48, 0.12, 0.025], [0.65, 0.56, 0.155, 0.038], [0.52, 0.27, 0.065, 0.02]]
)
RATIOS = (
    0.33,
    0.55,
    0.8,
    1.0,
    1.35,
    1.7,
    2.1,
    2.5,
    3.0,
    4.0,
    6.0,
    8.0,
    12.0,
    20.0,
    40.0,
    80.0,
)
BIN_COUNT = 65536


def data(
    root: Path,
    name: str,
    strength: float,
    *,
    rank: bool = False,
    bandwise: bool = False,
    placement: tuple = (),
):
    directory = root / "probability" / name
    meta = json.loads((directory / "models.json").read_text())
    if not meta.get("distribution"):
        raise ValueError("Four ordered event probabilities required")
    for path in sorted(directory.glob("2025??????.npz")):
        with np.load(path) as f, np.load(root / "truth" / path.name) as t:
            if (
                int(t["issue"]) != issue_hour(path.stem)
                or int(f["issue"]) != int(t["issue"])
                or not np.array_equal(f["start"][1], t["times"][0])
            ):
                raise ValueError(f"Incorrect launch {path.stem}")
            p = f["prob"].astype("f")
            if placement:
                from pipeline.plains.pacific_placement import allocate

                if strength or rank or bandwise:
                    raise ValueError("Repeated placement correction")
                p = allocate(p, f["evidence"], placement)
            elif strength or rank or bandwise:
                p = spatial.localize(
                    p,
                    f["evidence"],
                    strength,
                    distribution=True,
                    rank=rank,
                    bandwise=bandwise,
                )
            y = t["dbz"][1:]
            c = t["ceiling"][1:, :, None, None]
        if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError("Invalid exceedance")
        yield path.stem, p, y, c


def sample(y: np.ndarray, top: np.ndarray, k: int) -> np.ndarray:
    return (y > -100) & ~((top < k) & (y >= top))


def cuts(values: np.ndarray, hits: np.ndarray, recall: float) -> np.ndarray:
    """Candidates from observed area ratios and recall, log-spaced on probability."""

    def find(freq: np.ndarray, targets: np.ndarray) -> np.ndarray:
        cdf = np.cumsum(freq[::-1])
        i = np.searchsorted(cdf, targets)
        return np.exp(-16 * (i + 0.5) / BIN_COUNT)

    total = hits.sum()
    if total < 1:
        raise ValueError("No event hits in calibration")
    areas = find(values, np.array(RATIOS) * total)
    power = find(hits, np.array([0.8, 1, 1.25, 1.6]) * recall * total)
    return np.r_[areas, power].clip(2e-7, 1 - 1e-5).astype("f")


def grid(
    root: Path,
    name: str,
    strength: float,
    recall: np.ndarray,
    *,
    rank: bool = False,
    bandwise: bool = False,
) -> tuple:
    totals = np.zeros((3, 4, BIN_COUNT), np.int64)
    hits = np.zeros_like(totals)
    names = []
    for stamp, p, y, c in data(root, name, strength, rank=rank, bandwise=bandwise):
        names.append(stamp)
        for j, k in enumerate(EVENTS):
            valid = sample(y, c, k)
            for i, s in enumerate(GROUPS):
                used = valid[s]
                vals = p[s, :, j][used]
                idx = (
                    np.floor((1 + np.log(vals.clip(1e-8)) / 16) * BIN_COUNT)
                    .astype(int)
                    .clip(0, BIN_COUNT - 1)
                )
                totals[i, j] += np.bincount(idx, minlength=BIN_COUNT)
                hits[i, j] += np.bincount(idx[y[s][used] >= k], minlength=BIN_COUNT)
    return names, np.array(
        [
            [cuts(totals[i, j], hits[i, j], recall[i, j]) for j in range(4)]
            for i in range(3)
        ]
    )


def skill(
    p: np.ndarray, y: np.ndarray, top: np.ndarray, k: int, cuts: np.ndarray
) -> np.ndarray:
    """Accumulate exact 33 km sums at each threshold, including dry scans."""
    valid = sample(y, top, k)
    obs = (y >= k) & valid
    out = np.zeros((len(cuts), 6))
    out[:, 0] = np.count_nonzero(obs)
    use = ((p >= cuts.min()) & valid).any((-1, -2))
    if not use.any():
        if out[0, 0]:
            n = box(valid, 11)
            weight = ((n >= 30.25) & valid) / n.clip(1)
            out[:, 5] = np.square(box(obs, 11) * weight).sum(dtype=float)
        return out
    both = use | obs.any((-1, -2))
    v = valid[both]
    target = obs[both]
    n = box(v, 11)
    weight = ((n >= 30.25) & v) / n.clip(1)
    q = box(target, 11) * weight
    out[:, 5] = np.square(q).sum(dtype=float)
    z = p[both]
    for i in range(0, len(cuts), 8):
        ids = slice(i, i + 8)
        called = (z[None] >= cuts[ids, None, None, None]) & v
        axes = (1, 2, 3)
        out[ids, 1] = called.sum(axes)
        out[ids, 2] = (called & target).sum(axes)
        out[ids, 3] = (called & (y[both] < 5)).sum(axes)
        # box() chunks the stacked threshold and time dimensions if needed.
        r = box(called, 11) * weight
        out[ids, 4] = (r * q).sum(axes, dtype=float) * 2
        out[ids, 5] += (r * r).sum(axes, dtype=float)
    return out


def choose(sums: np.ndarray, recall: np.ndarray) -> tuple:
    wet, called, hit, false, n, d = np.moveaxis(sums, -1, 0)
    fss = n / d.clip(1e-9)
    detect = hit / wet.clip(1)
    f1 = 2 * hit / (wet + called).clip(1)
    # Favor overlap on the 33 km scale while breaking ties by point behavior.
    feasible = detect >= np.minimum(recall[..., None], detect.max(-1, keepdims=True))
    value = np.where(feasible, fss + f1, -1)
    pick = np.argmax(value, axis=-1)
    at = (*np.indices(pick.shape), pick)
    return at, {
        "fss33": fss[at].tolist(),
        "recall": detect[at].tolist(),
        "forecast_ratio": (called / wet.clip(1))[at].tolist(),
        "false_clear": false[at].tolist(),
        "selected_indices": pick.tolist(),
        "observed": wet[at].tolist(),
    }


def fit(
    root: Path,
    name: str,
    strength: float,
    recall: np.ndarray = RECALL,
    *,
    rank: bool = False,
    bandwise: bool = False,
) -> tuple:
    names, levels = grid(root, name, strength, recall, rank=rank, bandwise=bandwise)
    LOG.info("Screening %d launches", len(names))
    stats = []
    for stamp, p, y, c in data(root, name, strength, rank=rank, bandwise=bandwise):
        if names[len(stats)] != stamp:
            raise ValueError("Calibration sample changed")
        stats.append(
            np.array(
                [
                    [
                        skill(p[s, :, j], y[s], c[s], k, levels[i, j])
                        for j, k in enumerate(EVENTS)
                    ]
                    for i, s in enumerate(GROUPS)
                ]
            )
        )
        if len(stats) % 20 == 0:
            LOG.info("Scored %d launches", len(stats))
    idx, diag = choose(np.sum(stats, axis=0), recall)
    decision = levels[idx]
    conf = {
        "hours": [2, 5, 11, 15.5],
        "levels": decision[[0, 1, 1, 2]].tolist(),
        "response": "distribution",
        "rank": rank,
        "bandwise": bandwise,
        "structure": strength,
        "launches": names,
        "development_only": diag,
        "minimum_detection": recall.tolist(),
        "background": "r36c",
        "handover": True,
    }
    return conf, levels, np.array(stats)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("--structure", type=float, default=0)
    p.add_argument("--rank", action="store_true")
    p.add_argument("--bandwise", action="store_true")
    p.add_argument("--sensitive", action="store_true")
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    conf, levels, stats = fit(
        opt.root,
        opt.run,
        opt.structure,
        SENSITIVE if opt.sensitive else RECALL,
        rank=opt.rank,
        bandwise=opt.bandwise,
    )
    d = opt.root / "settings"
    d.mkdir(exist_ok=True)
    np.savez_compressed(
        d / f"{opt.name}-selection.npz",
        levels=levels,
        stats=stats,
        stamps=conf["launches"],
    )
    (d / f"{opt.name}.json").write_text(json.dumps(conf, allow_nan=False, indent=2))
    LOG.info(
        "Selected %s for %d issues %s",
        opt.name,
        len(conf["launches"]),
        np.round(conf["levels"], 6),
    )


if __name__ == "__main__":
    main()
