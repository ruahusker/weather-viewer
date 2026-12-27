"""Score precomputed, digest-checked sequence predictions on common radar support.

Archive individual numerator/denominator pairs. Weekly blocks are based on
the first hour of the window so a single three-hour sequence stays together.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_moisture import metrics, placement, samples, score_live
from scripts.fart_moisture import sequence_run as run
from scripts.fart_moisture.distribution import probabilities
from scripts.fart_moisture.environment import STRIDE, TILE
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.spatial_maps import SUBSET

LOG = logging.getLogger(__name__)
KEYS = (
    "r27e",
    "soundings",
    "P170",
    "candidate",
    "round",
    "profile",
    "field",
    "point",
    "path",
)
INDEX = [run.METHODS.index(k) for k in KEYS]
STAT = ("cells", "observed", "forecast", "brier_sum")
TOGETHER = ("cells", "observed", "forecast", "hits")
R = 20.0 / 3
Y, X = np.ogrid[-7:8, -7:8]
KERNEL = ((X**2 + Y**2) <= R**2).astype("f")


def amount(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Brier components for a shared local probability and observed fractions."""
    if (
        p.shape != y.shape
        or p.shape[:-1] != w.shape
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or np.any(w < 0)
        or np.any((y < 0) | (y > 1))
    ):
        raise ValueError("Invalid forecast probabilities or observations")
    w = w[..., None].astype(float)
    p, y = p.astype(float), y.astype(float)
    axes = tuple(range(p.ndim - 1))
    return np.stack(
        [
            np.full(p.shape[-1], w.sum()),
            (w * y).sum(axes),
            (w * p).sum(axes),
            (w * (p * p + y * (1 - 2 * p))).sum(axes),
        ],
        axis=-1,
    )


def within20(actual: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Approximate the operational three-cell event on the projected 3 km grid."""
    valid = np.isfinite(actual)

    def count(x: np.ndarray) -> np.ndarray:
        return cv2.filter2D(x.astype("f"), -1, KERNEL, borderType=cv2.BORDER_CONSTANT)

    w = count(valid) >= KERNEL.sum() - 0.25
    target = count((actual[..., None] >= np.array([20, 35])) & valid[..., None]) >= 2.5
    return amount(p, target, w)


def change(
    before: np.ndarray, after: np.ndarray, maps0: np.ndarray, maps1: np.ndarray
) -> tuple:
    """Measure movement, persistence, and how often a hit lingers after the rain."""
    both = np.isfinite(before) & np.isfinite(after)
    # Colocations below require both observations, even for static persistence.
    now = np.where(both, after, np.nan)
    match = metrics.Match(now, maps1[0])
    pairs = np.stack(
        [[match.score(y), match.score(x)] for x, y in zip(maps0, maps1, strict=True)]
    )
    persisting = match.score(before)
    births = score_live.evolution(before, after, maps0, maps1)
    then, here = (before >= 20) & both, (after >= 20) & both
    prior = (maps0 >= 20) & both
    current = (maps1 >= 20) & both
    retained = prior & current

    def counts(v: np.ndarray) -> np.ndarray:
        return np.count_nonzero(v, axis=(-2, -1))

    continuity = np.stack(
        [
            np.full(len(maps1), both.sum()),
            np.full(len(maps1), counts(then & here)),
            counts(retained),
            counts(retained & then & here),
            counts(prior & then & ~here),
            counts(retained & then & ~here),
            counts(prior & then & here),
            counts(retained & then & here),
        ],
        axis=-1,
    )
    return births, pairs, persisting, continuity


def score(item: dict, obs: np.ndarray) -> dict:
    direct = item["maps"]
    support = item["support"]
    if support.shape != obs.shape or np.any(np.isfinite(obs) & ~support):
        raise ValueError("Cell beyond the prediction domain")
    match = metrics.Match(obs, direct[0])
    focus = direct[INDEX]
    y, w = samples.aggregate(obs)
    prob = []
    calibration = []
    for coarse in item["p"]:
        pooled = amount(coarse, y, w)
        cover = probabilities(coarse, support[SUBSET], obs.shape, TILE // 2 % STRIDE)[
            ..., :4
        ]
        p = cover[match.valid]
        target = match.target[match.valid]
        prob.append(np.concatenate([pooled, amount(p, target, np.ones(len(p)))]))
        calibration.append(metrics.reliability(p, target))
    return {
        **{k: item[k] for k in ("valid", "sites", "leads", "at", "issues", "offset")},
        "scores": np.stack([match.score(x) for x in direct]),
        "placed": np.stack(
            [placement.matched(match, focus[[k, 3]])[0] for k in (0, 1, 2, 5, 6, 7, 8)]
        ),
        "near": within20(obs, item["near"]),
        "prob": np.stack(prob),
        "calibration": np.stack(calibration),
        "largest": metrics.largest_echo(obs),
        "extent": np.stack(
            [metrics.largest_echo(np.where(match.valid, x, np.nan)) for x in focus]
        ),
    }


def generate(root: Path, lock: Path, receipt_hash: str, dest: Path) -> None:
    start = time.monotonic()
    folder = root / "issued"
    if dest.exists() or sha(folder / "complete.json") != receipt_hash:
        raise ValueError("Missing, altered or already-scored predictions")
    receipt = json.loads((folder / "complete.json").read_bytes())
    spec = json.loads(lock.read_bytes())
    rows, paths = run.roster(root)
    s = run.Synthesis(**spec["synthesis"])
    if (
        sha(lock) != receipt["lock"]
        or receipt["total"] != run.SIZE
        or run.manifest(root, s, spec["fits"]) != spec
        or len(receipt["files"]) != (len(rows) + run.GROUP - 1) // run.GROUP
    ):
        raise ValueError("Incompatible test configuration")
    scores = []
    steps = []
    history = None
    for i in range(0, len(rows), run.GROUP):
        path = folder / f"b{i:04d}.npz"
        if sha(path) != receipt["files"].get(path.name):
            raise ValueError("Unrecognized prediction batch")
        expected = [r for group in rows[i : i + run.GROUP] for r in group]
        with np.load(path, allow_pickle=False) as f:
            arrays = {k: f[k] for k in f.files}
        if (
            arrays["maps"].shape != (len(expected), len(run.METHODS), TILE, TILE)
            or arrays["p"].shape != (len(expected), len(run.PREDICTORS), 25, 25, 8)
            or any(len(t) != len(expected) for t in arrays.values())
        ):
            raise ValueError("Missing forecast")
        for pos, (name, j) in enumerate(expected):
            item = {k: v[pos] for k, v in arrays.items()}
            key = (name, j["issue"], j["lead"])
            if (
                key != (item["sites"], item["issues"], item["leads"])
                or j["valid"] != item["valid"]
                or item["offset"] != j["offset"]
            ):
                raise ValueError("Forecast identity mismatch")
            station = paths[key].copy()
            station["path"] = str(
                (root / "observed" / name / f"{j['valid']}.npz").resolve()
            )
            observed = samples.observed(j, station, item["at"])
            scores.append(score(item, observed))
            current = item["maps"][INDEX]
            if (
                history is not None
                and history[0] == (name, j["issue"], j["lead"] - 1)
                and j["offset"] > 0
            ):
                if not np.array_equal(history[1], item["at"]):
                    raise ValueError("Inconsistent sequence location")
                steps.append(
                    (
                        len(scores) - 1,
                        *change(history[2], observed, history[3], current),
                    )
                )
            history = (key, item["at"].copy(), observed, current)
        if i % (run.GROUP * 20) == 0 or len(scores) == run.SIZE:
            LOG.info(
                "%s/%s matched, %s changes %.1fs",
                len(scores),
                run.SIZE,
                len(steps),
                time.monotonic() - start,
            )
    if len(scores) != run.SIZE or len(steps) != spec["consecutive_pairs"]:
        raise ValueError("Incomplete paired measurements")
    values = {k: np.stack([r[k] for r in scores]) for k in scores[0]}
    values.update(
        {
            k: np.stack(x)
            for k, x in zip(
                ("row", "motion", "static", "persistence", "retain"),
                zip(*steps, strict=True),
                strict=True,
            )
        }
    )
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            **values,
            methods=run.METHODS,
            predictors=run.PREDICTORS,
            levels=metrics.LEVELS,
            columns=metrics.TOTALS,
            focus=KEYS,
            against=np.array(KEYS)[[0, 1, 2, 5, 6, 7, 8]],
            receipt=receipt_hash,
            lock=receipt["lock"],
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("Saved %s %s", dest, sha(dest))


def confirm(path: Path) -> dict:
    """Two co-primary comparisons on the one frozen endpoint."""
    with np.load(path, allow_pickle=False) as a:
        if (
            a["methods"].tolist() != list(run.METHODS)
            or len(a["valid"]) != run.SIZE
            or a["columns"].tolist() != list(metrics.TOTALS)
            or a["levels"].tolist() != metrics.LEVELS.tolist()
        ):
            raise ValueError("Wrong verification set")
        ix = (a["leads"] >= 36) & (a["leads"] <= 60)
        data = a["scores"][ix][
            :, [run.METHODS.index(k) for k in ("r27e", "soundings", "candidate")], 1, :
        ]
        anchor = (a["valid"] - a["offset"])[ix]
        point, boot = metrics.paired(data, anchor, 8000)
        if not np.isfinite(boot[:, :, 0]).all():
            raise ArithmeticError("Invalid resampled comparison")
        primary = {
            "n": int(ix.sum()),
            "dates": len(np.unique(anchor)),
            "weeks": len(np.unique((anchor - anchor.min()) // 168)),
            "fss33": point[:, 0].tolist(),
            "receipt": str(a["receipt"]),
            "scores": sha(path),
        }
        for k, name in enumerate(("r27e", "soundings")):
            primary[name] = [
                float(point[2, 0] - point[k, 0]),
                *np.percentile(boot[:, 2, 0] - boot[:, k, 0], [1.25, 98.75]).tolist(),
            ]
        return primary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("receipt")
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    generate(a.root, a.lock, a.receipt, a.dest)
    run.write(a.dest.with_suffix(".primary.json"), confirm(a.dest))
    metrics.report(a.dest, full=False)
