"""Does FART know the right area before drawing the echoes?

Place *exactly* r29a's forecast count at the strongest values of each FART
signal on the measured domain. Hold either each radar's count or the sum
across the fixed 16-site group constant. No radar values set these budgets.
These offline ranks use the measurement mask and cannot be served as maps.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, clock_replay, placement_run, weather
from scripts.fart_storm import displacement as d

LOG = logging.getLogger(__name__)
PHYSICAL = "dc8eacf2e557e299335bc14192cc134593fd24c793ca19a826791d9464b45d1b"
RANK = ("r29a", "pop", "rain_rate", "prior", "direct20", "raw", "rain6km")
REGIMES = ("per_site", "across_sites")
POP_EDGES = (0.0, 0.02, 0.05, 0.08, 0.11, 0.14, 0.18, 0.22, 0.3, 0.4, 0.6, 1.01)
RATES = (0.0, 1.0e-8, 0.001, 0.005, 0.01, 0.015, 0.025, 0.05, 0.1, 0.25, 9.0)
COLUMNS = ("measured", "wet", "blocked", "blocked_wet", "forecast", "hits")


def folder(root: Path) -> Path:
    return clock_replay.path(root).parent / "upstream"


def physical(x: np.ndarray, offset: np.ndarray, center: np.ndarray) -> np.ndarray:
    """Use the 6 km point centers, including the halo, on each 3 km target."""
    if x.shape != (80, 80) or not np.array_equal(
        offset + 16, center - 64 + 1 - center % 2
    ):
        raise ValueError("Displaced physical grid")
    row, col = np.indices((128, 128), dtype="f")
    y = (row + int(center[0] - offset[0]) - 64) * 0.5
    z = (col + int(center[1] - offset[1]) - 64) * 0.5
    if min(y.min(), z.min()) < 0 or max(y.max(), z.max()) >= 79:
        raise ValueError("Invalid fine coordinates")
    return cv2.remap(x.astype("f"), z, y, cv2.INTER_LINEAR)


def signals(
    data: dict,
    wx: np.ndarray,
    rain: np.ndarray | None,
    offsets: np.ndarray | None,
    ii: np.ndarray,
    k: int,
) -> np.ndarray:
    obs = wx[ii, k].astype("f")
    pop, rate, th = np.moveaxis(obs[..., :3], -1, 0)
    prior = np.stack(
        [weather.gen.smooth_prior_from_env(*v) for v in zip(pop, rate, th, strict=True)]
    )
    fields = [data["base"][ii, k], pop, rate, prior, obs[..., 12], data["raw"][ii, k]]
    if rain is not None:
        fields.append(
            np.stack([physical(rain[j, k], offsets[j], data["at"][j]) for j in ii])
        )
    return np.stack(fields, axis=0)


def top(values: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Exact budget. Break only ties at the boundary, independently of weather."""
    if not 0 <= n <= len(values) or values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Invalid priority list")
    if not n:
        return np.zeros(values.shape, bool)
    threshold = np.partition(values, len(values) - n)[len(values) - n]
    selected = values > threshold
    ties = np.flatnonzero(values == threshold)
    needed = n - int(selected.sum())
    chosen = ties if needed == len(ties) else rng.choice(ties, needed, replace=False)
    selected[chosen] = True
    return selected


def rank(fields: np.ndarray, valid: np.ndarray, seed: int) -> tuple:
    """Do not inspect measured dBZ. Compare signals within and across sites."""
    rng = np.random.default_rng(seed)
    budget = ((fields[0] >= 20) & valid).sum((1, 2))
    masks = np.zeros((2, *fields.shape), bool)
    masks[:, 0] = (fields[0] >= 20) & valid
    for j, v in enumerate(fields[1:], 1):
        for i, n in enumerate(budget):
            masks[0, j, i][valid[i]] = top(v[i][valid[i]], int(n), rng)
        masks[1, j][valid] = top(v[valid], int(budget.sum()), rng)
    if (
        not np.all(masks[0].sum((2, 3)) == budget)
        or not np.all(masks[1].sum((1, 2, 3)) == budget.sum())
        or np.any(masks & ~valid)
    ):
        raise ValueError("Changed forecast coverage")
    return masks, budget


def histogram(
    y: np.ndarray, blocked: np.ndarray, pred: np.ndarray, src: np.ndarray, edges: tuple
) -> np.ndarray:
    valid = np.isfinite(y)
    wet = y >= 20
    which = np.searchsorted(edges, src[valid], side="right") - 1
    if np.any((which < 0) | (which >= len(edges) - 1)):
        raise ValueError("Unexpected environmental range")
    return np.stack(
        [
            np.bincount(which, weights=m[valid], minlength=len(edges) - 1)
            for m in (valid, wet, blocked, blocked & wet, pred, pred & wet)
        ],
        1,
    ).astype("i4")


def compare(
    data: dict,
    wx: np.ndarray,
    t: int,
    rain: np.ndarray | None,
    offsets: np.ndarray | None,
) -> dict:
    rows = []
    for h in np.unique(data["lead"]):
        ii = np.flatnonzero(data["lead"] == h)
        if len(ii) != cases.COUNT:
            raise ValueError("Need the unselected 16 sites")
        for k in range(3):
            x = signals(data, wx, rain, offsets, ii, k)
            y = data["y"][ii, k]
            ok = np.isfinite(y)
            masks, budgets = rank(x, ok, seed=t * 1000 + int(h) * 10 + k)
            wet = y >= 20
            blocked = data["dry"][ii, k]
            scores = np.zeros((len(REGIMES), len(x), len(d.SCORES)))
            for a in range(len(REGIMES)):
                for b in range(len(x)):
                    scores[a, b] = np.sum(
                        [
                            d.counts(w, m, v)
                            for w, m, v in zip(wet, masks[a, b], ok, strict=True)
                        ],
                        0,
                    )
            expected = (
                np.sum(budgets * wet.sum((1, 2)) / np.maximum(ok.sum((1, 2)), 1)),
                budgets.sum() * wet.sum() / max(ok.sum(), 1),
            )
            if not np.all(scores[:, :, 2] == budgets.sum()) or not np.array_equal(
                scores[0, 0], scores[1, 0]
            ):
                raise ValueError("Inconsistent area reference")
            rows.append(
                {
                    "lead": int(h) + k,
                    "k": k,
                    "scores": scores,
                    "expected": expected,
                    "blocked_hits": (masks & wet & blocked).sum((2, 3, 4)),
                    "pop": histogram(y, blocked, masks[0, 0], x[1], POP_EDGES),
                    "rate": histogram(y, blocked, masks[0, 0], x[2], RATES),
                }
            )
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


def process(job: tuple) -> tuple:
    cv2.setNumThreads(1)
    root, t, info, files, arm, method, wx_mark, physics_mark = job
    dest = folder(root) / f"{t}.npz"
    if not dest.exists():
        data = placement_run.read(info, files, arm, t)
        src, _, _ = archive.check(root, info, clock_replay.PLAN, t, "weather", wx_mark)
        with np.load(src, allow_pickle=False) as z:
            wx = z["weather"]
        rain = offsets = None
        if physics_mark:
            path, _, _ = archive.check(
                root, info, clock_replay.PLAN, t, "physics", physics_mark
            )
            with np.load(path, allow_pickle=False) as p:
                rain = p["x"][:, 2:, :, :, 0].copy()
                offsets = p["offset"]
                if not p["mask"][:, 7:73, 7:73].all():
                    raise ValueError("Missing physics")
        result = compare(data, wx, t, rain, offsets)
        with dest.with_suffix(".part").open("xb") as stream:
            np.savez_compressed(stream, issue=t, method=method, **result)
        dest.with_suffix(".part").replace(dest)
    with np.load(dest, allow_pickle=False) as z:
        if int(z["issue"]) != t or str(z["method"]) != method:
            raise ValueError("Different ranking trial")
    return str(t), digest(dest)


def run(root: Path, workers: int) -> None:
    info, files, arm = placement_run.inputs(root)
    ticks = cases.launches(info)
    wx = archive.complete(
        root, info, clock_replay.PLAN, "weather", clock_replay.WEATHER
    )
    parts = {
        t: root / "storm" / "fit" / "physics" / f"{t}.json"
        for t in sorted(ticks[i - 1] for i in placement_run.GROUP)
    }
    if (
        hashlib.sha256(b"".join(v.read_bytes() for v in parts.values())).hexdigest()
        != PHYSICAL
        or digest(Path(weather.gen.__file__)) != weather.GEN
    ):
        raise ValueError("Different pilot")
    dest = folder(root)
    dest.mkdir(parents=True, exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "plan": clock_replay.PLAN,
            "labels": placement_run.LABELS,
            "control": clock_replay.CONTROL,
            "weather": clock_replay.WEATHER,
            "trace": placement_run.TRACE,
            "physics": {str(t): digest(f) for t, f in parts.items()},
            "regimes": REGIMES,
            "signals": RANK,
            "pop": POP_EDGES,
            "rate": RATES,
            "histogram": COLUMNS,
            "code": digest(Path(__file__)),
            "modules": {
                k.__name__: digest(Path(k.__file__)) for k in (placement_run, d)
            },
        },
    )
    jobs = [
        (
            root,
            t,
            info,
            files,
            arm,
            method,
            wx[str(t)],
            digest(parts[t]) if t in parts else None,
        )
        for t in ticks
    ]
    results = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for j, (t, sha) in enumerate(pool.map(process, jobs), 1):
            LOG.info("Ranks %d/24 t=%s", j, t)
            results[t] = sha
    LOG.info(
        "Upstream complete %s",
        freeze(dest / "receipt.json", {"method": method, "files": results}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    run(args.root, args.workers)
