"""Measure within-storm location information and compare with a rotated control."""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import (
    arrays,
    compare,
    forecast,
    quality,
    share_forecast,
    train,
)

LOG = logging.getLogger(__name__)
ARMS = ("sky", "weather", "rotated", "unpaired", "matched")
BANDS = ((13, 23), (24, 35), (13, 35), (36, 47), (48, 60), (36, 60))


def information(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sum the log probability ratio to uniform, conditional on storm size."""
    if (
        z.ndim != 4
        or not np.isfinite(z).all()
        or z.shape[0] != len(y)
        or z.shape[-2:] != (32, 32)
    ):
        raise ValueError("Position layout")
    c = arrays.fractions(y)
    valid = c.sum(-1, dtype="d")[:, None]
    wet = c[..., 2:].sum(-1, dtype="d")[:, None]
    gain = (wet * z).sum((2, 3))
    density = (valid * np.exp(z.astype("d"))).sum((2, 3)) / np.maximum(
        valid.sum((2, 3)), 1
    )
    total = wet.sum((2, 3))
    return np.column_stack((total, gain - total * np.log(np.maximum(density, 1.0e-10))))


def area(z: np.ndarray, y: np.ndarray, base: np.ndarray, t: int) -> np.ndarray:
    from scripts.fart_storm import displacement as d
    from scripts.fart_storm import upstream

    v = np.isfinite(y)
    wet = y >= 20
    ref = (base >= 20) & v
    budget = ref.sum((1, 2))
    totals = np.zeros((len(y), z.shape[1] + 1, len(d.SCORES)), "d")
    rng = np.random.default_rng(t)
    for i in range(len(y)):
        totals[i, 0] = d.counts(wet[i], ref[i], v[i])
        if not budget[i]:
            totals[i] = totals[i, 0]
            continue
        for j, one in enumerate(z[i], 1):
            fields = compare.enlarge(one)
            mask = np.zeros_like(v[i])
            mask[v[i]] = upstream.top(fields[v[i]], int(budget[i]), rng)
            totals[i, j] = d.counts(wet[i], mask, v[i])
    if not np.all(totals[:, :, 2] == budget[:, None]):
        raise ValueError("Changed number of echoes")
    return totals


def single(job: tuple) -> tuple:
    root, trial, group, pin, unpaired, matched, t = job
    cv2.setNumThreads(1)
    r = share_forecast.Sealed(root, trial, group, pin)
    s, h, z = r.load(t)
    labels = arrays.receipt(root, group, "outcomes", arrays.OUTCOMES[group])
    _, y = arrays.read_file(
        root / "unified" / group / "outcomes", labels, t, "y", (s, h)
    )
    arms = [z[:, 0, :, :, 1], z[:, 1, :, :, 1], z[:, 0, ::-1, ::-1, 1]]
    for name, key in (("preliminary", unpaired), ("pairs-matched", matched)):
        folder = train.folder(root, name) / group
        rec, meta = draft_check(folder, key, group)
        _, p = arrays.read_file(folder, rec, t, "p", (s, h))
        forecast.check(p)
        arms.append(
            np.log(
                np.maximum(
                    1.0e-6, p[:, meta["arms"].index("observed-3"), :, :, 1].astype("f")
                )
            )
        )
    ok = (h >= 13) & np.isfinite(y).any((1, 2))
    f = np.stack(arms, axis=1)[ok]
    info = information(f, y[ok])
    scores = None
    if group in compare.CONTROLS:
        b, _ = compare.Reference(root, group).aligned(t, s, h)
        scores = area(f, y[ok], b[ok], t)
    return np.full(ok.sum(), t), h[ok], info, scores


def draft_check(folder: Path, pin: str, group: str) -> tuple:
    from scripts.fart_unified.draft import check_forecasts

    return check_forecasts(folder, pin, group)


def run(
    root: Path,
    trial: str,
    group: str,
    pin: str,
    unpaired: str,
    matched: str,
    workers: int,
) -> None:
    src = share_forecast.Sealed(root, trial, group, pin)
    jobs = [(root, trial, group, pin, unpaired, matched, t) for t in src.issues]
    if not 1 <= workers <= 6:
        raise ValueError("Worker count")
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(single, jobs))
    t, h, v = [np.concatenate([a[i] for a in rows]) for i in range(3)]
    region = np.concatenate([a[3] for a in rows]) if group in compare.CONTROLS else None
    weeks = (t + h) // 168 if group == "development" else t // 168
    out = {}
    for lo, hi in BANDS:
        ok = (h >= lo) & (h <= hi)
        totals = quality.boot(weeks[ok], v[ok])
        if np.any(totals[:, 0] <= 0):
            raise ValueError("No wet observations")
        ratios = totals[:, 1:] / totals[:, :1]
        result = {
            "maps": int(ok.sum()),
            "wet": int(totals[0, 0]),
            "log_gain": quality.summary(ratios),
            "delta_vs_primary": quality.summary(ratios - ratios[:, :1]),
        }
        if region is not None:
            result["same_site"] = compare.analyze(region[ok], t[ok])
        out[f"{lo}-{hi}"] = result
    report = {
        "trial": trial,
        "group": group,
        "forecast": pin,
        "unpaired": unpaired,
        "matched": matched,
        "outcomes": arrays.OUTCOMES[group],
        "r29a": compare.CONTROLS.get(group),
        "arms": ARMS,
        "order_for_same_site": ["r29a", *ARMS],
        "scores": out,
        "draws": quality.DRAWS,
        "script": digest(Path(__file__)),
    }
    LOG.info(
        "%s position score %s", group, freeze(src.folder / "locations.json", report)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial")
    ap.add_argument("group", choices=share_forecast.GROUPS)
    ap.add_argument("--pin", required=True)
    ap.add_argument("--unpaired", required=True)
    ap.add_argument("--matched", required=True)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    run(a.root, a.trial, a.group, a.pin, a.unpaired, a.matched, a.workers)
