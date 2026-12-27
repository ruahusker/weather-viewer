"""Radar evaluation of the locked 12 versus 30 km precursor and r29.

Inspect the physics, the predicted echo coverage, and final simulated
reflectivity separately. Score only matching scans. Keep the two intensities
separate. Days, sites and hours are chosen in moist_tight without radar.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import (
    development,
    ingredients,
    moist_learn,
    moist_resolution,
    moist_verify,
    rain_fields,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_lifetime import scoring

LOG = logging.getLogger(__name__)
STATE = None
CASES = {"full": (0, 3), "contribution": (1, 3), "grid": (2, 3)}
SIGNALS = ("rain", "condensed", "mean_lift", "plume_energy", "p20", "p35")


def strongest(value: np.ndarray, w: np.ndarray, frac: float = 0.05) -> np.ndarray:
    """Allocate a fixed weighted area, sharing the final rank across ties."""
    if (
        w.shape != value.shape
        or not (0 < frac <= 1)
        or np.any(w < 0)
        or not np.isfinite(value).all()
    ):
        raise ValueError("Bad ranking")
    ids = np.argsort(-value, axis=None)
    weights = np.cumsum(w.ravel()[ids], dtype="d")
    target = weights[-1] * frac
    if not target:
        return np.zeros_like(w)
    threshold = value.ravel()[ids[np.searchsorted(weights, target)]]
    rank = value > threshold
    ties = value == threshold
    return w * (
        rank + ties * ((target - w[rank].sum(dtype="d")) / w[ties].sum(dtype="d"))
    )


def direct(
    physical: np.ndarray, p: np.ndarray, mask: np.ndarray, labels: np.ndarray
) -> dict:
    valid = mask & np.all(physical[..., -1] >= 0.99, axis=0)
    w = labels[..., 2] * valid
    data = np.concatenate([physical[..., [0, 1, 3, 7]], np.moveaxis(p, -2, 0)], axis=-1)
    zones = np.stack(
        [np.stack([strongest(s, w) for s in np.moveaxis(a, -1, 0)]) for a in data]
    )
    totals = np.einsum("nkij,ijt->nkt", zones, labels[..., :2])
    error = ((p - labels[..., None, :2]) ** 2 * w[..., None, None]).sum(
        (0, 1), dtype="d"
    )
    hourly = physical[..., 0]
    return {
        "valid": w.sum(dtype="d"),
        "hits": totals,
        "mse": error,
        "actual": (labels[..., :2] * w[..., None]).sum((0, 1), dtype="d"),
        "wet": (w * (hourly >= 0.10)).sum((1, 2), dtype="d"),
        "mean": (w * hourly).sum((1, 2), dtype="d"),
    }


def group_evidence(a: dict, which: np.ndarray) -> dict:
    d = np.eye(24)[a["group"][which]].T
    weight = d @ a["valid"][which]
    if not np.all(weight > 0):
        raise ValueError("Incomplete weather dates")
    r = np.random.default_rng(782).multinomial(24, [1 / 24] * 24, 8000)

    def mean(k: str, scalar: float = 1.0) -> list:
        return (a[k][which].sum(0) / weight.sum() / scalar).tolist()

    def paired(v: np.ndarray, scalar: float = 1.0) -> dict:
        t = np.einsum("di,ijk->djk", d, v[which])
        draws = np.einsum("rd,djk->rjk", r, t) / (r @ weight)[:, None, None] / scalar
        avg = t.sum(0) / weight.sum() / scalar
        return {
            "mean": avg.tolist(),
            "change": (avg[1] - avg[0]).tolist(),
            "interval": np.percentile(
                draws[:, 1] - draws[:, 0], [2.5, 97.5], axis=0
            ).T.tolist(),
        }

    return {
        "weighted_cells": float(weight.sum()),
        "maps": int(which.sum()),
        "mean_mm": mean("mean"),
        "wet_0p1mm": mean("wet"),
        "radar_fraction": mean("actual"),
        "coverage_mse": paired(a["mse"]),
        "radar_fraction_in_top_5_percent": {
            k: paired(a["hits"][:, :, j], 0.05) for j, k in enumerate(SIGNALS)
        },
    }


def upstream(a: dict) -> dict:
    result = {}
    for name, which in (("earlier", a["lead"] < 36), ("late", a["lead"] >= 36)):
        result[name] = group_evidence(a, which)
    return result


def stats(y: np.ndarray, x: np.ndarray, meta: dict, which: dict) -> dict:
    return {k: moist_verify.single(y, x[[i, j]], meta) for k, (i, j) in which.items()}


def sequence(rows: list, which: dict) -> dict:
    out = {}
    for k, (i, j) in which.items():
        ss = [x[3][k] for x in rows if x is not None]
        pp = []
        for t in range(0, len(rows), 3):
            for left, right in scoring.SPANS:
                u, v = rows[t + left], rows[t + right]
                if u is None or v is None:
                    continue
                pp.append(
                    moist_verify.pair(
                        (u[0], u[1][[i, j]], u[2]), (v[0], v[1][[i, j]], v[2])
                    )
                )
        out[k] = {
            **(scoring.pack(ss) if ss else {}),
            **(scoring.pack(pp, "pair_") if pp else {}),
        }
    return out


def combine(seq: list) -> dict:
    keys = set().union(*(a.keys() for a in seq))
    return {k: np.concatenate([x[k] for x in seq if k in x]) for k in sorted(keys)}


def setup(root: Path, tag: str, pin: str) -> None:
    global STATE
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    src = ingredients.source(root, 2025)
    folder = root / "moist" / tag / "forecast"
    if (
        digest(folder / "receipt.json") != pin
        or digest(src / "receipt.json") != moist_learn.BASE
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
    ):
        raise ValueError("Unsealed data")
    STATE = (
        folder,
        read(folder / "receipt.json"),
        src,
        read(src / "receipt.json"),
        development.read(root),
    )


def case(k: str) -> tuple:
    folder, rec, path, raw, obs = STATE
    z = rain_fields.read(folder / k, rec["files"][k], rec["method"])
    control = rain_fields.read(
        path / k,
        raw["files"][k],
        raw["manifest"],
        ("name", "lead", "offset", "support", "at", "base", "valid", "coarse"),
    )
    indexes = z["index"]
    n = len(indexes)
    if (
        not n
        or n % 3
        or z["maps"].shape != (n, 4, 128, 128)
        or not np.isfinite(z["maps"]).all()
        or not np.array_equal(control["offset"][indexes], np.tile([0, 1, 2], n // 3))
        or not np.array_equal(z["mask"], control["coarse"][indexes])
        or not np.array_equal(z["maps"][:, 0] >= 20, control["base"][indexes] >= 20)
        or not np.array_equal(
            z["group"],
            moist_learn.block(control["valid"][indexes] - control["lead"][indexes]),
        )
    ):
        raise ValueError("Broken alignment")
    rows = []
    evidence = []
    for j, idx in enumerate(indexes):
        row = {name: v[idx] for name, v in control.items()}
        t = int(row["valid"])
        y = obs.get((str(row["name"]), t))
        if y is None:
            rows.append(None)
            continue
        if np.any(np.isfinite(y) & ~row["support"]) or not np.isfinite(y).any():
            raise ValueError("Unexpected radar coverage")
        meta = scoring.metadata({**row, "primary": True})
        x = z["maps"][j]
        rows.append((y, x, meta, stats(y, x, meta, CASES)))
        d = direct(z["physical"][j], z["p"][j], z["mask"][j], moist_learn.aggregate(y))
        evidence.append(dict(**d, lead=int(row["lead"]), group=int(z["group"][j])))
    return sequence(rows, CASES), scoring.pack(evidence) if evidence else {}


def save_scores(dest: Path, k: str, a: dict) -> str:
    p = dest / (k + ".npz")
    if not p.exists():
        with p.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **a)
        p.with_suffix(".part").replace(p)
    with np.load(p, allow_pickle=False) as stored:
        if set(stored) != set(a) or any(
            not np.array_equal(stored[x], v) for x, v in a.items()
        ):
            raise ValueError("Metric drift")
    return digest(p)


def run(root: Path, pin: str, workers: int) -> None:
    folder = root / "moist/paired12/forecast"
    rec = read(folder / "receipt.json")
    method = read(folder / "method.json")
    if (
        digest(folder / "receipt.json") != pin
        or digest(folder / "method.json") != rec["method"]
        or method["code"] != digest(Path(moist_resolution.__file__))
        or method["arms"] != list(moist_resolution.ARM_NAMES)
        or rec["count"] != 3159
    ):
        raise ValueError("Different forecast")
    dest = folder.parent / "review"
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=setup, initargs=(root, "paired12", pin)
    ) as pool:
        cases = []
        for i, v in enumerate(pool.map(case, sorted(rec["files"]), chunksize=5), 1):
            cases.append(v)
            if i % 120 == 0:
                LOG.info("Verified %d files", i)
    direct_scores = combine([v for _, v in cases])
    results = {}
    for name in CASES:
        data = combine([z[name] for z, _ in cases])
        if (
            len(data["start"]) != len(direct_scores["valid"])
            or len(data["start"]) < 0.90 * 3159
        ):
            raise ValueError("Insufficient radar")
        card = moist_verify.summary(data)
        LOG.info("%s late %s", name, card["late"]["thresholds"]["20"]["fss33"])
        results[name] = {"scores": save_scores(dest, name, data), "card": card}
    LOG.info(
        "Completed %s",
        freeze(
            dest / "report.json",
            {
                "code": digest(Path(__file__)),
                "forecast": pin,
                "upstream": upstream(direct_scores),
                "direct": save_scores(dest, "direct", direct_scores),
                "results": results,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--receipt", required=True)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    a = p.parse_args()
    run(a.root, a.receipt, a.workers)
