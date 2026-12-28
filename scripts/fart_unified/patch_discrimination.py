"""Predeclared dry-cell discrimination diagnostics on frozen 6 km weather.

AUC compares a measured wet pixel to a measured clear pixel within the
same issue and lead. A second calculation also fixes the site. Use tied
ranks for the 3 km truth counts in each 12 km forecast patch, with identical
masks for all scores. This is descriptive and never fits or tunes a map.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    compare,
    formation,
    outcomes,
    patch_store,
    patches,
    satellite,
    transition_inputs,
)

LOG = logging.getLogger(__name__)
ORDER = ("point", "area", "maximum", "p90", "fraction")
SCOPES = ("same_site", "same_hour")
LABELS = ("dry", "new", "all")
BANDS = (("early", 13, 35), ("late", 36, 60))


def auc_terms(scores: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Return concordant and possible pairs using exact tie handling."""
    if (
        scores.ndim != 2
        or counts.ndim != 2
        or not len(scores)
        or counts.shape[0] != len(scores)
        or counts.shape[1] % 2
        or not np.isfinite(scores).all()
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
        or np.any(counts[:, ::2] < counts[:, 1::2])
    ):
        raise ValueError("Check conditional counts")
    w = counts[:, 1::2].astype("d")
    q = counts[:, ::2] - w
    total = w.sum(0) * q.sum(0)
    rows = np.zeros((len(total), scores.shape[1], 2), "d")
    if not total.any():
        return rows
    rows[..., 1] = total[:, None]
    keep = counts[:, ::2].max(1) > 0
    w, q = w[keep], q[keep]
    for i, a in enumerate(scores[keep].T):
        sort = np.argsort(a, kind="stable")
        v = a[sort]
        runs = np.r_[0, 1 + np.flatnonzero(v[1:] != v[:-1])]
        rain = np.add.reduceat(w[sort], runs, axis=0)
        clear = np.add.reduceat(q[sort], runs, axis=0)
        rows[:, i, 0] = (rain * (clear.cumsum(axis=0) - 0.5 * clear)).sum(0)
    return rows


def fields(x: np.ndarray) -> tuple:
    if x.ndim != 6 or x.shape[1:] != (5, 3, 32, 32, patches.WIDTH):
        raise ValueError("Native 6 km patch tensor required")
    now = x[:, 2:].reshape(-1, 3, 32, 32, patches.WIDTH)
    coverage = (now[..., -1] > 0).all(1)
    d = len(patches.DRIVERS)
    metrics = np.concatenate(
        (now[:, 0, :, :, :d], now[:, 1, :, :, :d], now[:, 2, :, :, d : 4 * d]), -1
    )
    return metrics, coverage


def count_groups(
    z: np.ndarray, counts: np.ndarray, leads: np.ndarray, by_site: bool
) -> np.ndarray:
    if z.shape[:-1] != counts.shape[:-1] or len(z) != len(leads):
        raise ValueError("Unpaired predictors")
    out = np.zeros((2, counts.shape[-1] // 2, z.shape[-1], 2), "d")
    for b, (_, lo, hi) in enumerate(BANDS):
        rows = (leads >= lo) & (leads <= hi)
        ids = np.arange(len(rows)) if by_site else leads
        for key in np.unique(ids[rows]):
            ii = (ids == key) & rows
            a = z[ii].reshape(-1, z.shape[-1])
            w = counts[ii].reshape(-1, counts.shape[-1])
            out[b] += auc_terms(a, w)
    return out


def calculate(
    root: Path, ref: compare.Reference, meta: dict, method: str, t: int
) -> tuple:
    group = ref.info["group"]
    site, h, base, dry = ref.load(t)
    p = root / "storm" / group / "labels" / f"{t}.npz"
    pin = meta["files"][str(t)]
    if digest(p) != pin:
        raise ValueError("Different radar")
    with np.load(p, allow_pickle=False) as a:
        archive.aligned(a, ref.info, t, meta["method"])
        y = a["y"].reshape(-1, 128, 128)
    path = patch_store.directory(root, group) / f"{t}.npz"
    info = patch_store.process(root, ref.info, method, t)
    with np.load(path, allow_pickle=False) as a:
        z, coverage = fields(a["x"])
    mask = np.stack([transition_inputs.geography(str(s)) for s in site])
    if np.any((base >= 5) & dry & mask):
        raise ValueError("Inconsistent zero-support flag")
    counts = formation.supervision(y, dry, mask, h, site) * coverage[..., None]
    results = np.stack([count_groups(z, counts, h, k == "same_site") for k in SCOPES])
    exposures = np.stack(
        [counts[(h >= lo) & (h <= hi)].sum((0, 1, 2)) for _, lo, hi in BANDS]
    )
    return (
        results,
        exposures,
        {**info, "targets": pin, "control": ref.meta["files"][str(t)]},
    )


def summary(tables: np.ndarray) -> dict:
    pooled = tables.sum(0)
    out = {}
    for i, scope in enumerate(SCOPES):
        out[scope] = {}
        for j, (band, _, _) in enumerate(BANDS):
            row = {}
            for k, kind in enumerate(LABELS):
                a = pooled[i, j, k].reshape(len(ORDER), len(patches.DRIVERS), 2)
                if (a[..., 1] <= 0).any():
                    raise ValueError("No wet/clear pairs")
                row[kind] = {
                    "pairs": int(a[0, 0, 1]),
                    "auc": (a[..., 0] / a[..., 1]).tolist(),
                }
            out[scope][band] = row
    return out


def run(root: Path, group: str, positions: list[int] | None) -> None:
    ref = compare.Reference(root, group)
    pin = outcomes.PINS[group]
    meta = archive.read(root / "storm" / group / "labels" / "receipt.json", pin)
    method = digest(patch_store.directory(root, group) / "method.json")
    if archive.read(
        patch_store.directory(root, group) / "method.json", method
    ) != patch_store.spec(root, ref.info):
        raise ValueError("Different physics summaries")
    tasks = patch_store.positions(cases.launches(ref.info), positions)
    tick = time.monotonic()
    rows = []
    for t in tasks:
        rows.append(calculate(root, ref, meta, method, t))
        LOG.info(
            "Native ranks %d/%d, %.1fs", len(rows), len(tasks), time.monotonic() - tick
        )
    tables, counts, files = zip(*rows, strict=True)
    out = patch_store.directory(root, group) / "diagnostics"
    out.mkdir(exist_ok=True)
    name = "all" if positions is None else "subset-" + "-".join(map(str, positions))
    result = freeze(
        out / f"{name}.json",
        {
            "group": group,
            "plan": satellite.PLANS[group],
            "labels": pin,
            "control": compare.CONTROLS[group],
            "columns": patches.DRIVERS,
            "methods": ORDER,
            "counts": LABELS,
            "bands": BANDS,
            "source": digest(Path(__file__)),
            "method": method,
            "issues": tasks,
            "files": {str(t): v for t, v in zip(tasks, files, strict=True)},
            "total": np.stack(counts).sum(0).tolist(),
            "table": summary(np.stack(tables)),
            "issue_terms": np.stack(tables).tolist(),
        },
    )
    LOG.info("Discrimination %s %s", name, result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=patch_store.GROUPS)
    ap.add_argument("--positions", type=int, nargs="+")
    a = ap.parse_args()
    run(a.root, a.group, a.positions)
