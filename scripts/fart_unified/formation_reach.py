"""Audit each sealed dry-support forecast through the frozen drawing steps.

Measure original r29a coverage, predicted changes and the actual new map.
Never select a scene by its weather or extend an onset across two windows.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    allocation,
    arrays,
    budget,
    choices,
    compare,
    draft,
    forecast,
    formation,
    formation_maps,
    risk_maps,
    tendency,
    trio_score,
)

LOG = logging.getLogger(__name__)
ARMS = ("matched", *formation.MODES)
BANDS = ((16, 35), (36, 47), (48, 60), (36, 60))
KINDS = ("dry", "onset", "supported", "all")
NAMES = (
    "area",
    "r29a20",
    "weak_gate",
    "gain",
    "before_allocation",
    "after_allocation",
    "visible",
    "issued20",
    "newly_eligible",
    "removed_eligibility",
    "new20",
    "lost20",
    "new20_outside_parent",
)


def gates(
    row: choices.Pair, p: np.ndarray, density: np.ndarray, trend: np.ndarray
) -> tuple:
    """Maximize only the intensity proposal. Keep all forecast probability gates."""
    forecast.check(p)
    if p.shape != row.p.shape:
        raise ValueError("Unknown probability grid")
    cov = row.mask.reshape(-1, 32, 4, 32, 4).mean((2, 4), dtype="f")
    expanded = [draft.expand(a, m) for a, m in zip(p, row.mask, strict=True)]
    guide = [draft.guidance(a) for a in expanded]
    weak = np.stack([v[..., 0] > 0.10 for v in expanded])
    gain = np.stack([v[1][0] > 0 for v in guide])
    q = np.stack([v[0] for v in guide])
    local = np.stack(
        [
            compare.enlarge(a * prob[..., 1]) / np.maximum(compare.enlarge(a), 0.01)
            for a, prob in zip(cov, p, strict=True)
        ]
    )
    local = np.where(row.mask, local, 0).clip(0, 1)
    maximum = tendency.render_field(
        row.b, np.full_like(row.b, 80), q, density, trend, row.mask, row.h, "trend"
    )
    fixed, _ = allocation.resolve(
        row.b,
        maximum,
        local,
        allocation.regional(local, row.mask),
        row.mask,
        row.h,
        "fixed",
    )
    if np.any((fixed >= 20) & (maximum < 20)) or np.any(gain & ~weak):
        raise ValueError("Unknown stage")
    return weak, gain, maximum >= 20, fixed >= 20


def masks(
    y: np.ndarray, dry: np.ndarray, valid: np.ndarray, site: np.ndarray, h: np.ndarray
) -> np.ndarray:
    label = formation.supervision(y, dry, valid, h, site)
    ok = np.isfinite(y) & valid
    unsupported = ok & dry
    before = np.zeros_like(ok)
    before[1:] = ok[:-1] & (y[:-1] < 20)
    before[::3] = False
    groups = np.stack((unsupported, unsupported & before, ok & ~dry, ok), 1)
    if not np.array_equal(
        groups[:, [0, 1, 3]].sum((2, 3)), label[..., ::2].sum((1, 2))
    ):
        raise ValueError("Different support count")
    return np.stack((groups, groups & (y >= 20)[:, None]), axis=2)


def count(
    row: choices.Pair,
    dry: np.ndarray,
    base: np.ndarray,
    stage: tuple,
    output: np.ndarray,
    groups: np.ndarray,
) -> np.ndarray:
    row.validate(output)
    weak, gain, possible, ready = stage
    called = output >= 20
    before = row.m >= 20
    if (
        groups.shape != (len(row.h), len(KINDS), 2, 128, 128)
        or groups.dtype != bool
        or base.shape != row.b.shape
        or base.dtype != bool
        or any(v.shape != row.b.shape or v.dtype != bool for v in stage)
        or np.any((row.b >= 5) & dry)
        or np.any(row.mask & dry & called & ~ready)
    ):
        raise ValueError("Impossible dry forecast")
    arrays = (
        row.mask,
        row.b >= 20,
        weak,
        gain,
        possible,
        ready,
        output >= 5,
        called,
        ready & ~base,
        base & ~ready,
        called & ~before,
        before & ~called,
        called & ~before & ~base,
    )
    # Sum over the entire radar sample and again just over measured echoes.
    flat = groups.reshape(len(groups), -1, 128**2).astype("f")
    data = np.stack(arrays, axis=1).reshape(len(groups), len(NAMES), -1).astype("f")
    hits = (flat @ data.transpose(0, 2, 1)).astype("i8")
    return hits.reshape(len(groups), len(KINDS), 2, len(NAMES))


def evaluate(root: Path, g: str, pin: str) -> None:
    home, rec, cfg = formation_maps.lock(root, g, pin)
    parent = risk_maps.Parents(root, g)
    labels = arrays.receipt(root, g, "outcomes", arrays.OUTCOMES[g])
    models = {}
    for arm in formation.MODES:
        book = archive.read(home / arm / "receipt.json", rec["maps"][arm])
        if (
            archive.read(home / arm / "method.json", book["method"])
            != {**cfg, "name": arm, "reference": rec["method"]}
            or book["files"].keys() != rec["files"].keys()
        ):
            raise ValueError("Wrong map set")
        models[arm] = book
    rows = {}
    for j, t in enumerate(parent.issues, 1):
        row, wx = parent.get(t)
        if arrays.training_split(t, row.h) != (2024 if g == "extra" else 2025):
            raise ValueError("Invalid launch")
        _, dry = parent.parent.ref.aligned(t, row.s, row.h)
        _, prob = arrays.read_file(home, rec, t, "prob", (row.s, row.h))
        if prob.shape != (
            len(row.h),
            len(formation.MODES),
            32,
            32,
            len(formation.TARGETS),
        ):
            raise ValueError("Unknown initiation head")
        maps = [row.m] + [
            trio_score.additional(home / k, models[k], t, row) for k in formation.MODES
        ]
        density = budget.coverage(row.b, row.mask, 5.0)
        trend = tendency.support(wx)
        ready = gates(row, row.p.astype("f"), density, trend)
        _, y = arrays.read_file(
            root / "unified" / g / "outcomes", labels, t, "y", (row.s, row.h)
        )
        groups = masks(y, dry, row.mask, row.s, row.h)
        values = []
        for i, out in enumerate(maps):
            if i:
                p = formation.modify(
                    row.p, prob[:, i - 1, ..., 0].astype("f"), dry, row.mask
                )
                stage = gates(row, p, density, trend)
            else:
                stage = ready
            values.append(count(row, dry, ready[-1], stage, out, groups))
        obs = np.stack(values, 1)
        rows[str(t)] = np.stack(
            [obs[(row.h >= a) & (row.h <= b)].sum(0) for a, b in BANDS]
        )
        if j == 1 or j % 4 == 0:
            LOG.info("%s checked %s/%s", g, j, len(parent.issues))
    if set(rows) != set(rec["files"]):
        raise ValueError("Missing launches")
    totals = np.stack(list(rows.values())).sum(0)
    if (
        not np.array_equal(totals[1] + totals[2], totals[3])
        or (totals[..., 1, :] > totals[..., 0, :]).any()
    ):
        raise ValueError("Changed evidence")
    result = {
        "forecast": pin,
        "labels": arrays.OUTCOMES[g],
        "source": digest(Path(__file__)),
        "columns": NAMES,
        "populations": KINDS,
        "bands": BANDS,
        "arms": ARMS,
        "counts": ["measured", "wet"],
        "totals": totals.tolist(),
        "by_issue": {k: a.tolist() for k, a in rows.items()},
    }
    LOG.info("Reach %s", freeze(home / "reach.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("extra", "fit"))
    p.add_argument("maps")
    args = p.parse_args()
    evaluate(args.root, args.group, args.maps)
