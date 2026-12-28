"""Rank 6 km forcing on initially correct cells at fixed r29a wet counts.

A scene with a handful of comparable cells receives the same AUC weight as
one with a large storm. Counts still measure individual hits. Ground truth
is used only by the existing verification routines. Features use 12 km
blocks, so each 4 by 4 block of 3 km cells has tied physical scores.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import (
    compare,
    opportunities,
    patch_store,
    timing_paths,
    timing_skill,
)

LOG = logging.getLogger(__name__)
CANDIDATES = ("rh_point", "rh_peak", "rh_change", "lift_change", "convergence_change")
NAMES = timing_skill.BASE + CANDIDATES + ("rotated_change",)


def ranks(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Strict monotone scaling for rank-only comparisons. Missing data tie."""
    if (
        scores.shape != (*valid.shape, len(opportunities.SIGNALS))
        or valid.shape != (32, 32)
        or valid.dtype != bool
        or not np.isfinite(scores).all()
        or np.max(abs(scores)) > 10.01
    ):
        raise ValueError("Invalid ending state")
    selected = np.moveaxis(
        scores[..., [opportunities.SIGNALS.index(c) for c in CANDIDATES]], -1, 0
    )
    source = selected[CANDIDATES.index("rh_change")]
    reverse = np.where(valid[::-1, ::-1], source[::-1, ::-1], source)
    part = np.concatenate((selected, reverse[None]))
    # No fabricated dBZ or probability. Remove calibration fields from the
    # common ranking report because these scores have no probability meaning.
    fields = np.where(valid, part, 0).astype("d") / 32 + 0.5
    return fields.repeat(4, 1).repeat(4, 2)


def scores_for_issue(
    pool: patch_store.Source,
    ref: compare.Reference,
    t: int,
    h: np.ndarray,
    b: np.ndarray,
) -> tuple:
    sites, leads, control, _ = ref.load(t)
    if not np.array_equal(h, leads) or not np.array_equal(control, b, equal_nan=True):
        raise ValueError("Reference changed")
    z, valid = opportunities.signals(pool.read(t, sites, h))
    return z[2::3], valid[2::3]


def summarize(values: np.ndarray, ticks: np.ndarray, card: dict) -> dict:
    out = {}
    for j, k in enumerate(timing_skill.STRATA):
        data = values[:, j]
        r = timing_skill.describe(data, ticks, NAMES)
        for name in NAMES[len(timing_skill.BASE) :]:
            if name in r["methods"]:
                method = r["methods"][name]
                for field in ("brier", "mean", "brier_vs_initial"):
                    method.pop(field, None)
        by_issue = {}
        for t in np.unique(ticks):
            x = data[ticks == t].sum(0)
            by_issue[str(int(t))] = x[:, :6].tolist()
        r["issue_totals"] = by_issue
        out[k] = r
    for field, kind in (("wet", "retained"), ("clear", "stale")):
        if out["common"][field] != card[kind]["eligible"]:
            raise ValueError("Unmatched initial cells")
    return out


def run(root: Path, group: str, pin: str) -> None:
    pool = patch_store.Source(root, group, pin)
    ref = compare.Reference(root, group)
    views, card = timing_skill.read(root, group)
    data, clocks = [], []
    covered = total = 0
    for t, h, y, b, c in views:
        zs, v = scores_for_issue(pool, ref, t, h, b)
        for j, i in enumerate(range(0, len(h), 3)):
            sl = slice(i, i + 3)
            end = int(h[i + 2])
            common = (y[i] >= 20) & (b[i] >= 20) & (c[i] >= 20) & np.isfinite(y[i + 2])
            total += int(common.sum())
            covered += int((common & v[j].repeat(4, 0).repeat(4, 1)).sum())
            clocks.append((t, end))
            fields = (
                ranks(zs[j], v[j])
                if common.any()
                else np.zeros((len(NAMES) - 2, 128, 128), "f")
            )
            data.append(timing_skill.measure(y[sl], b[sl], c[sl], end, fields))
    a = np.stack(data)
    issue, h = np.asarray(clocks).T
    if int(a[:, 0, 0, 0].sum()) != total or not total:
        raise ValueError("Incorrect population")
    rows = {
        "group": group,
        "pool": pin,
        "maps": timing_paths.CENTER[group],
        "names": NAMES,
        "method": digest(Path(__file__)),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (opportunities, compare, patch_store, timing_paths, timing_skill)
        },
        "covered": covered,
        "total": total,
        "columns": timing_skill.COLUMNS[:6],
    }
    for name, sel in (("earlier", h < 36), ("late", h >= 36)):
        rows[name] = summarize(a[sel], issue[sel], card[name]["two_hour20"])
    dest = pool.folder / "diagnostics"
    dest.mkdir(exist_ok=True)
    LOG.info(
        "Fixed coverage %s %d/%d %s",
        group,
        covered,
        total,
        freeze(dest / "survival.json", rows),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=patch_store.GROUPS)
    parser.add_argument("pool")
    args = parser.parse_args()
    run(args.root, args.group, args.pool)
