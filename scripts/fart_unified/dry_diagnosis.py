"""Assess false coverage, proximity skill and filter losses in zero-support areas.

This is strictly a diagnostic. It never generates a map or sets a threshold
using radar. Inputs to the selection functions are signed forecasts only.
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
    arrays,
    compare,
    formation,
    formation_maps,
    history_maps,
    lagged,
    quality,
    trio_score,
    window_maps,
)

LOG = logging.getLogger(__name__)
CONTROL = "survival-constant"
PINS = {
    "extra": "d6d1ae58d6427b4ef78e16a4b8897e74c19bdc65efe552d7a235159634003f1b",
    "fit": "fc84b8b984c60ad12e4c0445cbe3b44a1b21026b992a5a3e641aac4bcaa320c0",
    "triplets": "a3e8225430d164409f6350e314113230808fb9ff757dc5a8b6d896bcb48dc8fe",
}
BANDS = ((16, 35), (36, 47), (48, 60), (36, 60))
RAW = (
    "raw",
    "strong",
    "group",
    "blended",
    "allocated",
    "lost_blend",
    "lost_allocation",
    "raw_only",
    "common",
    "comparison_only",
)
ISSUED = (
    "issued",
    "strong",
    "small",
    "group",
    "isolated",
    "near_core",
    "recent",
    "first",
    "isolated_first",
    "near_weak",
    "prior_weak",
)
NAMES = (
    "dry",
    "wet",
    "calls",
    "hits",
    "compared",
    "compared_hits",
    "local_expected",
    "onset_area",
    "onset_observed",
    "onset_calls",
    "onset_hits",
)


def box(x: np.ndarray, w: int) -> np.ndarray:
    """Count even at borders without duplicating a neighbor."""
    if w % 2 != 1 or w < 1 or x.dtype != bool or x.ndim != 2:
        raise ValueError("Need one boolean tile and an odd window")
    return cv2.boxFilter(
        x.astype("f"), -1, (w, w), normalize=False, borderType=cv2.BORDER_CONSTANT
    )


def proposed(
    raw: np.ndarray,
    phase: np.ndarray,
    valid: np.ndarray,
    final: np.ndarray,
    compare_to: np.ndarray,
) -> tuple:
    """Identify exactly where the issue stages lost or retained proposals."""
    if (
        raw.shape != valid.shape
        or phase.shape != valid.shape
        or final.shape != valid.shape
        or compare_to.shape != valid.shape
        or valid.dtype != bool
        or phase.dtype != np.uint8
        or not np.all(np.isfinite(raw))
        or np.any((raw != 0) & (raw < 5))
        or np.any(~valid & ((raw != 0) | (phase != 0)))
        or np.any(phase > 15)
    ):
        raise ValueError("Trace outside dry forecast area")
    a = raw >= 20
    b = (phase & 2) != 0
    c = (phase & 8) != 0
    if (
        np.any((b & (~a | (phase & 1 == 0))) | (c & (~b | (phase & 4 == 0))))
        or not np.array_equal(c, (final >= 20) & valid)
        or not np.array_equal((phase & 4) != 0, (final >= 5) & valid)
    ):
        raise ValueError("Trace disagrees with the forecast")
    d = compare_to >= 20
    return (
        a,
        raw >= 25,
        a & (box(a, 3) >= 4),
        b,
        c,
        a & ~b,
        b & ~c,
        a & ~d,
        a & d,
        valid & d & ~a,
    )


def issued(current: np.ndarray, old: np.ndarray, mask: np.ndarray) -> tuple:
    """Describe extent, intensity and prior support in the earlier control."""
    if (
        old.shape != (2, *current.shape)
        or old.dtype != np.uint8
        or mask.dtype != bool
        or mask.shape != current.shape
        or not np.all(np.isfinite(current[mask]))
    ):
        raise ValueError("Invalid forecast history")
    a = mask & (current >= 20)
    group = box(a, 3) >= 4
    nearby = box(a, 11)
    seen = (old != lagged.UNKNOWN).all(0)
    visible = (old != lagged.UNKNOWN) & (old >= 20)
    prior = (old != lagged.UNKNOWN) & (old >= 80)
    r = box(prior.any(0), 11) > 0
    weak = box(visible.any(0), 11) > 0
    first = a & seen & ~prior.any(0)
    return (
        a,
        mask & (current >= 25),
        a & ~group,
        a & group,
        a & (nearby < 6),
        a & r,
        a & prior.any(0),
        first,
        first & ~weak,
        a & weak & ~r,
        first & visible.any(0),
    )


def paired(
    dry: np.ndarray, y: np.ndarray, before: np.ndarray | None, calls: tuple
) -> np.ndarray:
    """Average nearby control wet fraction independently at each measured call.

    Control cells are other radar-covered dry locations in the 11 by 11 box
    that did not meet the selected rule. An isolated measured call with no
    possible control remains in the overall counts but not the matched pair.
    """
    if (
        dry.ndim != 2
        or dry.dtype != bool
        or y.shape != dry.shape
        or not calls
        or any((x.dtype != bool or x.shape != dry.shape) for x in calls)
        or (before is not None and before.shape != y.shape)
    ):
        raise ValueError("Mismatched calls")
    ok = dry & np.isfinite(y)
    wet = ok & (y >= 20)
    ready = (
        np.zeros_like(ok)
        if before is None
        else ok & np.isfinite(before) & (before < 20)
    )
    totals = int(ok.sum()), int(wet.sum())
    starts = int(ready.sum()), int((ready & wet).sum())
    values = []
    for c in calls:
        choose = c & ok
        available = ok & ~c
        n = int(choose.sum())
        nmatch = hitmatch = 0
        expected = 0.0
        if n:
            ix = np.nonzero(choose)
            count = box(available, 11)[ix]
            selected = count > 0
            hits = box(available & wet, 11)[ix]
            nmatch = int(selected.sum())
            hitmatch = int(wet[ix][selected].sum())
            expected = (hits[selected].astype("d") / count[selected]).sum()
        values.append(
            (
                *totals,
                n,
                int((choose & wet).sum()),
                nmatch,
                hitmatch,
                expected,
                *starts,
                int((choose & ready).sum()),
                int((choose & ready & wet).sum()),
            )
        )
    return np.array(values, "d")


def fractions(total: np.ndarray) -> dict:
    """Report paired differences by resampled valid week, retaining empty controls."""
    if (
        total.ndim != 2
        or total.shape[1] != len(NAMES)
        or np.any(total < 0)
        or not np.isfinite(total).all()
    ):
        raise ValueError("Invalid weekly counts")
    a = total.sum(0)
    out = dict(zip(NAMES, a.tolist(), strict=True))
    out["false"] = int(a[2] - a[3])
    out["precision"] = float(a[3] / a[2]) if a[2] else None
    out["recall"] = float(a[3] / a[1]) if a[1] else None
    out["top_week_calls"] = float(total[:, 2].max() / a[2]) if a[2] else None
    out["top_week_hits"] = float(total[:, 3].max() / a[3]) if a[3] else None
    out["weeks_with_calls"] = int((total[:, 2] > 0).sum())
    out["weeks_with_hits"] = int((total[:, 3] > 0).sum())
    out["onset_precision"] = float(a[10] / a[9]) if a[9] else None
    if a[4] > 0:
        ids = np.arange(len(total))
        v = quality.boot(ids, total[:, 4:7])
        excess = v[:, 1] - v[:, 2]
        have = v[:, 0] > 0
        vals = excess[have] / v[have, 0]
        out.update(
            local_lift=float(vals[0]),
            interval=np.quantile(vals[1:], [0.025, 0.975]).tolist()
            if len(vals) > 1
            else None,
            paired_resamples=int(have.sum() - 1),
        )
    return out


def summarize(
    table: np.ndarray, hours: np.ndarray, valid: np.ndarray, keys: tuple
) -> dict:
    if (
        hours.shape != valid.shape
        or table.shape != (len(hours), len(keys), len(NAMES))
        or np.any(hours < 13)
        or np.any(hours > 60)
    ):
        raise ValueError("Unmatched validation roster")
    out = {}
    for lo, hi in BANDS:
        use = (hours >= lo) & (hours <= hi)
        weeks, idx = np.unique(valid[use] // 168, return_inverse=True)
        values = np.zeros((len(weeks), len(keys), len(NAMES)), "d")
        np.add.at(values, idx, table[use])
        out[f"{lo}-{hi}"] = {
            "weeks": weeks.tolist(),
            "by_week": values.tolist(),
            "summary": {k: fractions(values[:, i]) for i, k in enumerate(keys)},
        }
    return out


def trace(path: Path, rec: dict, row, arm: str) -> tuple:
    folder = path / arm
    meta = archive.read(folder / "receipt.json", rec["maps"][arm])
    final = trio_score.additional(folder, meta, row.t, row)
    file = folder / "before" / f"{row.t}.npz"
    if digest(file) != rec["proposals"][arm][str(row.t)]:
        raise ValueError("Unregistered generator trace")
    with np.load(file, allow_pickle=False) as z:
        if (
            int(z["issue"]) != row.t
            or str(z["method"]) != meta["method"]
            or str(z["arm"]) != arm
            or not np.array_equal(z["site"], row.s)
            or not np.array_equal(z["lead"], row.h)
        ):
            raise ValueError("Mismatched trace")
        return z["raw"], z["phase"], final


def process(root: Path, g: str, pin: str | None) -> str:
    if g not in compare.CONTROLS:
        raise ValueError("Requires development launches")
    cv2.setNumThreads(1)
    reader = history_maps.Forecasts(root, g)
    parent = window_maps.folder(root, g, CONTROL)
    baseline = archive.read(parent / "receipt.json", PINS[g])
    labels = arrays.receipt(root, g, "outcomes", arrays.OUTCOMES[g])
    arms = formation.MODES if pin else (CONTROL,)
    keys = RAW if pin else ISSUED
    hours, times = [], []
    records = {k: [] for k in arms}
    if pin:
        folder, rec, _ = formation_maps.lock(root, g, pin)
    for j, t in enumerate(reader.issues, 1):
        row, prior = reader.get(t)
        row.m = trio_score.additional(parent, baseline, t, row)
        b, dry = reader.ref.aligned(t, row.s, row.h)
        if not np.array_equal(b, row.b) or dry.dtype != bool:
            raise ValueError("Unexpected dry reference")
        _, y = arrays.read_file(
            root / "unified" / g / "outcomes", labels, t, "y", (row.s, row.h)
        )
        hours.extend(row.h)
        times.extend(t + row.h)
        for arm in arms:
            if pin:
                raw, phase, final = trace(folder, rec, row, arm)
            for i, h in enumerate(row.h):
                keep = dry[i] & row.mask[i] & (h >= 16)
                if i % 3 and (row.h[i - 1] != h - 1 or row.s[i - 1] != row.s[i]):
                    raise ValueError("Discontinuous radar verification")
                if pin:
                    selections = proposed(raw[i], phase[i], keep, final[i], row.m[i])
                else:
                    selections = issued(row.m[i], prior[i], row.mask[i])
                measured = paired(keep, y[i], y[i - 1] if i % 3 else None, selections)
                records[arm].append(measured)
        LOG.info("Scored %d/%d", j, len(reader.issues))
    report = {
        k: summarize(np.array(v), np.array(hours), np.array(times), keys)
        for k, v in records.items()
    }
    area = root / "unified" / "dry-diagnosis"
    area.mkdir(exist_ok=True)
    name = f"{g}-" + ("raw" if pin else "comparison")
    return freeze(
        area / (name + ".json"),
        {
            "code": digest(Path(__file__)),
            "formation": pin,
            "control": PINS[g],
            "earlier": history_maps.PRIOR[g],
            "base": compare.CONTROLS[g],
            "labels": arrays.OUTCOMES[g],
            "keys": list(keys),
            "scores": report,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=compare.CONTROLS)
    p.add_argument("--proposals")
    a = p.parse_args()
    LOG.info("Dry diagnosis %s", process(a.root, a.group, a.proposals))
