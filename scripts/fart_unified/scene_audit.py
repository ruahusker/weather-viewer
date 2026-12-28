"""Measure missing systems by radar scene and bind examples to the development scores.

In each tile compare threshold counts over the same measured cells with
counts over the full valid forecast area. A missing scan is never a clear cell.
For audit figures only, show fixed deciles of scene FSS change where both
the observed area and at least one forecast have enough 20 dBZ support.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import metrics
from scripts.fart_storm import archive
from scripts.fart_unified import (
    arrays,
    compare,
    dry_diagnosis,
    history_maps,
    trio_score,
    window_maps,
)

LOG = logging.getLogger(__name__)
SCORES = {
    "extra": "73cac3b2b051eeabb98bf85d0e8f4b026fc13f703f4ba641ac866b659ff510f3",
    "fit": "1b13abfce6623efba301b3af94355a75258b1644282221874ea7447d3823ed59",
}
MINIMUM = 121
LEVELS = (5, 10, 15, 20)
LEADS = ((16, 35), (36, 47), (48, 60), (36, 60))


class Calendar:
    def __init__(self, root: Path, group: str) -> None:
        if group not in SCORES:
            raise ValueError("Development dates only")
        self.path = window_maps.folder(root, group, dry_diagnosis.CONTROL)
        self.label_path = root / "unified" / group / "outcomes"
        self.scores = archive.read(self.path / "report.json", SCORES[group])
        self.reader = history_maps.Forecasts(root, group)
        self.rec = archive.read(self.path / "receipt.json", dry_diagnosis.PINS[group])
        self.labels = arrays.receipt(root, group, "outcomes", arrays.OUTCOMES[group])
        expected = set(map(str, self.reader.issues))
        if any(
            set(v["files"]) != expected for v in (self.scores, self.rec, self.labels)
        ):
            raise ValueError("Different calendars")

    def data(self, t: int) -> tuple:
        row, _ = self.reader.get(t)
        row.m = trio_score.additional(self.path, self.rec, t, row)
        b, dry = self.reader.ref.aligned(t, row.s, row.h)
        if not np.array_equal(b, row.b):
            raise ValueError("Different reference")
        _, y = arrays.read_file(self.label_path, self.labels, t, "y", (row.s, row.h))
        if np.any(np.isfinite(y) & ~row.mask):
            raise ValueError("Inconsistent footprint")
        keep = np.flatnonzero(np.isfinite(y).any((1, 2)))
        path = self.path / "verification" / f"{t}.npz"
        if digest(path) != self.scores["files"][str(t)]["sha"]:
            raise ValueError("Modified scene scores")
        with np.load(path, allow_pickle=False) as z:
            if not (
                np.array_equal(z["site"], row.s[keep])
                and np.array_equal(z["base"], row.h[keep])
                and np.all(z["start"] == t)
                and np.array_equal(z["valid"], t + row.h[keep])
            ):
                raise ValueError("Different radar issue")
            fields = z["scores"][:, :, 1]
        return row, dry, y, keep, fields


def describe(
    y: np.ndarray, valid: np.ndarray, dry: np.ndarray, x: np.ndarray, scores: np.ndarray
) -> dict:
    ok = np.isfinite(y) & valid
    observed = (y >= 20) & ok
    if (
        x.shape != (2, *y.shape)
        or dry.dtype != bool
        or dry.shape != valid.shape
        or not ok.any()
        or not np.isfinite(x[:, valid]).all()
        or np.any((x[0] >= 5) & dry & valid)
    ):
        raise ValueError("Wrong support or forecasts")
    calls = (x >= 20) & ok
    n = int(observed.sum())
    for i, a in enumerate(calls):
        if not np.array_equal(
            scores[i, :4], [ok.sum(), n, a.sum(), (a & observed).sum()]
        ):
            raise ValueError("Different scene counts")
    values = metrics.ratio(scores[:, 4], scores[:, 5])
    eligible = n >= MINIMUM and np.isfinite(values).all()
    return {
        "observed": n,
        "eligible": bool(eligible),
        "dry_hits": int((dry & observed).sum()),
        "cells": int(ok.sum()),
        "gap": int((valid & ~ok).sum()),
        "measured": [((x >= v) & ok).sum((1, 2)).tolist() for v in LEVELS],
        "entire": [((x >= v) & valid).sum((1, 2)).tolist() for v in LEVELS],
        "fss": [float(v) if np.isfinite(v) else None for v in values],
        "delta": float(values[1] - values[0]) if eligible else None,
    }


def summarize(rows: list) -> dict:
    events = [s for s in rows if s["observed"] >= MINIMUM]
    common = [s for s in events if max(s["measured"][-1]) == 0]
    counts = {}
    for k in ("measured", "entire"):
        counts[k] = {}
        for j, level in enumerate(LEVELS):
            active = np.array([s[k][j] for s in common], "i8").reshape(-1, 2) > 0
            counts[k][str(level)] = {
                "active": active.sum(0).tolist(),
                "neither": int((~active.any(1)).sum()),
            }
    return {
        "frames": len(rows),
        "events": len(events),
        "neither": len(common),
        "support": counts,
        "observed": sum(s["observed"] for s in events),
        "missed": sum(s["observed"] for s in common),
        "dry_missed": sum(s["dry_hits"] for s in common),
        "candidate_only": sum(
            a == 0 and b > 0 for a, b in (s["measured"][-1] for s in events)
        ),
        "base_only": sum(
            a > 0 and b == 0 for a, b in (s["measured"][-1] for s in events)
        ),
    }


def select(rows: list) -> dict:
    wet = [r for r in rows if r["eligible"] and r["lead"] >= 36]
    active = sorted(
        [r for r in wet if max(r["measured"][-1]) >= MINIMUM],
        key=lambda r: (r["delta"], r["issue"], r["site"], r["lead"]),
    )
    missing = sorted(
        [r for r in wet if max(r["measured"][-1]) == 0],
        key=lambda r: (r["observed"], r["issue"], r["site"], r["lead"]),
    )
    if not active or not missing:
        raise ValueError("Need both forecast classes")
    return {
        "active": len(active),
        "missed": len(missing),
        "examples": [
            *[active[round(q * (len(active) - 1))] for q in (0.1, 0.5, 0.9)],
            missing[len(missing) // 2],
        ],
    }


def run(root: Path, g: str) -> str:
    cv2.setNumThreads(1)
    reader = Calendar(root, g)
    home = root / "unified" / "scenes"
    home.mkdir(exist_ok=True)
    sig = freeze(
        home / f"{g}-method.json",
        {
            "group": g,
            "code": digest(Path(__file__)),
            "scores": SCORES[g],
            "prior": compare.CONTROLS[g],
            "candidate": dry_diagnosis.PINS[g],
            "labels": arrays.OUTCOMES[g],
            "minimum": MINIMUM,
            "levels": list(LEVELS),
            "observed_threshold": 20,
        },
    )
    out = []
    for j, t in enumerate(reader.reader.issues, 1):
        r, d, y, ids, stats = reader.data(t)
        for i, s in zip(ids, stats, strict=True):
            if r.h[i] < 16:
                continue
            info = describe(y[i], r.mask[i], d[i], np.stack((r.b[i], r.m[i])), s)
            out.append({"issue": t, "site": str(r.s[i]), "lead": int(r.h[i]), **info})
        if j % 6 == 0:
            LOG.info("%s %d/%d launches", g, j, len(reader.reader.issues))
    bands = {
        f"{lo}-{hi}": summarize([s for s in out if lo <= s["lead"] <= hi])
        for lo, hi in LEADS
    }
    return freeze(
        home / f"{g}.json", {"method": sig, "bands": bands, "rows": out, **select(out)}
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=SCORES)
    a = p.parse_args()
    LOG.info("Scenes %s", run(a.root, a.group))
