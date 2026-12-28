"""Signed, directly paired tests isolating the effects of individual components.

Rerank both forecasts on the *same* coverage. A difference between their
individual equal-area scores relative to r29a need not have that property.
Use fixed r29a hits for matched timing comparisons. This diagnostic leaves
the operational acceptance criteria and primary reports unchanged.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision as decision
from scripts.fart_moisture import metrics, surface_scores
from scripts.fart_storm import archive, cases, displacement, product
from scripts.fart_unified import (
    daily,
    formation,
    satellite,
    timing_paths,
    timing_skill,
    train,
    window_maps,
)

LOG = logging.getLogger(__name__)
SPANS = ((0, 1), (1, 2), (0, 2))
NAMES = ("fss33", "detection", "csi", "false_per_1000", "far", "equal33", "hits_equal")


def trim(x: np.ndarray, k: int, area: np.ndarray) -> np.ndarray:
    """Exactly k eligible forecast cells, using the verification tie rule."""
    pos = np.flatnonzero((x >= 20) & area)
    if not 0 <= k <= len(pos):
        raise ValueError("Infeasible comparison")
    out = np.zeros_like(area)
    if k < len(pos):
        tie = (pos.astype("u8") * 2654435761) % 2**32
        pos = pos[np.lexsort((tie, -x.ravel()[pos]))[:k]]
    out.flat[pos] = True
    return out


def terms(y: np.ndarray, raw: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Standard scores for each forecast and recut scores on common counts."""
    if (
        y.shape != (128, 128)
        or any(v.shape != y.shape or not np.isfinite(v).all() for v in (raw, a, b))
        or np.isinf(y).any()
    ):
        raise ValueError("Invalid frame")
    present = np.isfinite(y)
    wet = y >= 20
    k = min(int(((v >= 20) & present).sum()) for v in (raw, a, b))
    result = np.zeros((2, 2, len(displacement.SCORES)), "d")
    for i, x in enumerate((a, b)):
        result[i, 0] = displacement.counts(wet, x >= 20, present)
        if k:
            result[i, 1] = displacement.counts(wet, trim(x, k, present), present)
    if np.any(result[:, 1, 2] != k) or not np.array_equal(
        result[0, 0, :2], result[1, 0, :2]
    ):
        raise ValueError("Unequal area or radar")
    return result


def tracking(
    first: np.ndarray, end: np.ndarray, base: np.ndarray, a: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Both forecasts are evaluated on every measured initial hit by r29a."""
    hit = (first >= 20) & (base >= 20) & np.isfinite(end)
    values = []
    for final in (False, True):
        ok = hit & ((end >= 20) == final)
        values.append([ok.sum(), (ok & (a >= 20)).sum(), (ok & (b >= 20)).sum()])
    return np.array(values, "i8")


def describe(rows: np.ndarray, ticks: np.ndarray) -> dict:
    if rows.shape != (len(ticks), 2, 2, 6) or np.any(
        rows[:, 0, 1, 2] != rows[:, 1, 1, 2]
    ):
        raise ValueError("Misaligned coverage")
    ids, boot = surface_scores.records(ticks, draws=8000)
    v = decision.combine(rows, ids, boot)
    _, _, _, hits, cross, energy = np.moveaxis(v[:, :, 1], -1, 0)
    n, wet, issued, h, c, e = np.moveaxis(v[:, :, 0], -1, 0)
    ratios = (
        metrics.ratio(c, e),
        metrics.ratio(h, wet),
        metrics.ratio(h, wet + issued - h),
        1000 * metrics.ratio(issued - h, n - wet),
        metrics.ratio(issued - h, issued),
        metrics.ratio(cross, energy),
        hits,
    )
    return {
        "weeks": boot.shape[1],
        "scenes": len(ticks),
        "cells": int(n[0, 0]),
        "observed": int(wet[0, 0]),
        "matched": int(v[0, 0, 1, 2]),
        **{key: decision.paired(x) for key, x in zip(NAMES, ratios, strict=True)},
    }


def fixed(rows: np.ndarray, ticks: np.ndarray) -> dict:
    if rows.shape != (len(ticks), 2, 3) or np.any(rows[:, :, 1:] > rows[:, :, :1]):
        raise ValueError("Incorrect timing support")
    ids, boot = surface_scores.records(ticks, draws=8000)
    v = decision.combine(rows, ids, boot)
    loss, stay = (metrics.ratio(a[:, 1:], a[:, :1]) for a in np.moveaxis(v, 1, 0))
    return {
        "weeks": boot.shape[1],
        "clear": int(v[0, 0, 0]),
        "continue": int(v[0, 1, 0]),
        "stale": decision.paired(loss),
        "retained": decision.paired(stay),
        "spread": decision.paired(stay - loss),
    }


def summarize(
    days: list, fields: list, periods: list, counts: list, split: bool
) -> dict:
    a = np.stack(fields)
    t = np.stack(counts)
    valid, lead, outside = np.array(days).T
    end, h, away, lag = np.array(periods).T
    result = {}
    for name in ("all", "separated") if split else ("all",):
        eligible = (
            outside.astype(bool) if name == "separated" else np.ones(len(a), bool)
        )
        known = away.astype(bool) if name == "separated" else np.ones(len(t), bool)
        result[name] = {}
        for label, late in (("earlier", False), ("late", True)):
            use = eligible & ((lead >= 36) == late)
            r = describe(a[use], valid[use])
            for hours in (1, 2):
                k = known & ((h >= 36) == late) & (lag == hours)
                r[f"fixed{hours}"] = fixed(t[k], end[k])
            result[name][label] = r
    return result


class Maps:
    """Only accept fully verified maps with matching score and issue inventories."""

    def __init__(self, root: Path, group: str, key: str, forecast: str, report: str):
        if group not in timing_paths.CENTER or not re.fullmatch(
            "[a-z][a-z0-9-]{0,48}", key
        ):
            raise ValueError("Development maps required")
        if key.startswith("init-"):
            if group == "triplets" or key[5:] not in formation.MODES:
                raise ValueError("No native experiment on this calendar")
            folder = train.folder(root, "formation") / group / key[5:]
        else:
            folder = window_maps.folder(root, group, key)
        self.folder = folder
        self.rec = archive.read(folder / "receipt.json", forecast)
        spec = archive.read(folder / "method.json", self.rec["method"])
        location = folder / "timing" if group == "triplets" else folder
        self.scores = archive.read(location / "report.json", report)
        if spec.get("group") != group or set(self.rec["files"]) != set(
            self.scores["files"]
        ):
            raise ValueError("Mismatched reports")
        self.seen = set()

    def read(
        self, t: int, site: np.ndarray, h: np.ndarray, b: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        path = self.folder / f"{t}.npz"
        if t in self.seen or digest(path) != self.rec["files"][str(t)]:
            raise ValueError("Unsealed or repeated forecast")
        with np.load(path, allow_pickle=False) as z:
            if (
                str(z["method"]) != self.rec["method"]
                or int(z["issue"]) != t
                or not np.array_equal(z["site"], site)
                or not np.array_equal(z["lead"], h)
                or not np.array_equal(z["mask"], mask)
            ):
                raise ValueError("Different issue, site or exposure")
            m = z["maps"]
        product.protect(
            m.reshape(-1, 3, 128, 128), b.reshape(-1, 3, 128, 128), mask, h[::3]
        )
        self.seen.add(t)
        return m


def validate(d: dict, report: dict, side: str) -> None:
    for key, bands in d.items():
        s = report if key == "all" else report["separate"]
        for label, obs in bands.items():
            v = s[label]
            for field in ("fss33", "detection", "csi", "false_per_1000", "far"):
                if not np.isclose(
                    obs[field][side],
                    v["thresholds"]["20"][field]["candidate"],
                    atol=2e-7,
                    rtol=1e-7,
                ):
                    raise ValueError("Unmatched comparison metric " + key + " " + field)
            for lag, k in ((1, "movement20"), (2, "two_hour20")):
                row = obs[f"fixed{lag}"]
                ref = v[k]["reference_hits"]
                for kind, denom in (("stale", "clear"), ("retained", "continue")):
                    if row[denom] != ref[kind]["eligible"] or not np.isclose(
                        row[kind][side], ref[kind]["candidate"]
                    ):
                        raise ValueError("Incorrect reference hit counts")


def run(root: Path, group: str, tag: str, params: list[str]) -> None:
    if not re.fullmatch("[a-z][a-z0-9-]{0,45}", tag) or len(params) != 2:
        raise ValueError("Need a pair")
    inputs = {}
    for arg in params:
        key, fore, report = arg.split("=")
        inputs[key] = [fore, report]
    if len(inputs) != 2:
        raise ValueError("Duplicate methods")
    m1, m2 = [Maps(root, group, k, *p) for k, p in inputs.items()]
    split = group == "triplets"
    rows, _ = timing_skill.read(root, group)
    ref = np.asarray(cases.launches(cases.load(root, "fit", satellite.PLANS["fit"])))
    ctrl = window_maps.folder(root, group, "centered")
    dates, frames, periods, counts = [], [], [], []
    for issue, h, y, b, _ in rows:
        with np.load(ctrl / f"{issue}.npz", allow_pickle=False) as z:
            sites, mask = z["site"], z["mask"]
        x1, x2 = [v.read(issue, sites, h, b, mask) for v in (m1, m2)]
        for i in range(0, len(h), 3):
            clock = issue + int(h[i + 2]) if split else issue
            far = int(daily.distant(issue + h[i : i + 3], ref).all())
            for j in range(i, i + 3):
                if np.isfinite(y[j]).any():
                    dates.append((clock, int(h[j]), far))
                    frames.append(terms(y[j], b[j], x1[j], x2[j]))
            for j, k in SPANS:
                if (np.isfinite(y[i + j]) & np.isfinite(y[i + k])).any():
                    periods.append((clock, int(h[i + k]), far, k - j))
                    counts.append(
                        tracking(y[i + j], y[i + k], b[i + j], x1[i + k], x2[i + k])
                    )
    if any(set(map(str, m.seen)) != set(m.rec["files"]) for m in (m1, m2)):
        raise ValueError("Incomplete calendar")
    data = summarize(dates, frames, periods, counts, split)
    validate(data, m1.scores, "reference")
    validate(data, m2.scores, "candidate")
    result = {
        "group": group,
        "order": list(inputs),
        "sources": inputs,
        "code": digest(Path(__file__)),
        "reference": timing_paths.CENTER[group],
        **data,
    }
    folder = root / "unified" / "component-effects" / group
    folder.mkdir(parents=True, exist_ok=True)
    LOG.info("Paired component %s", freeze(folder / f"{tag}.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=tuple(timing_paths.CENTER))
    ap.add_argument("tag")
    ap.add_argument("pair", nargs=2)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    run(a.root, a.group, a.tag, a.pair)
