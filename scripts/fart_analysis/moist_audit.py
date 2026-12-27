"""Independently recount the final 2025 development forecasts.

Use integer summed-area tables, the sealed predictions and the original Level II
data. No threshold tuning. Verify registered totals and re-evaluate actual lead
subsets and longest-lead forecasts to test sensitivity to repeated weather.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis import (
    cell_metrics,
    development,
    ingredients,
    moist_context,
    moist_learn,
    rain_fields,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read

LOG = logging.getLogger(__name__)
FORECAST = "f87e9fb11ace400bf134226f1df05f94841ef3ae6af6895eb65c2ee135eec536"
REVIEW = "105f65fb6e03d3964124791e6c362116114ca1f0a7e36e51a1997b051d868084"


def box(x: np.ndarray) -> np.ndarray:
    t = np.pad(x, ((0, 0), (6, 5), (6, 5))).cumsum(1, dtype="i4").cumsum(2, dtype="i4")
    return t[:, 11:, 11:] - t[:, :-11, 11:] - t[:, 11:, :-11] + t[:, :-11, :-11]


def counts(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    keep = np.isfinite(y)
    wet = keep & (y >= 20)
    issued = (p >= 20) & keep
    raw = box(np.concatenate([keep[None], wet[None], issued]))
    valid = keep & (raw[0] >= 109)
    frac = raw[1:, valid] / raw[0, valid]
    return np.stack(
        [
            np.full(len(p), keep.sum()),
            np.full(len(p), wet.sum()),
            (issued & wet).sum((1, 2)),
            (issued & ~wet).sum((1, 2)),
            (2 * frac[0] * frac[1:]).sum(1),
            (frac[0] ** 2 + frac[1:] ** 2).sum(1),
        ],
        axis=-1,
    )


def transitions(
    y0: np.ndarray, y1: np.ndarray, p0: np.ndarray, p1: np.ndarray
) -> np.ndarray:
    hit = (y0 >= 20) & np.isfinite(y0) & np.isfinite(y1) & (p0[0] >= 20)
    result = []
    for j in (1, 2):
        keep = hit & (p0[j] >= 20)
        result.append(
            [
                [
                    np.count_nonzero(k),
                    np.count_nonzero(k & (p1[0] >= 20)),
                    np.count_nonzero(k & (p1[j] >= 20)),
                ]
                for k in (keep & (y1 < 20), keep & (y1 >= 20))
            ]
        )
    return np.asarray(result)


def summarize(x: np.ndarray) -> dict:
    n, y, h, f, num, den = x.sum(0).T
    return {
        "maps": len(x),
        "cells": int(n[0]),
        "wet": int(y[0]),
        "hits": h.astype(int).tolist(),
        "false": f.astype(int).tolist(),
        "false_per_1000": (1000 * f / (n - y)).tolist(),
        "far": (f / (f + h)).tolist(),
        "fss": (num / den).tolist(),
        "detection": (h / y).tolist(),
    }


def run(root: Path) -> None:
    base = root / "moist/storm"
    path = base / "forecast"
    rec = read(path / "receipt.json")
    dst = base / "review"
    review = read(dst / "report.json")
    original = ingredients.source(root, 2025)
    source = read(original / "receipt.json")
    if (
        digest(path / "receipt.json") != FORECAST
        or digest(dst / "report.json") != REVIEW
        or review["forecast"] != FORECAST
        or digest(original / "receipt.json") != moist_learn.BASE
        or set(rec["files"]) != set(source["files"])
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
    ):
        raise ValueError("Unsealed audit")
    radar = development.read(root)
    ids = []
    boxes = []
    change = np.zeros(4, dtype="i8")
    shifts = np.zeros(2, dtype="i8")
    tracked = np.zeros((2, 2, 2, 2, 3), dtype="i8")
    early = 0
    for k, h in sorted(rec["files"].items()):
        x = rain_fields.read(path / k, h, rec["method"], ("maps",))["maps"]
        a = rain_fields.read(
            original / k,
            source["files"][k],
            source["manifest"],
            ("base", "valid", "name", "offset", "lead", "support"),
        )
        first = x[:, 0]
        if (
            len(first) != len(a["valid"])
            or not np.isfinite(x).all()
            or np.any((x >= 5) & ~a["support"][:, None])
        ):
            raise ValueError("Forecast mask")
        for j, z in enumerate((5, 20, 35, 45)):
            change[j] += np.count_nonzero((first >= z) != (a["base"] >= z))
        if not np.all(
            np.where(x >= 35, x, -1.0) == np.where(x[:, :1] >= 35, x[:, :1], -1.0)
        ):
            raise ValueError("Protected pixels changed")
        short = a["lead"] <= 15
        early += int(short.sum())
        if not np.all(x[short] == x[short, :1]):
            raise ValueError("Short lead drift")
        for i, (s, t, l, off) in enumerate(
            zip(a["name"], a["valid"], a["lead"], a["offset"], strict=True)
        ):
            y = radar.get((str(s), int(t)))
            if y is None:
                continue
            ids.append((str(s), int(t), int(l)))
            boxes.append(counts(y, x[i]))
            if (x[i, 0] >= 35).any():
                pts = [cell_metrics.peaks(z, np.isfinite(y), 35) for z in x[i]]
                for j in (1, 2):
                    shifts[j - 1] += not np.array_equal(pts[0], pts[j])
            for span in range(1, int(off) + 1):
                if (
                    a["name"][i - span] != s
                    or a["lead"][i - span] != l - span
                    or a["valid"][i - span] != t - span
                ):
                    raise ValueError("Time order")
                before = radar.get((str(s), int(t - span)))
                if before is not None:
                    tracked[int(l >= 36), span - 1] += transitions(
                        before, y, x[i - span], x[i]
                    )
    if len(ids) != 11454 or len(set(ids)) != len(ids) or change[1]:
        raise ValueError("Drift")
    s, t, h = map(np.array, zip(*ids, strict=True))
    totals = np.stack(boxes)
    results = {}
    for label, low, high in (
        ("earlier", 13, 35),
        ("late", 36, 60),
        ("F13-23", 13, 23),
        ("F24-35", 24, 35),
        ("F36-47", 36, 47),
        ("F48-60", 48, 60),
    ):
        take = (h >= low) & (h <= high)
        once = moist_context.unique(s, t, h, take)
        stats = summarize(totals[take])
        results[label] = {"all": stats, "longest": summarize(totals[once])}
        if label in ("earlier", "late"):
            for j, name in enumerate(("learned", "guided")):
                reference = review["results"][name]["card"][label]
                score = reference["thresholds"]["20"]
                for pos, arm in ((0, "reference"), (j + 1, "candidate")):
                    if (
                        stats["hits"][pos] != score["counts"]["hit"][int(pos != 0)]
                        or stats["false"][pos]
                        != score["counts"]["false"][int(pos != 0)]
                        or abs(stats["fss"][pos] - score["fss33"][arm]) > 1.0e-6
                    ):
                        raise ValueError("Score discrepancy")
                for span, key in enumerate(("movement20", "two_hour20")):
                    for z, item in enumerate(("stale", "retained")):
                        n, a1, b1 = tracked[int(label == "late"), span, j, z]
                        if (
                            abs((b1 - a1) / n - reference[key][item]["change"])
                            > 1.0e-10
                        ):
                            raise ValueError("Transition discrepancy")
        LOG.info("%s all %s", label, stats["fss"])
    LOG.info(
        "Audit %s",
        freeze(
            dst / "audit.json",
            {
                "forecast": FORECAST,
                "report": REVIEW,
                "code": digest(Path(__file__)),
                "methods": ["r29", "weather", "with physics"],
                "checks": results,
                "pre15_maps": early,
                "protected_pixel_changes": 0,
                "rebatched_reference_changes_5_20_35_45": change.tolist(),
                "maps_with_different_smoothed_peak_lists": shifts.tolist(),
                "pairs_order": [
                    "earlier then late",
                    "one then two hours",
                    "weather then physics",
                    "cleared then active",
                    "total then reference and proposed still wet",
                ],
                "pairs": tracked.tolist(),
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
