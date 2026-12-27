"""Matched reflectivity scores and paired uncertainty grouped by weather week."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.moisture_echo import THRESHOLDS

TOTALS = (
    "cells",
    "observed",
    "issued",
    "hits",
    "cross33",
    "scale33",
    "cross99",
    "scale99",
    "miss_empty",
    "found_empty",
    "false_empty",
    "direct_new",
    "direct_false",
    "measured_edges",
    "forecast_edges",
    "boxes33",
    "boxes99",
)
SCORES = (
    "fss33",
    "fss99",
    "csi",
    "detection",
    "far",
    "bias",
    "edges",
    "precision_new",
    "recovery",
)
LEVELS = np.asarray(THRESHOLDS, np.float32)
BIN_EDGES = np.array(
    [0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.0], np.float32
)


def largest_echo(measured: np.ndarray) -> int:
    """The largest 8-connected 20 dBZ feature in the radar footprint."""
    mask = np.isfinite(measured) & (measured >= 20.0)
    n, _, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0


def reliability(probabilities: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Keep independent denominators, probability totals and observed events per bin."""
    if (
        probabilities.ndim != 2
        or probabilities.shape[1] != 4
        or target.shape != probabilities.shape
        or not np.isfinite(probabilities).all()
        or probabilities.min() < -1.0e-6
        or probabilities.max() > 1.000001
    ):
        raise ValueError("Invalid reliability inputs")
    p = probabilities.clip(0, 1)
    bins = len(BIN_EDGES) - 1
    idx = (
        np.searchsorted(BIN_EDGES[1:-1], p, side="right") + np.arange(4) * bins
    ).ravel()
    return np.stack(
        [
            np.bincount(idx, weights=w, minlength=4 * bins).reshape(4, bins)
            for w in (None, p.ravel(), target.ravel())
        ],
        axis=-1,
    )


def count(mask: np.ndarray) -> np.ndarray:
    return np.count_nonzero(mask, axis=(0, 1))


def box(values: np.ndarray, size: int) -> np.ndarray:
    return cv2.boxFilter(
        values.astype(np.float32),
        -1,
        (size, size),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )


class Match:
    """Measured support and reference are fixed across all candidates."""

    def __init__(self, truth: np.ndarray, reference: np.ndarray) -> None:
        self.valid = ok = np.isfinite(truth)
        if not ok.any() or not np.isfinite(reference[ok]).all():
            raise ValueError("Missing or unmatched reference")
        self.target = y = (truth[..., None] >= LEVELS) & ok[..., None]
        self.ref = (reference[..., None] >= LEVELS) & ok[..., None]
        self.observed = count(y)
        self.edges_y = self.edges(y)
        self.n = int(ok.sum())
        self.boxes = {}
        for width in (11, 33):
            area = box(ok, width)
            keep = ok & (area >= 0.90 * width**2)
            divisor = area[keep, None]
            frac = box(y, width)[keep] / divisor
            self.boxes[width] = (keep, divisor, frac)
        self.empty = (box(self.ref, 11) == 0) & self.boxes[11][0][..., None]
        self.lost = count(self.empty & self.target)

    def edges(self, field: np.ndarray) -> np.ndarray:
        row = self.valid[:-1] & self.valid[1:]
        col = self.valid[:, :-1] & self.valid[:, 1:]
        return count((field[:-1] != field[1:]) & row[..., None]) + count(
            (field[:, :-1] != field[:, 1:]) & col[..., None]
        )

    def score(self, forecast: np.ndarray) -> np.ndarray:
        if (
            forecast.shape != self.valid.shape
            or not np.isfinite(forecast[self.valid]).all()
        ):
            raise ValueError("Unequal forecast coverage")
        active = (forecast[..., None] >= LEVELS) & self.valid[..., None]
        stats = [
            np.full(4, self.n),
            self.observed,
            count(active),
            count(active & self.target),
        ]
        numbers = []
        for width, (keep, div, truth) in self.boxes.items():
            p = box(active, width)[keep] / div
            stats.extend(
                [
                    2 * np.sum(p * truth, axis=0, dtype=float),
                    np.sum(p * p + truth * truth, axis=0, dtype=float),
                ]
            )
            numbers.append(np.full(4, len(div)))
        new = active & ~self.ref
        stats.extend(
            [
                self.lost,
                count(active & self.empty & self.target),
                count(active & self.empty & ~self.target),
                count(new & self.target),
                count(new & ~self.target),
                self.edges_y,
                self.edges(active),
                *numbers,
            ]
        )
        return np.stack(stats, axis=-1).astype(np.float64)


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=float), where=b > 0)


def scores(totals: np.ndarray) -> np.ndarray:
    (
        _n,
        y,
        p,
        h,
        c33,
        s33,
        c99,
        s99,
        empty,
        found,
        _alarm,
        new,
        extra,
        edges,
        lines,
        _b33,
        _b99,
    ) = np.moveaxis(totals, -1, 0)
    return np.stack(
        [
            ratio(c33, s33),
            ratio(c99, s99),
            ratio(h, p + y - h),
            ratio(h, y),
            ratio(p - h, p),
            ratio(p, y),
            ratio(lines, edges),
            ratio(new, new + extra),
            ratio(found, empty),
        ],
        axis=-1,
    )


def paired(
    data: np.ndarray, valid: np.ndarray, draws: int = 3000
) -> tuple[np.ndarray, np.ndarray]:
    """Resample by valid week, retaining every storm, lead and method in the block."""
    if len(data) != len(valid) or not len(data):
        raise ValueError("Missing paired dates")
    blocks = (valid - valid.min()) // 168
    _, index = np.unique(blocks, return_inverse=True)
    group = np.zeros((index.max() + 1, *data.shape[1:]), float)
    np.add.at(group, index, data)
    n = len(group)
    sample = np.random.default_rng(26301).multinomial(n, np.full(n, 1 / n), size=draws)
    resampled = (sample @ group.reshape(n, -1)).reshape(draws, *data.shape[1:])
    return scores(group.sum(0)), scores(resampled)


def values(row: np.ndarray) -> dict:
    return {
        k: round(float(v), 8) if np.isfinite(v) else None
        for k, v in zip(SCORES, row, strict=True)
    }


def interval(diff: np.ndarray) -> list[float | None]:
    valid = diff[np.isfinite(diff)]
    return (
        [float(x) for x in np.percentile(valid, [2.5, 97.5])]
        if len(valid)
        else [None, None]
    )


def report(file: Path, full: bool = True) -> dict:
    with np.load(file, allow_pickle=False) as z:
        data = z["scores"]
        methods = z["methods"].tolist()
        valid = z["valid"]
        leads = z["leads"]
        sites = z["sites"]
        if z["columns"].tolist() != list(TOTALS) or z["levels"].tolist() != list(
            THRESHOLDS
        ):
            raise ValueError("Metric mismatch")
    result = {
        "methods": methods,
        "count": len(valid),
        "sites": len(set(sites)),
        "hours": len(set(valid)),
    }
    groups = {"all": leads > 0, "late": leads >= 36, "short": leads < 36}
    if full:
        groups.update({f"F{h:02d}": leads == h for h in sorted(set(leads))})
        months = (valid * 3600).astype("datetime64[s]").astype("datetime64[M]").astype(
            int
        ) % 12 + 1
        for name, mo in [
            ("winter", [12, 1, 2]),
            ("spring", [3, 4, 5]),
            ("summer", [6, 7, 8]),
            ("fall", [9, 10, 11]),
        ]:
            groups[name] = (leads >= 36) & np.isin(months, mo)
    for name, subset in groups.items():
        if not np.any(subset):
            continue
        total = data[subset].sum(0)
        conf = full and name in ("late", "all", "short")
        point, bootstrap = (
            paired(data[subset], valid[subset]) if conf else (scores(total), None)
        )
        out = {"cases": int(subset.sum()), "hours": len(set(valid[subset]))}
        for k, level in enumerate(THRESHOLDS):
            row = {}
            for i, model in enumerate(methods):
                line = values(point[i, k])
                line["counts"] = {
                    key: int(total[i, k, j])
                    for j, key in enumerate(TOTALS)
                    if not key.startswith(("cross", "scale"))
                }
                if conf:
                    comparisons = {}
                    for j, control in enumerate(methods):
                        if j == i:
                            continue
                        comparisons[control] = {
                            stat: [
                                float(point[i, k, q] - point[j, k, q]),
                                *interval(
                                    bootstrap[:, i, k, q] - bootstrap[:, j, k, q]
                                ),
                            ]
                            for q, stat in enumerate(SCORES[:6])
                            if np.isfinite(point[i, k, q] + point[j, k, q])
                        }
                    line["paired"] = comparisons
                row[model] = line
            out[str(level)] = row
        result[name] = out
    dest = file.with_suffix(".json")
    dest.write_text(json.dumps(result, indent=1, allow_nan=False))
    return result
