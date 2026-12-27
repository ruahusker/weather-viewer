"""Stratified checks for a frozen late-hour reflectivity comparison.

Observation type, season and region are for scoring only. Keep all weather
leads for the same valid week in a single bootstrap block. No predictor
is adjusted here.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains.moisture_echo import THRESHOLDS
from scripts.fart_moisture.metrics import (
    BIN_EDGES,
    SCORES,
    TOTALS,
    interval,
    ratio,
    scores,
    values,
)

LOG = logging.getLogger(__name__)
# One 3 km equal-area cell is 9 km². The cut describes the measured
# echo inside the radar disk only. A storm may continue past its rim.
ORGANIZED = 112


def breakdown(
    valid: np.ndarray, leads: np.ndarray, longitude: np.ndarray, largest: np.ndarray
) -> dict[str, np.ndarray]:
    late = leads >= 36
    groups = {"all": leads > 0, "late": late, "short": leads < 36}
    groups.update({f"F{h:02}": leads == h for h in np.unique(leads)})
    month = (valid * 3600).astype("datetime64[s]").astype("datetime64[M]").astype(
        int
    ) % 12 + 1
    for label, selected in {
        "west": longitude < -105.0,
        "central": (longitude >= -105) & (longitude < -90.0),
        "east": longitude >= -90.0,
        "clear": largest == 0,
        "small": (largest > 0) & (largest < ORGANIZED),
        "organized": largest >= ORGANIZED,
        "winter": np.isin(month, [12, 1, 2]),
        "spring": np.isin(month, [3, 4, 5]),
        "summer": np.isin(month, [6, 7, 8]),
        "fall": np.isin(month, [9, 10, 11]),
    }.items():
        groups[label] = selected & late
    return {k: v for k, v in groups.items() if v.any()}


def validation(
    modes: list[str],
    bins: np.ndarray,
    brier: np.ndarray,
    events: np.ndarray,
    dates: np.ndarray,
    draws: int = 3000,
) -> dict:
    """Brier is measured per valid fine cell, regardless of map realization."""
    if (
        bins.shape != (len(dates), len(modes), 4, len(BIN_EDGES) - 1, 3)
        or brier.shape != bins.shape[:3]
    ):
        raise ValueError("Mismatched probability scores")
    total = bins.sum(3)
    if not np.array_equal(
        total[:, :, :, 0], np.broadcast_to(events[:, None, :, 0], total.shape[:3])
    ) or not np.array_equal(
        total[:, :, :, 2], np.broadcast_to(events[:, None, :, 1], total.shape[:3])
    ):
        raise ValueError("Probabilities and maps have different observations")
    blocks = (dates - dates.min()) // 168
    _, idx = np.unique(blocks, return_inverse=True)
    n = int(idx.max()) + 1
    summed = np.zeros((n, len(modes), 4, 2))
    np.add.at(summed, idx, np.stack([brier, total[:, :, :, 0]], axis=-1))
    pooled = summed.sum(0)
    central = ratio(pooled[..., 0], pooled[..., 1])
    draws_ix = np.random.default_rng(26301).multinomial(
        n, np.full(n, 1 / n), size=draws
    )
    sampled = (draws_ix @ summed.reshape(n, -1)).reshape(draws, len(modes), 4, 2)
    trial = ratio(sampled[..., 0], sampled[..., 1])
    count, forecast, truth = np.moveaxis(bins.sum(0), -1, 0)
    calibration = ratio(np.abs(forecast - truth).sum(-1), count.sum(-1))
    out = {}
    for i, mode in enumerate(modes):
        out[mode] = {}
        for j, lev in enumerate(THRESHOLDS):
            c = count[i, j]
            bins_report = []
            for k, v in enumerate(c):
                if v > 0:
                    bins_report.append(
                        [
                            int(k),
                            int(v),
                            float(forecast[i, j, k] / v),
                            float(truth[i, j, k] / v),
                        ]
                    )
            out[mode][str(lev)] = {
                "brier": float(central[i, j]),
                "observed": float(truth[i, j].sum() / c.sum()),
                "forecast": float(forecast[i, j].sum() / c.sum()),
                "calibration_error": float(calibration[i, j]),
                "bins": bins_report,
                "paired": {
                    other: [
                        float(central[i, j] - central[q, j]),
                        *interval(trial[:, i, j] - trial[:, q, j]),
                    ]
                    for q, other in enumerate(modes)
                    if q != i
                },
            }
    return out


def review(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        at = f["at"]
        if (
            tuple(f["levels"]) != THRESHOLDS
            or tuple(f["columns"]) != TOTALS
            or not np.array_equal(f["bin_edges"], BIN_EDGES)
        ):
            raise ValueError("Score format does not match")
        methods = f["methods"].tolist()
        modes = f["modes"].tolist()
        valid, leads, sites, largest = (
            f[k] for k in ("valid", "leads", "sites", "largest")
        )
        data = f["scores"]
        budget = f["budget"]
        brier, bins = f["brier"], f["reliability"]
        meta = json.loads(str(f["meta"]))
    if len(set(zip(valid, sites, leads, strict=True))) != len(valid):
        raise ValueError("Repeated case")
    if not np.all(data[:, :, :, 0:2] == data[:, 0:1, :, 0:2]):
        raise ValueError("Forecasts have inconsistent denominators")
    hours, first = np.unique(np.column_stack((valid, sites)), axis=0, return_index=True)
    lon, lat = grid.transform(True).transform(
        grid.LEFT + (at[:, 1] + 0.5) * grid.SPACING,
        grid.TOP - (at[:, 0] + 0.5) * grid.SPACING,
    )
    if not np.isfinite(lon + lat).all():
        raise ValueError("Unknown radar coordinates")
    sections = breakdown(valid, leads, lon, largest)
    result = {
        "case_information": meta,
        "clock_hours": len(set(valid)),
        "distinct_volume_times": len(hours),
        "radars": len(set(sites)),
        "cases": len(valid),
        "valid_cells": int(np.sum(data[:, 0, 0, 0])),
        "distinct_volume_cells": int(data[first, 0, 0, 0].sum()),
        "max_abs_mass_error": float(np.max(abs(budget[:, 0]))),
        "max_courant": float(budget[:, 1].max()),
        "min_water": float(budget[:, 2].min()),
        "metrics": SCORES,
        "bin_edges": BIN_EDGES.tolist(),
        "slices": {},
        "probability": {},
    }
    for label, mask in sections.items():
        all_totals = data[mask].sum(0)
        point = scores(all_totals)
        lines = {
            "cases": int(mask.sum()),
            "hours": len(set(valid[mask])),
            "sites": len(set(sites[mask])),
        }
        for j, lev in enumerate(THRESHOLDS):
            summary = {}
            for i, arm in enumerate(methods):
                counts = dict(zip(TOTALS, all_totals[i, j], strict=True))
                g = values(point[i, j])
                g.update(
                    {
                        k: int(counts[k])
                        for k in (
                            "observed",
                            "cells",
                            "hits",
                            "issued",
                            "direct_new",
                            "direct_false",
                            "miss_empty",
                            "found_empty",
                            "false_empty",
                        )
                    }
                )
                g["false_positive_rate"] = (
                    float(
                        (counts["issued"] - counts["hits"])
                        / (counts["cells"] - counts["observed"])
                    )
                    if counts["cells"] > counts["observed"]
                    else None
                )
                g["false_cells"] = g["issued"] - g["hits"]
                summary[arm] = g
            lines[str(lev)] = summary
        result["slices"][label] = lines
        if label in ("all", "late", "short"):
            result["probability"][label] = validation(
                modes, bins[mask], brier[mask], data[mask, 0, :, 0:2], valid[mask]
            )
    path.with_suffix(".review.json").write_text(
        json.dumps(result, indent=1, allow_nan=False)
    )
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    for file in p.parse_args().files:
        summary = review(file)
        LOG.info(
            "%s %d dates, %d radars, %d forecast cells",
            file.name,
            summary["clock_hours"],
            summary["radars"],
            summary["valid_cells"],
        )
