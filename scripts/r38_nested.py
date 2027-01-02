"""Calibrate an ordered echo map with nested events and seasonal sensitivity.

Read 2025 issue-time scores and the matching observations only. A strong
core can appear only where every weaker threshold was already met. Fitting
each threshold in isolation can erase most rare events at decoding time.
Keep interpolation and ordering in the calibration loop. Use four
leave-one-season-out fits to check dependence on any one group of storms.
This remains development, never an independent score.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts import r38_distribution as cal

LOG = logging.getLogger(__name__)
HOURS = (2, 5, 11, 15.5)
KNOTS = (0, 1, 1, 2)


def interpolate(selected: np.ndarray) -> np.ndarray:
    return np.interp(np.arange(1, 19), HOURS, selected[list(KNOTS)]).astype("f")[
        :, None, None, None
    ]


def levels(rows: list[tuple], event: int, group: slice, recall: float) -> np.ndarray:
    """Calibrate on all valid data while counting the misses forced by nesting."""
    bins = np.zeros((2, cal.BIN_COUNT), dtype=np.int64)
    events = 0
    k = cal.EVENTS[event]
    for _, p, y, ceiling, eligible in rows:
        valid = cal.sample(y[group], ceiling[group], k)
        truth = y[group] >= k
        events += int((truth & valid).sum())
        keep = valid & eligible[group]
        x = p[group, :, event][keep].astype("f")
        idx = np.floor((1 + np.log(x.clip(1e-8)) / 16) * cal.BIN_COUNT)
        idx = idx.astype(int).clip(0, cal.BIN_COUNT - 1)
        bins[0] += np.bincount(idx, minlength=cal.BIN_COUNT)
        bins[1] += np.bincount(idx[truth[keep]], minlength=cal.BIN_COUNT)
    if events == 0 or bins[1].sum() == 0:
        raise ValueError("Insufficient observed echoes after nesting")
    # Requested coverage and recall include misses caused by previous levels.
    area = np.array(
        [
            0.3,
            0.5,
            0.7,
            0.85,
            1,
            1.2,
            1.4,
            1.6,
            1.8,
            2,
            2.2,
            2.5,
            3,
            4,
            6,
            9,
            15,
            25,
            45,
        ]
    )
    pod = recall * np.array(
        [0.68, 0.8, 0.9, 0.95, 0.98, 1, 1.02, 1.05, 1.10, 1.20, 1.40]
    )
    proposals = []
    for counts, ratios in zip(bins, (area, pod), strict=True):
        cumul = counts[::-1].cumsum()
        offsets = np.searchsorted(cumul, np.minimum(cumul[-1], ratios * events))
        proposals.append(np.exp(-16 * (offsets + 0.5) / cal.BIN_COUNT))
    return np.unique(np.concatenate(proposals)).astype("f").clip(2e-7, 1 - 1e-5)


def decision(
    stats: np.ndarray, stamps: list[str], grid: np.ndarray, recall: float
) -> tuple:
    if stats.shape != (len(stamps), len(grid), 6) or any(
        len(s) != 10 or not s.startswith("2025") for s in stamps
    ):
        raise ValueError("Expected matched development forecasts")
    season = np.array([(int(stamp[4:6]) % 12) // 3 for stamp in stamps])
    votes = []
    for hold in (-1, 0, 1, 2, 3):
        a = stats[season != hold].sum(0)
        if a[0, 0] == 0:
            continue
        pick, _ = cal.choose(a[None, None], np.array([[recall]]))
        votes.append(float(grid[int(pick[-1].item())]))
    if not votes:
        raise ValueError("No usable reference events")
    # Avoid extrapolating thresholds from a single outbreak. Tighten
    # the median to the closest feasible recall on the entire sample.
    a = stats.sum(0)
    detect = a[:, 2] / a[:, 0].clip(1)
    viable = np.flatnonzero(detect >= min(recall, detect.max()))
    idx = viable[np.argmin(np.abs(np.log(grid[viable]) - np.median(np.log(votes))))]
    return float(grid[idx]), {
        "votes": votes,
        "recall": float(detect[idx]),
        "forecast_ratio": float(a[idx, 1] / a[idx, 0]),
        "fss33": float(a[idx, 4] / max(1e-8, a[idx, 5])),
    }


def fit(
    root: Path,
    run: str,
    structure: float,
    mode: str,
    recall: np.ndarray,
    *,
    placement: tuple = (),
) -> dict:
    if mode not in ("rank", "bandwise", "absolute") or recall.shape != (3, 4):
        raise ValueError("Invalid calibration setup")
    kwargs = {"rank": mode == "rank", "bandwise": mode == "bandwise"}
    if placement:
        kwargs["placement"] = placement
    rows = [
        (stamp, p, y, c, np.ones_like(y, bool))
        for stamp, p, y, c in cal.data(root, run, structure, **kwargs)
    ]
    stamps = [r[0] for r in rows]
    if len(rows) < 24 or len(stamps) != len(set(stamps)):
        raise ValueError("Need a representative set of launches")
    LOG.info("Calibrating %d starts", len(rows))
    selected = np.empty((3, 4))
    report = {}
    for j, k in enumerate(cal.EVENTS):
        report[k] = []
        for i, group in enumerate(cal.GROUPS):
            floor = recall[i, j]
            grid = levels(rows, j, group, floor)
            stats = np.stack(
                [
                    cal.skill(
                        np.where(eligible[group], p[group, :, j], 0),
                        y[group],
                        c[group],
                        k,
                        grid,
                    )
                    for _, p, y, c, eligible in rows
                ]
            )
            selected[i, j], metrics = decision(stats, stamps, grid, floor)
            report[k].append(metrics)
        cutoff = interpolate(selected[:, j])
        for _, p, y, _, eligible in rows:
            eligible &= p[:, :, j] >= cutoff
        LOG.info("At %d dBZ %s", k, np.round(selected[:, j], 5))
    return dict(
        hours=list(HOURS),
        levels=selected[list(KNOTS)].tolist(),
        response="distribution",
        background="r36c",
        handover=True,
        structure=structure,
        launches=stamps,
        minimum_detection=recall.tolist(),
        development_only=report,
        **kwargs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run")
    parser.add_argument("name")
    parser.add_argument("--structure", type=float, default=1.0)
    parser.add_argument("--weights", help="Location coefficients from r38_place_fit")
    parser.add_argument(
        "--partition", choices=["edges", "ridge", "cover", "shelf", "walls"]
    )
    parser.add_argument(
        "--detection",
        choices=("central", "sensitive", "rain"),
        default="central",
        help="Use the more sensitive development floor for all events or only 5/20 dBZ.",
    )
    parser.add_argument(
        "--mode", choices=("absolute", "rank", "bandwise"), default="rank"
    )
    opt = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    path = opt.root / "settings" / (opt.name + ".json")
    path.parent.mkdir(exist_ok=True)
    # Midpoint of the two previous sensitivity screens. The hierarchy is
    # already imposed here, so additional margins for parent cuts are unneeded.
    goal = (cal.RECALL + cal.SENSITIVE) * 0.5
    if opt.detection == "sensitive":
        goal = cal.SENSITIVE.copy()
    elif opt.detection == "rain":
        goal[:, :2] = cal.SENSITIVE[:, :2]
    weights = ()
    if opt.partition and not opt.weights:
        parser.error("A spatial partition needs a fitted placement")
    if opt.weights:
        from pipeline.plains import pacific_placement as place

        spec = json.loads(
            (opt.root / "settings" / (opt.weights + "-weights.json")).read_text()
        )
        launches = sorted(
            p.stem for p in (opt.root / "probability" / opt.run).glob("2025??????.npz")
        )
        if (
            spec["version"] != place.VERSION
            or spec["run"] != opt.run
            or spec["stamps"] != launches
        ):
            raise ValueError("Wrong calibration or clock")
        weights = tuple(map(tuple, spec["weights"]))
        place.coefficients(weights)
        if opt.partition:
            assignment = {
                "edges": (1, 0, 0, 1),
                "ridge": (1, 0.5, 0, 1),
                "cover": (1, 1, 0, 1),
                "shelf": (0, 0, 0, 1),
                "walls": (0, 0, 0, 1),
            }
            weights = tuple(
                (*weights[k // 2], share)
                for k, share in enumerate(assignment[opt.partition])
            )
            if opt.partition in ("shelf", "walls"):
                power = 1 if opt.partition == "shelf" else 2
                weights = tuple(
                    (*row, power if k < 2 else 0) for k, row in enumerate(weights)
                )
            place.coefficients(weights)
        opt.structure, opt.mode = 0.0, "absolute"
    config = fit(opt.root, opt.run, opt.structure, opt.mode, goal, placement=weights)
    meta = json.loads((opt.root / "probability" / opt.run / "models.json").read_text())
    if meta.get("core_only"):
        config["core_only"] = True
    if meta.get("environment"):
        config["environment"] = meta["environment"]
    with path.open("x") as f:
        json.dump(config, f, indent=2, allow_nan=False)
    LOG.info("Wrote %s", path)


if __name__ == "__main__":
    main()
