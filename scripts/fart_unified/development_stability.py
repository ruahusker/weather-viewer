"""Audit development placement and false coverage against individual blocks.

The diagnostic starts from verified r29a versus candidate scores. No new
forecasts are generated. Use only the three retrospective calendars.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import metrics, placement
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    satellite,
    timing_stability,
    trio_score,
    verification,
    window_maps,
)

LOG = logging.getLogger(__name__)
SCORES = ("fss33", "fss99", "csi", "detection", "far")
AREAS = ("equal_area20", "false_per_1000", "light33", *SCORES)
BANDS = ((16, 23), (24, 35), (36, 47), (48, 60))
LIMITS = {
    "equal_area20": (1, 0),
    "false_per_1000": (-1, 3),
    "light33": (1, 0),
    "fss33": (1, 0.01),
    "fss99": (1, 0),
    "csi": (1, 0),
    "detection": (1, 0),
    "far": (-1, 0),
}


def totals(scores: np.ndarray, placed: np.ndarray) -> np.ndarray:
    if (
        scores.shape != (len(placed), 2, len(metrics.LEVELS), len(metrics.TOTALS))
        or placed.shape != (len(scores), 7)
        or not np.isfinite(placed).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Need complete spatial totals")
    x = scores[:, :, 1]
    n, wet, called, hit = np.moveaxis(x[..., :4], -1, 0)
    if (
        not np.array_equal(x[:, 0, :2], x[:, 1, :2])
        or np.any(hit > wet)
        or np.any(hit > called)
        or np.any(called - hit > n - wet)
    ):
        raise ValueError("Observation support differs")
    values = metrics.scores(x)
    paired = np.stack(
        [
            placement.compute(placed),
            metrics.ratio(1000 * (called - hit), n - wet),
            metrics.scores(scores[:, :, 0])[..., 0],
            *(values[..., metrics.SCORES.index(k)] for k in SCORES),
        ],
        -1,
    )
    return paired[:, 1] - paired[:, 0]


def blocks(z: np.ndarray, groups: np.ndarray) -> np.ndarray:
    if len(z) != len(groups) or not len(groups) or groups.ndim != 1:
        raise ValueError("Expected a group for each scored frame")
    _, i = np.unique(groups, return_inverse=True)
    grouped = np.zeros((i.max() + 1, *z.shape[1:]), "d")
    np.add.at(grouped, i, z)
    full = grouped.sum(axis=0, keepdims=True)
    return np.concatenate((full, full - grouped))


def ranges(scores: np.ndarray, placed: np.ndarray, groups: np.ndarray) -> dict:
    labels = np.unique(groups)
    values = totals(blocks(scores, groups), blocks(placed, groups))
    if len(labels) < 2 or not np.isfinite(values).all():
        raise ValueError("Insufficient independent observations")
    out = {}
    for col, key in enumerate(AREAS):
        direction, reference = LIMITS[key]
        z = values[1:, col]
        j = np.argmin(direction * z)
        out[key] = {
            "difference": float(values[0, col]),
            "omit_one": [float(z.min()), float(z.max())],
            "beyond_margin": int(np.count_nonzero(direction * (z - reference) < 0)),
            "most_adverse_removal": str(labels[j]),
        }
    return {"groups": len(labels), "result": out}


def subset(data: dict, mask: np.ndarray) -> dict:
    scores = data["scores"][mask].sum(axis=0, keepdims=True)
    placed = data["placed"][mask].sum(axis=0, keepdims=True)
    result = totals(scores, placed)[0]
    xy = data["strata"][mask].sum(0)
    if not np.array_equal(xy.sum(0), scores[0, :, 1, :4]):
        raise ValueError("Missing dry support counts")
    return {
        "frames": int(mask.sum()),
        "counts": scores[0, :, 1, :4].astype("i8").tolist(),
        "zero": xy[0].astype("i8").tolist(),
        "scores": {
            k: float(v) if np.isfinite(v) else None
            for k, v in zip(AREAS, result, strict=True)
        },
    }


def audit(data: dict, report: dict) -> dict:
    if (
        not np.all(data["primary"])
        or not np.all(np.isin(data["offset"], [0, 1, 2]))
        or not np.all((data["base"] >= 13) & (data["base"] <= 60))
    ):
        raise ValueError("Unregistered development frame")
    late = data["base"] >= 36
    clock = data["start"][late]
    parts = {
        "week": (clock - clock.min()) // 168,
        "site": data["site"][late],
        "month": data["valid"][late].astype("datetime64[h]").astype("datetime64[M]"),
    }
    summary = {
        "late": subset(data, late),
        "offsets": {
            str(i): subset(data, late & (data["offset"] == i)) for i in range(3)
        },
        "bands": {
            f"{a}-{b}": subset(data, (data["base"] >= a) & (data["base"] <= b))
            for a, b in BANDS
        },
    }
    if not np.array_equal(
        np.asarray(summary["late"]["counts"]),
        np.sum([np.asarray(v["counts"]) for v in summary["offsets"].values()], 0),
    ):
        raise ValueError("Offsets fail to reconcile")
    ref = report["late"]
    for k, v in summary["late"]["scores"].items():
        node = (
            ref["equal_area20"]
            if k == "equal_area20"
            else ref["thresholds"]["5"]["fss33"]
            if k == "light33"
            else ref["thresholds"]["20"][k]
        )
        if not np.isclose(node["change"], v, rtol=1e-6, atol=1e-8):
            raise ValueError("Paired report differs")
    for key, x in parts.items():
        summary[key] = ranges(data["scores"][late], data["placed"][late], x)
    return summary


def process(root: Path, name: str, pin: str) -> str:
    folder = root / "unified/timing-stability"
    ref = archive.read(folder / f"{name}.json", pin)
    if (
        ref["name"] != name
        or set(ref["reports"]) != set(timing_stability.BASELINE)
        or ref["code"] != digest(Path(timing_stability.__file__))
    ):
        raise ValueError("Unrecognized timing check")
    spec = {
        "code": digest(Path(__file__)),
        "name": name,
        "reports": ref["reports"],
        "prior": pin,
        "summaries": {},
        "method": {
            mod.__name__: digest(Path(mod.__file__))
            for mod in [metrics, placement, trio_score, verification]
        },
    }
    for g in timing_stability.BASELINE:
        target = window_maps.folder(root, g, name)
        timing = g == "triplets"
        dest = target / "timing" if timing else target
        report = archive.read(dest / "report.json", ref["reports"][g])
        data = (
            trio_score.join(dest, report["files"])
            if timing
            else verification.join(dest / "verification", report["files"])
        )
        spec["summaries"][g] = audit(data, report)
        if timing:
            previous = cases.load(root, "fit", satellite.PLANS["fit"])
            away = trio_score.separate(data, np.asarray(cases.launches(previous)))
            spec["summaries"]["separated"] = audit(away, report["separate"])
    for k, v in spec["summaries"].items():
        LOG.info(
            "%s weekly margins %s",
            k,
            [v["week"]["result"][z]["beyond_margin"] for z in AREAS],
        )
    return freeze(folder / f"{name}-spatial.json", spec)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument(
        "name",
        choices=[
            "survival-constant",
            "survival-wind",
            "survival-raw",
            "nearby-count",
            "revival-half",
        ],
    )
    ap.add_argument("timing")
    args = ap.parse_args()
    LOG.info("Spatial stability %s", process(args.root, args.name, args.timing))
