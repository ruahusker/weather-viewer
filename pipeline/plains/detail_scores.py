"""Choose a radar reconstruction on development data, then check new footprints.

All comparisons here use radar measurements. The old deterministic maps and
the trial share the same probabilities, source scans and availability masks.
The independent check covers alternative radar footprints at existing issue
times. Resample weeks of issues, keeping locations from each date together.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from .companions import EXTRA_FILES
from .coverage import ROOT
from .storm_cases import CASES, CONTEXT, sha
from .storm_detail import Recipe
from .storm_features import ECHO_KEYS, STORM_LEADS, VERSION
from .storm_model import forecast, read_cuts, read_models
from .storm_scores import (
    GROUPS,
    PARENT,
    SCORE_LEVELS,
    cases,
    eligible,
    paired,
    summarize,
)
from .storm_spatial import calendar, directory, sites

LOG = logging.getLogger(__name__)
SOURCE = ROOT / "training" / "storm_growth"
WORK = ROOT / "training" / "echo_detail"
MEAN = (0.45, 0.31, 0.23, 0.165, 0.12, 0.09, 0.075, 0.06, 0.05, 0.04, 0.03, 0.025)
FINE = (1.0, 0.95, 0.88, 0.80, 0.75, 0.70, 0.65, 0.60, 0.57, 0.54, 0.51, 0.48)


def options(cuts: np.ndarray) -> dict[str, tuple[Recipe | None, np.ndarray]]:
    """Compare fixed decay curves and a small probability threshold adjustment."""
    result = {"original": (None, cuts)}
    # A single factor per hour and layer keeps the ordering of all dBZ levels.
    # Estimate separate corrections for composite and the two lower sweeps.
    gain = np.array(
        [
            [1.20, 0.93, 0.94],
            [1.12, 0.93, 0.94],
            [1.04, 0.94, 0.94],
            [0.98, 0.95, 0.96],
            [0.96, 0.96, 0.96],
            [0.95, 0.97, 0.96],
            *([[0.94, 0.98, 0.96]] * 6),
        ],
        np.float32,
    )
    for window in (3, 5):
        for retention in (0.8, 1.0):
            recipe = Recipe(
                tuple(x * retention for x in MEAN),
                tuple(x * retention for x in FINE),
                window,
                19,
            )
            for strength in (0.0, 0.5, 1.0):
                adjusted = cuts * (1 + strength * (gain[:, :, None] - 1))
                name = f"width-{window}-retention-{retention}-adjustment-{strength}"
                result[name] = (recipe, adjusted.clip(1e-5, 0.995))
    return result


def structure(case: dict, issued: np.ndarray) -> np.ndarray:
    """Absolute error on visible dBZ and nearest-neighbor contrast on matched cells."""
    y, x = case["rows"].astype(int), case["cols"].astype(int)
    y -= y.min()
    x -= x.min()
    field = np.full((y.max() + 1, x.max() + 1), np.nan, "f")
    rows = []
    for k in range(len(ECHO_KEYS)):
        ok = case["valid"][:, k]
        a = np.maximum(issued[ok, k], 0)
        b = np.maximum(case["truth"][ok, k], 0)
        row = [float(abs(a - b).sum(dtype=float)), int(ok.sum())]
        for source in (a, b):
            field.fill(np.nan)
            field[y[ok], x[ok]] = source
            total = n = 0
            for grid in (field, field.T):
                edge = np.maximum(grid[:, :-1], grid[:, 1:]) >= 10
                total += np.abs(np.diff(grid, axis=1))[edge].sum(dtype=float)
                n += int(edge.sum())
            row.extend((total, n))
        rows.append(row)
    return np.asarray(rows, float)


def stats(rows: list, dates: list, *, resample: bool) -> dict:
    """Pool sufficient statistics only over common, observed locations."""
    scores = np.array([r[0] for r in rows])
    details = np.array([r[1] for r in rows])
    hours = np.array([r[1] for r in dates])
    weeks = np.array([r[0] // 168 for r in dates])
    groups = {**GROUPS, "1": (1, 1)}
    if resample:
        groups.update({str(h): (h, h) for h in STORM_LEADS})
    result = {}
    for label, (first, last) in groups.items():
        keep = (hours >= first) & (hours <= last)
        if not keep.any():
            continue
        block = {}
        for k, name in enumerate(ECHO_KEYS):
            a, n, issued, ni, known, nk = details[keep, k].sum(0)
            item = {
                str(level): summarize(
                    scores[keep, k, j], weeks[keep], resample=resample and first != last
                )
                for j, level in enumerate(SCORE_LEVELS)
            }
            item["spatial"] = {
                "mae": a / n if n else None,
                "contrast": issued / ni if ni else None,
                "observed": known / nk if nk else None,
                "pairs": int(n),
            }
            block[name] = item
        result[label] = block
    return result


def value(report: dict) -> float:
    """Prefer event and neighborhood skill, low error and measured small-scale variability."""
    quality = 0.0
    for group, weight in (("1-3", 0.5), ("4-6", 0.25), ("7-12", 0.25)):
        for layer in ECHO_KEYS:
            field = report[group][layer]
            detail = field["spatial"]
            quality -= weight * (
                0.025 * detail["mae"]
                + 0.025 * abs(1 - detail["contrast"] / detail["observed"])
            )
            for level, scale in (("20", 0.7), ("35", 0.3)):
                row = field[level]["growth"]
                quality += weight * scale * (row["csi"] + 0.6 * row["fss_33km"])
    return float(quality / len(ECHO_KEYS))


def folder_cases(split: str, rank: int) -> Path:
    if rank == -1 and split == "development":
        return CASES
    return directory(split, rank) / f"cases-{VERSION}"


def measure(
    split: str,
    ranks: tuple[int, ...],
    trials: dict,
    *,
    final: bool = False,
    weights: Path = SOURCE,
) -> tuple[dict, dict]:
    """Compare each eligible sample on the same masks and timelines."""
    if final != (split == "check") or (final and -1 in ranks):
        raise ValueError(
            "Only new spatial samples may be used for the independent check"
        )
    if not ranks or len(set(ranks)) != len(ranks):
        raise ValueError("Missing or duplicate radar sample")
    models = read_models(weights)
    records = {name: [] for name in trials}
    dates = []
    found = set()
    location_ids = set()
    inputs = []
    for rank in ranks:
        source = {}
        expected = (
            {
                int(day.strftime("%Y%m%d")): sites(day)[rank]
                for day, _, _ in calendar(split)
            }
            if rank >= 0
            else {}
        )
        for case in cases(
            final, models, source, 0, directory=folder_cases(split, rank)
        ):
            day, site, h = case["day"], case["site"], case["h"]
            if rank >= 0 and site != expected[day]:
                raise ValueError("Unexpected radar location")
            if (day, site) in found:
                raise ValueError("Duplicate site and date")
            found.add((day, site))
            if final and case["issue"] <= trials["selected"][2]:
                raise ValueError("Overlapping forecast selection and verification")
            dates.append((case["issue"], h))
            location_ids.add(site)
            for name, (recipe, cuts, *_) in trials.items():
                issued = forecast(case["probability"], cuts[h - 1], case["initial"])
                if recipe is not None:
                    issued = recipe.apply(
                        case["rows"],
                        case["cols"],
                        case["delta"],
                        h,
                        case["initial"],
                        case["motion"],
                        issued,
                    )
                if not np.array_equal(
                    np.isfinite(issued), np.isfinite(case["initial"])
                ):
                    raise ValueError("Radar coverage changed")
                row = [
                    [paired(case, issued, k, level) for level in SCORE_LEVELS]
                    for k in range(len(ECHO_KEYS))
                ]
                records[name].append((row, structure(case, issued)))
            if len(dates) % 50 == 0:
                LOG.info("%s, %d site and time pairs", split, len(dates))
        inputs.append(source)
    report = {
        key: stats(rows, dates, resample=final and key == "selected")
        for key, rows in records.items()
    }
    meta = {
        "cases": len(dates),
        "dates": len({day for day, _ in found}),
        "first_issue": min(i for i, _ in dates),
        "last_valid": max(i + h for i, h in dates),
        "dates_by_lead": np.bincount([h for _, h in dates], minlength=13)[1:].tolist(),
        "sites": sorted(location_ids),
        "samples": inputs,
        "context": sha(CONTEXT),
        "hash": hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest(),
    }
    return report, meta


def save(dest: Path, record: dict) -> None:
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, sort_keys=True, allow_nan=False, indent=2))
    tmp.replace(dest)


def checksums(source: Path) -> dict:
    return {file: sha(source / file) for file in EXTRA_FILES["storm"]}


def review(ranks: tuple[int, ...], label: str) -> None:
    if label not in ("original", "spatial"):
        raise ValueError("Unknown sample")
    source = json.loads((SOURCE / "selection.json").read_bytes())
    if source["parent"] != sha(PARENT / "manifest.json") or source[
        "files"
    ] != checksums(SOURCE):
        raise ValueError("Unexpected reference release")
    trials = options(read_cuts(SOURCE))
    report, meta = measure("development", ranks, trials)
    if (
        meta["last_valid"] > source["last_valid"] + 24 * 4
        or meta["context"] != source["context"]
    ):
        raise ValueError("Mismatched radar development period")
    score = {k: value(m) for k, m in report.items()}
    verification = {
        "source": meta,
        "scores": report,
        "quality": score,
        "reference": source["files"],
    }
    WORK.mkdir(exist_ok=True, parents=True)
    save(WORK / (label + "-scores.json"), verification)
    for name in sorted(score, key=score.get, reverse=True):
        LOG.info("%s %s %.6f", label, name, score[name])


def freeze(out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    development = [
        json.loads((WORK / (label + "-scores.json")).read_bytes())
        for label in ("original", "spatial")
    ]
    trials = options(read_cuts(SOURCE))
    for ref in development:
        if (
            set(ref["quality"]) != set(trials)
            or ref["source"]["context"] != sha(CONTEXT)
            or ref["reference"] != checksums(SOURCE)
        ):
            raise ValueError("Changed radar experiment")
    # Give equal weight to both disjoint development sets. A gain specific
    # to one footprint receives a smaller score than a consistent gain.
    scores = {}
    for key in trials:
        a, b = [e["quality"][key] - e["quality"]["original"] for e in development]
        scores[key] = 0.5 * (a + b) - 0.25 * abs(a - b)
    chosen = max(scores, key=scores.get)
    recipe, cuts = trials[chosen]
    if recipe is None:
        raise ValueError("No improvement in development")
    out.mkdir(parents=True)
    for i in (1, 2):
        shutil.copyfile(SOURCE / f"network-{i}.pt", out / f"network-{i}.pt")
    np.save(out / "cutoffs.npy", cuts)
    record = {
        "recipe": chosen,
        "detail": recipe.record(),
        "scores": scores,
        "last_valid": max(e["source"]["last_valid"] for e in development),
        "reference": checksums(SOURCE),
        "files": checksums(out),
        "development": [e["source"] for e in development],
        "parent": sha(PARENT / "manifest.json"),
        "context": sha(CONTEXT),
        "geometry": sha(Path(__file__).with_name("nexrad_locations.json")),
        "method": sha(Path(__file__).with_name("storm_detail.py")),
        "verification_method": sha(Path(__file__)),
    }
    save(out / "selection.json", record)
    LOG.info("Frozen %s %s", chosen, sha(out / "selection.json"))


def check(out: Path) -> None:
    frozen = json.loads((out / "selection.json").read_bytes())
    if (
        frozen["reference"] != checksums(SOURCE)
        or frozen["files"] != checksums(out)
        or frozen["parent"] != sha(PARENT / "manifest.json")
        or frozen["context"] != sha(CONTEXT)
        or frozen["geometry"] != sha(Path(__file__).with_name("nexrad_locations.json"))
        or frozen["method"] != sha(Path(__file__).with_name("storm_detail.py"))
        or frozen["verification_method"] != sha(Path(__file__))
    ):
        raise ValueError("Selection changed before verification")
    trials = {
        "original": (None, read_cuts(SOURCE)),
        "selected": (
            Recipe.load(frozen["detail"]),
            read_cuts(out),
            frozen["last_valid"],
        ),
    }
    results, meta = measure("check", (0, 1), trials, final=True)
    report = results["selected"]
    original = results["original"]
    improved = value(report) > value(original)
    for name in ECHO_KEYS:
        field = report["1-3"][name]
        prior = original["1-3"][name]
        a = field["spatial"]
        b = prior["spatial"]
        improved &= (
            abs(a["contrast"] - a["observed"]) < abs(b["contrast"] - b["observed"])
            and a["mae"] <= b["mae"] * 1.05
            and field["20"]["growth"]["fss_33km"]
            >= prior["20"]["growth"]["fss_33km"] - 0.025
        )
    accepted = bool(eligible(report) and improved)
    save(
        out / "verification.json",
        dict(
            **meta,
            scores=report,
            selection=frozen,
            files=frozen["files"],
            parent=frozen["parent"],
            detail=frozen["detail"],
            leads=list(STORM_LEADS),
            version=VERSION,
            units="dBZ",
            previous={k: original[k] for k in GROUPS},
            approved=accepted,
        ),
    )
    LOG.info(
        "Measured detail improved %s, passes echo tests %s, approved %s",
        improved,
        eligible(report),
        accepted,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("original", "spatial", "freeze", "check"))
    action = parser.parse_args().stage
    if action == "original":
        review((-1,), action)
    elif action == "spatial":
        review((0,), action)
    elif action == "freeze":
        freeze(WORK / "selected")
    else:
        check(WORK / "selected")
