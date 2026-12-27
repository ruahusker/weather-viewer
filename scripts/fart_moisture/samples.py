"""Pair frozen forecast diagnostics with independent Archive II labels.

This is the boundary at which radar *outcomes* become available to learning
and scoring. No outcome, storm tracking result or forecast from a later
initialization is provided to the forecast component.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains.moisture_echo import (
    ADIABATIC,
    AREA_MODES,
    CORE_FIELDS,
    NO_TRANSPORT,
    THRESHOLDS,
    WITH_HISTORY,
    inputs,
)
from pipeline.plains.observations import instant
from scripts.fart_moisture.archive import RADAR
from scripts.fart_moisture.diagnostics import (
    AREA,
    SUBSET,
    VERSION,
    diagnostic_file,
    thermal_file,
)
from scripts.fart_moisture.environment import GRID_VERSION, TILE, environment_file, work

LOG = logging.getLogger(__name__)
TRAIN = range(2020, 2025)
PLANS = {
    "train": ("main", TRAIN),
    "dev": ("main", (2025,)),
    "test": ("main", (2026,)),
    "replication": ("replication", (2026,)),
}
PLAN_HASH = {
    "main": "78d0788b3f63b77a9a94054dd14e1aa64db594b62ad456fa04713404563d7bad",
    "replication": "ee1dc912d1bc71963b4bf98a59c6290803f010bab0ed69cd59e255f09d452a20",
}


def plan(root: Path, split: str) -> dict:
    group, years = PLANS[split]
    raw = (root / f"{group}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PLAN_HASH[group]:
        raise ValueError("Case roster changed")
    return work(root, list(years), group)


def observed(job: dict, site: dict, at: np.ndarray) -> np.ndarray:
    """Place the observed multi-elevation composite in the forecast tile."""
    with np.load(RADAR / site["path"], allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        scan = meta["outcome"]
        a, b = (datetime.fromisoformat(scan[k]) for k in ("start", "end"))
        if (
            scan["sha256"] != site["scan"]
            or meta["site"] != site["site"]
            or not a < b
            or abs((a + (b - a) / 2 - instant(job["valid"])).total_seconds()) > 420
            or a <= instant(job["issue"])
            or job["issue"] + job["lead"] != job["valid"]
        ):
            raise ValueError("Unmatched radar verification")
        row, col = z["row"].astype(int), z["col"].astype(int)
        lon, lat = (
            np.deg2rad(z["lon"].astype(float)),
            np.deg2rad(z["lat"].astype(float)),
        )
        phi, lam = np.deg2rad([scan["lat"], scan["lon"]])
        distance = 12742.0 * np.arcsin(
            np.sqrt(
                np.sin((lat - phi) / 2) ** 2
                + np.cos(phi) * np.cos(lat) * np.sin((lon - lam) / 2) ** 2
            )
        )
        dbz = z["target"][:, 0].astype(np.float32)
        ok = (distance >= 15.1) & (distance <= 143.9) & np.isfinite(dbz)
        rr = row[ok] - at[0] + TILE // 2
        cc = col[ok] - at[1] + TILE // 2
        out = np.full((TILE, TILE), np.nan, np.float32)
        if (
            (rr < 0).any()
            or (cc < 0).any()
            or (rr >= TILE).any()
            or (cc >= TILE).any()
            or not grid.mask()[row[ok], col[ok]].all()
        ):
            raise ValueError("Incorrect geographic support")
        out[rr, cc] = dbz[ok]
        if np.isfinite(out).sum() != ok.sum():
            raise ValueError("Duplicate measured locations")
        return out


def aggregate(dbz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Count measured 3 km pixels in 15 km cells with at least 80% coverage."""

    def count(image: np.ndarray) -> np.ndarray:
        return cv2.boxFilter(
            image.astype(np.float32),
            -1,
            (5, 5),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )[SUBSET]

    n = count(np.isfinite(dbz))
    events = np.stack([count(dbz >= level) for level in THRESHOLDS], axis=-1)
    labels = np.concatenate(
        (events / np.maximum(1.0, n[..., None]), (events > 0).astype("f")), axis=-1
    )
    return labels, np.where(n >= 20, n, 0.0)


def forecast(
    root: Path, job: dict, name: str, modes: tuple[str, ...], *, steering: bool = False
) -> tuple:
    """Load predictions independently of the radar verification."""
    weather = environment_file(root, name, job)
    water = diagnostic_file(root, name, job)
    with (
        np.load(weather, allow_pickle=False) as f,
        np.load(water, allow_pickle=False) as d,
    ):
        at = f["at"]
        if (
            not np.array_equal(d["at"], at)
            or int(d["issue"]) != job["issue"]
            or int(d["lead"]) != job["lead"]
            or int(f["init"]) != job["issue"]
            or int(f["times"][-1]) != job["lead"]
            or int(f["grid_version"]) != GRID_VERSION
            or int(d["version"]) != VERSION
        ):
            raise ValueError("Weather or moisture history mismatch")
        fine = f["fine"].astype(np.float32)
        profile = f["levels"]
        levels = profile[-1][AREA].astype(np.float32)
        valid = np.isfinite(fine[SUBSET][..., 0])
        features = {}
        lifting = None
        if set(modes).intersection(WITH_HISTORY):
            from scripts.fart_moisture.lift import calculate

            lifting = calculate(at, f["times"], profile)[valid]
        surroundings = {}
        if (set(modes) - set(ADIABATIC)).intersection(AREA_MODES):
            from scripts.fart_moisture.lift import neighborhood

            coord, area = neighborhood(root, name, job)
            if not np.array_equal(coord, at):
                raise ValueError("Wrong neighborhood coordinates")
            surroundings[False], surroundings[True] = np.split(
                area[valid].astype("f"), 2, axis=-1
            )
        adiabatic = thermal_area = None
        budgets = [float(d[k]) for k in ("max_error", "max_cfl", "minimum")]
        if set(modes).intersection(ADIABATIC):
            from pipeline.plains.moisture_area import FIELDS

            with np.load(thermal_file(root, name, job)) as extra:
                if (
                    tuple(extra["names"]) != FIELDS
                    or int(extra["version"]) != VERSION
                    or not np.array_equal(extra["at"], at)
                    or int(extra["lead"]) != job["lead"]
                    or int(extra["issue"]) != job["issue"]
                ):
                    raise ValueError("Wrong adiabatic grid")
                adiabatic = extra["thermal"].astype("f")
                thermal_area = extra["thermal_area"][valid].astype("f")
                budgets = [
                    op(a, float(extra[k]))
                    for a, k, op in zip(
                        budgets,
                        ("max_error", "max_cfl", "minimum"),
                        (max, max, min),
                        strict=True,
                    )
                ]
        for mode in modes:
            state = (
                d["column" if mode in NO_TRANSPORT else "transport"].astype(np.float32)
                if mode not in ADIABATIC
                else adiabatic
            )
            x = inputs(
                fine[SUBSET][valid],
                state[valid],
                levels[..., 5][valid],
                levels[..., 0][valid] + 925.0,
                job["valid"],
                job["lead"],
                mode,
                lifting,
                thermal_area
                if mode in ADIABATIC
                else surroundings.get(mode in NO_TRANSPORT),
            )
            full = np.zeros((*valid.shape, x.shape[-1]), np.float32)
            full[valid] = x
            features[mode] = full
        if steering:
            wind = profile[-4:, ..., 18:20].astype(np.float32)
            wind[profile[-4:, ..., 20] <= profile[-4:, ..., 5]] = np.nan
            features["steering"] = wind
        return (
            at,
            fine,
            features,
            budgets,
        )


def pack(root: Path, split: str, limit: int = 0) -> None:
    if split not in ("train", "dev"):
        raise ValueError("No fitting matrix for held-out tests")
    target = root / "learning" / split
    target.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    total = 0
    for name, items in plan(root, split).items():
        out = target / f"{name}.npz"
        if out.exists():
            continue
        xx, yy, ww, index, checks = [], [], [], [], []
        for job, site in items:
            at, fine, features, stats = forecast(
                root, job, name, ("transport", "column")
            )
            truth = observed(job, site, at)
            if not np.isfinite(fine[..., 0][np.isfinite(truth)]).all():
                raise ValueError("Lost forecast support")
            y, n = aggregate(truth)
            if not np.any(n):
                raise ValueError("No verified 15 km cells")
            selected = n > 0
            a = features["transport"][selected]
            b = features["column"][selected]
            if not np.array_equal(a[:, : len(CORE_FIELDS)], b[:, : len(CORE_FIELDS)]):
                raise ValueError("Control and treatment environments differ")
            xx.append(np.column_stack((a, b[:, len(CORE_FIELDS) :])).astype(np.float16))
            yy.append(y[selected].astype(np.float16))
            ww.append(n[selected].astype(np.uint8))
            index.append((job["valid"], job["lead"], len(a)))
            checks.append(stats)
        with out.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                x=np.concatenate(xx),
                y=np.concatenate(yy),
                area=np.concatenate(ww),
                cases=np.array(index),
                checks=np.array(checks),
            )
        out.with_suffix(".part").replace(out)
        total += len(items)
        elapsed = time.monotonic() - start
        LOG.info(
            "%s %s cases=%d %.3fs each, sample=%d cells, %.3f%% 20 dBZ",
            split,
            name,
            total,
            elapsed / total,
            len(np.concatenate(xx)),
            100 * np.concatenate(yy)[:, 1].astype(float).mean(),
        )
        if limit and total >= limit:
            return


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--split", choices=["train", "dev"], required=True)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    cv2.setNumThreads(1)
    pack(args.root, args.split, args.limit)
