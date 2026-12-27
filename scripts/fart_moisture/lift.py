"""Add 3 h tendencies to the development samples without modifying the frozen plan."""

from __future__ import annotations

import argparse
import logging
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.kinematics import Geometry
from pipeline.plains.moisture_area import FIELDS as AREA_FIELDS
from pipeline.plains.moisture_echo import CORE_FIELDS, INPUT_NAMES, WATER_FIELDS
from pipeline.plains.moisture_lift import FEATURES, diagnose
from scripts.fart_moisture.diagnostics import AREA, area_file
from scripts.fart_moisture.environment import (
    STRIDE,
    WIDTH,
    axes,
    environment_file,
    geometry,
    inside,
)
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.samples import aggregate, forecast, observed, plan

LOG = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def geometry_at(center: tuple[int, int]) -> Geometry:
    coords = axes(center, WIDTH, STRIDE)
    return geometry(coords, inside(coords))


def calculate(at: np.ndarray, times: np.ndarray, levels: np.ndarray) -> np.ndarray:
    if times[-1] - times[-3] != 3:
        raise ValueError("Missing three-hour forcing interval")
    part = levels[[-3, -1]].astype(np.float32)
    part[..., 0] += 925.0
    return diagnose(geometry_at(tuple(at)), part[0], part[1])[AREA]


def neighborhood(root: Path, name: str, job: dict) -> tuple[np.ndarray, np.ndarray]:
    with np.load(area_file(root, name, job)) as f:
        if (
            int(f["issue"]) != job["issue"]
            or int(f["lead"]) != job["lead"]
            or tuple(f["names"]) != AREA_FIELDS
        ):
            raise ValueError("Neighborhood origins do not match")
        return f["at"], np.concatenate((f["transport_area"], f["column_area"]), axis=-1)


def matched(root: Path, split: str, area: bool = False, thermal: bool = False) -> None:
    if split not in ("train", "dev"):
        raise ValueError("No fitting on final tests")
    count = 0
    start = time.monotonic()
    out = root / ("parcel" if thermal else "areal" if area else "lifting") / split
    fields = (
        WATER_FIELDS + AREA_FIELDS if thermal else AREA_FIELDS if area else FEATURES
    )
    out.mkdir(exist_ok=True, parents=True)
    for name, items in plan(root, split).items():
        dest = out / f"{name}.npz"
        if dest.exists():
            continue
        source = root / "learning" / split / f"{name}.npz"
        with np.load(source) as z:
            meta = z["cases"]
            expected = z["y"]
            size = z["area"]
        rows = []
        cursor = 0
        for (job, site), (valid, lead, length) in zip(items, meta, strict=True):
            if lead != job["lead"] or valid != job["valid"]:
                raise ValueError("Incorrect atmospheric timing")
            if thermal:
                at, _, matrix, _ = forecast(root, job, name, ("area_thermal",))
                row = matrix["area_thermal"]
                x = np.concatenate(
                    (
                        row[..., len(CORE_FIELDS) : len(INPUT_NAMES)],
                        row[..., -len(AREA_FIELDS) :],
                    ),
                    axis=-1,
                )
            elif area:
                at, x = neighborhood(root, name, job)
            else:
                with np.load(environment_file(root, name, job)) as f:
                    at = f["at"]
                    if int(f["init"]) != job["issue"]:
                        raise ValueError("Wrong atmosphere")
                    x = calculate(at, f["times"], f["levels"])
            y, n = aggregate(observed(job, site, at))
            keep = n > 0
            target = slice(cursor, cursor + length)
            if not np.array_equal(
                y[keep].astype(np.float16), expected[target]
            ) or not np.array_equal(n[keep], size[target]):
                raise ValueError(
                    "Atmospheric histories failed alignment with measured cells"
                )
            rows.append(x[keep].astype(np.float16))
            cursor += length
        with dest.with_suffix(".part").open("wb") as f:
            np.savez(f, x=np.concatenate(rows), names=fields, source=sha(source))
        dest.with_suffix(".part").replace(dest)
        count += len(items)
        LOG.info("%s %s %d %.1fs", split, name, count, time.monotonic() - start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("train", "dev"))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--area", action="store_true")
    modes.add_argument("--thermal", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    matched(args.root, args.split, args.area, args.thermal)
