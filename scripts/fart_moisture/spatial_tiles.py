"""Compact launch-time tensors for paired echo tests on the Macs."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from pipeline.plains import extended_grid as grid
from scripts.fart_moisture import samples
from scripts.fart_moisture import spatial_air as air
from scripts.fart_moisture.diagnostics import AREA, PAD, SUBSET
from scripts.fart_moisture.environment import (
    GRID_VERSION,
    OFFSETS,
    STRIDE,
    WIDTH,
    axes,
    environment_file,
)
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.lift import geometry_at

LOG = logging.getLogger(__name__)
VERSION = 1
KEY = (sha(Path(air.__file__)), sha(Path(__file__)))


@lru_cache(maxsize=4)
def longitude(at: tuple[int, int]) -> np.ndarray:
    r, c = axes(at, WIDTH, STRIDE)
    lon, _ = grid.transform().transform(
        grid.LEFT + grid.SPACING * (c + 0.5),
        grid.TOP - grid.SPACING * (r + 0.5),
        direction="INVERSE",
    )
    return lon[AREA].astype("f")


def features(root: Path, name: str, job: dict) -> tuple:
    path = environment_file(root, name, job)
    with np.load(path, allow_pickle=False) as f:
        at = tuple(map(int, f["at"]))
        times = f["times"]
        if (
            int(f["init"]) != job["issue"]
            or job["issue"] + job["lead"] != job["valid"]
            or int(f["grid_version"]) != GRID_VERSION
            or PAD != air.CONTEXT
            or not np.array_equal(times - job["lead"], OFFSETS)
        ):
            raise ValueError("Invalid weather identity")
        g = geometry_at(at)
        history = f["levels"][-3:].astype("f")
        history[..., 0] += 925.0
        fine = f["fine"][SUBSET].astype("f")
    profile, travel = air.fields(g, *history)
    if not np.array_equal(np.isfinite(fine[..., 0]), g.mask[AREA]):
        raise ValueError("Invalid weather coverage")
    ok = air.state(history[-1], 2, g.mask)[1] & air.state(history[-2], 2, g.mask)[1]
    local = air.point(fine, longitude(at), job["valid"], job["lead"], ok[AREA])
    return np.array(at), profile, travel[AREA], local


def pack(
    root: Path, out: Path, split: str, shard: int = 0, shards: int = 1, limit: int = 0
) -> None:
    if split not in ("train", "dev") or not 0 <= shard < shards <= 8:
        raise ValueError("Restricted to development and training")
    dest = out / split
    dest.mkdir(parents=True, exist_ok=True)
    total = 0
    start = time.monotonic()
    for i, (name, items) in enumerate(samples.plan(root, split).items()):
        if i % shards != shard:
            continue
        path = dest / f"{name}.npz"
        if path.is_file():
            with np.load(path) as f:
                if int(f["version"]) != VERSION or tuple(f["code"]) != KEY:
                    raise ValueError(f"Changed input definition {path}")
            continue
        if shutil.disk_usage(dest).free < 16 * 1024**3:
            raise OSError("Insufficient disk space")
        parts = {
            key: []
            for key in ("profile", "travel", "local", "labels", "weight", "cases")
        }
        for job, site in items:
            at, profile, travel, local = features(root, name, job)
            target = samples.observed(job, site, at)
            labels, weight = samples.aggregate(target)
            if (
                not weight.any()
                or (weight[~profile[AREA][..., 0].astype(bool)] > 0).any()
            ):
                raise ValueError("Target and forecast supports differ")
            for k, x in zip(
                ("profile", "travel", "local", "labels"),
                (profile, travel, local, labels),
                strict=True,
            ):
                parts[k].append(x.astype("f2"))
            parts["weight"].append(weight.astype("u1"))
            parts["cases"].append((job["issue"], job["lead"], job["valid"]))
        with path.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                code=KEY,
                version=VERSION,
                name=name,
                **{k: np.stack(v) for k, v in parts.items()},
            )
        path.with_suffix(".part").replace(path)
        total += len(items)
        LOG.info(
            "%s %s %d tiles saved %.1fs %.1f MiB",
            split,
            name,
            total,
            time.monotonic() - start,
            path.stat().st_size / 2**20,
        )
        if limit and total >= limit:
            break


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("split", choices=("train", "dev"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    pack(a.root, a.output, a.split, a.shard, a.shards, a.limit)
