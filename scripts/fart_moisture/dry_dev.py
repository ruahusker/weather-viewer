"""Quantify spatial extent, dry-cell intrusion and structure on 2025 alone."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_moisture import column_dev, distribution, dry_wake, metrics
from scripts.fart_moisture.distribution_cache import ORDER
from scripts.fart_moisture.environment import STRIDE, TILE
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.placement import matched

LOG = logging.getLogger(__name__)
LEVELS = (5.0, 20.0, 35.0)


def structure(data: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Measure normalized area on small objects, size of the largest object and two scales of spatial correlation."""
    if data.shape != valid.shape:
        raise ValueError("Unequal support")
    rows = []
    for k in [5.0, 20.0]:
        active = (data >= k) & valid
        n = active.sum()
        if not n:
            rows.append([0] * 9)
            continue
        _, _, stats, _ = cv2.connectedComponentsWithStats(
            active.astype("u1"), connectivity=8
        )
        sizes = stats[1:, cv2.CC_STAT_AREA]
        row = [
            n,
            len(sizes),
            sizes[sizes < 30].sum(),
            sizes[sizes >= 100].sum(),
            sizes.max(),
        ]
        for offset in (3, 12):
            total, both = 0, 0
            for axis in (0, 1):
                a, b = (np.moveaxis(x, axis, 0) for x in (active, valid))
                total += (a[offset:] & b[:-offset]).sum() + (
                    a[:-offset] & b[offset:]
                ).sum()
                both += 2 * (a[offset:] & a[:-offset]).sum()
            row.extend([total, both])
        rows.append(row)
    return np.asarray(rows, float)


def simulate(row: dict, fields: np.ndarray, variants: dict) -> tuple:
    masks = row["support"]
    wx = row["wx"].astype("f")
    noise = row["noise"].astype("f")
    previous = row["reference"]
    sampler = Interpolation(row["coarse"], (TILE, TILE), TILE // 2 % STRIDE)
    p = row["forecast"][1].astype("f")
    cover = np.concatenate(
        (sampler.interpolate(p), sampler.interpolate(np.roll(p, 4, axis=-1))), axis=-1
    )
    cover = np.clip(cover, 0.0, 1.0)
    air = dry_wake.layer(fields, sampler)
    s = distribution.Structure.prepare(masks, noise, previous[2], wx)
    values = np.stack([v.predict(s, cover, air) for v in variants.values()])
    return np.concatenate((previous, values)), cover, air


def evaluate(base: Path, dest: Path, variants: dict, step: int, until: int) -> None:
    if not 1 <= step <= 50 or dest.exists() or set(variants) & set(ORDER):
        raise ValueError("Invalid development test path or configuration")
    names = (*ORDER, *variants)
    start = time.monotonic()
    records = []
    for i, (row, fields) in enumerate(column_dev.pairs(base)):
        if i % step:
            continue
        maps, cover, _ = simulate(row, fields, variants)
        obs = row["observed"]
        match = metrics.Match(obs, maps[0])
        dry = (cover[..., 1] < 0.06) & (row["wx"][..., 0] < 0.08) & match.valid
        for_echo = np.concatenate([maps, obs[None]])
        records.append(
            {
                "valid": row["valid"],
                "sites": row["name"],
                "leads": row["lead"],
                "largest": metrics.largest_echo(obs),
                "scores": np.stack([match.score(y) for y in maps]),
                "placement": matched(match, maps),
                "shape": np.stack([structure(x, match.valid) for x in for_echo]),
                "dry": np.stack(
                    [((for_echo >= t) & dry).sum((-2, -1)) for t in LEVELS], axis=-1
                ),
                "low": dry.sum(),
            }
        )
        if len(records) % 250 == 0 or len(records) == 1:
            LOG.info("%s evaluated in %.1fs", len(records), time.monotonic() - start)
        if until and len(records) == until:
            break
    params = {
        "variants": {k: asdict(v) for k, v in variants.items()},
        "step": step,
        "cache": column_dev.CACHE,
        "code": sha(Path(dry_wake.__file__)),
        "profiles": sha(base / "dry2" / "index.json"),
        "until": until,
    }
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            meta=json.dumps(params, allow_nan=False),
            methods=names,
            levels=metrics.LEVELS,
            columns=metrics.TOTALS,
            **{k: np.stack([r[k] for r in records]) for k in records[0]},
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("%s cases saved in %.1fs", len(records), time.monotonic() - start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("path", type=Path)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--until", type=int, default=0)
    p.add_argument("--methods", nargs="+")
    a = p.parse_args()
    variants = dry_wake.designs()
    if a.methods:
        variants = {k: variants[k] for k in a.methods}
    evaluate(a.base, a.path, variants, a.step, a.until)
