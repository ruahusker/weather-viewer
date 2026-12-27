"""Replay 500 hPa maps, vertical interpolation and diagnostics on issued FART data.

This replay is a rollout check. It uses no verifying weather and does not
score accuracy. Check compact coding and exact invariance of other anchors
and all interpolated quantities except moisture from 700 to 400 hPa.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pipeline.plains import atms_adjust, columns, humidity500, profiles
from pipeline.plains.archive import catalog
from pipeline.plains.grids import pack, unpack
from pipeline.plains.observations import instant
from pipeline.plains.products import rh
from pipeline.plains.records import coordinates
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.issued import Columns

LOG = logging.getLogger(__name__)
BASE = Path("data/plains/conus/releases/fart-conus-v2a")
K = humidity500.K


def summaries(x: np.ndarray, y: np.ndarray, name: str = "map") -> dict:
    if x.shape != y.shape or np.isinf(x).any() or np.isinf(y).any():
        raise ValueError(f"Invalid {name} comparison")
    valid_a, valid_b = np.isfinite(x), np.isfinite(y)
    # Both of these diagnoses have explicit physical missingness. Count
    # gains and losses separately from changes on the overlap.
    if name not in {"precip_type", "pbl_height"} and not np.array_equal(
        valid_a, valid_b
    ):
        raise ValueError(f"Changed coverage for {name}")
    diff = abs(x - y)[valid_a & valid_b]
    return {
        "lost": int(np.count_nonzero(valid_a & ~valid_b)),
        "gained": int(np.count_nonzero(valid_b & ~valid_a)),
        "n": int(diff.size),
        "mae": float(diff.mean()) if len(diff) else None,
        "max": float(diff.max(initial=0)),
        "changed": int(np.count_nonzero(diff)),
    }


def diagnose(
    src: Columns,
    model: columns.Interpolator,
    ground: np.ndarray,
    up: np.ndarray,
    original: np.ndarray,
    h: int,
) -> dict:
    stamp = src.init + h
    # Sample all parts of the map with a stride coprime to the regular
    # pressure grid. Include terrain and precipitation in both branches.
    use = slice(None, None, max(1, len(ground) // 8192))
    t = ground[use]
    before = up[use].copy()
    before[:, K, 1] = original[use]
    after = up[use]
    valid = np.full(len(t), stamp)
    echo = src.reader._row("reflectivity", h)[src.cells][use]
    results = []
    for state, prior in ((before, None), (after, original[use])):
        f = model.profile(t, state, valid, original_dew500=prior)
        if not results:
            reference = f
        else:
            same = f.copy()
            allowed = (columns.PRESSURES > 400) & (columns.PRESSURES < 700)
            same[:, allowed, 1] = reference[:, allowed, 1]
            if not np.array_equal(same, reference, equal_nan=True):
                raise ValueError("Interpolation altered unrelated layers")
        a = SimpleNamespace(model=model, _dew500=prior)
        warm = np.empty(len(t), "f")
        out = profiles.Columns.compute(
            a,
            stamp,
            t,
            state,
            comparisons=True,
            warmest=warm,
            inflow=True,
            reflectivity=echo,
        )
        out["warmest"] = warm
        results.append(out)
    compare = {k: summaries(results[0][k], results[1][k], k) for k in results[0]}
    for k in ("shear_01km", "shear_03km", "shear_06km", "frzlvl", "warmest"):
        if compare[k]["changed"]:
            raise ValueError(f"Interpolation altered {k}")
    return compare


def verify(root: Path, stamp: str, step: int, hours: list[int]) -> dict:
    if step <= 0 or not hours or not 0 <= min(hours) <= max(hours) <= 17:
        raise ValueError("Unknown hours or stride")
    if sha(BASE / "manifest.json") != atms_adjust.PARENT:
        raise ValueError("Wrong FART version")
    cells = (
        np.arange(
            json.loads((root / "issued" / stamp / "index.json").read_bytes())["cells"],
            dtype="i",
        )
        if step != 1
        else slice(None)
    )
    if step != 1:
        cells = cells[::step]
    src = Columns(root / "issued", stamp, cells)
    if humidity500.KEY in src.layers.info:
        raise ValueError("Supplemented original")
    model = columns.Interpolator.load(BASE / "vertical.npz")
    corr, info = atms_adjust.predict(
        root / "humidity/choice",
        Path("data/observations/atms"),
        instant(src.init),
        src.anchors,
        coordinates(catalog()["balloons"]),
    )
    if corr is None:
        raise ValueError("No observed data")
    stats = []
    old = None
    for h in hours:
        g, u = src.profile(h)
        old_dew = u[:, K, 1].copy()
        p = u[:, K, 0]
        baseline = np.where(u[:, K, 4] > g[:, 5], rh(p, np.minimum(old_dew, p)), np.nan)
        key = "rh_500mb"
        issued = src.reader._row(key, h)[cells]
        stored = unpack(key, pack(key, baseline))
        if not np.array_equal(stored, issued, equal_nan=True):
            raise ValueError(
                f"Published control differs at F{h:02d} in {np.count_nonzero(stored != issued)} cells"
            )
        tick = time.process_time()
        a = corr.station(h)
        if a is not None:
            humidity500.apply(g, u, src.projection @ a)
        elapsed = time.process_time() - tick
        dew = u[:, K, 1]
        updated = np.where(u[:, K, 4] > g[:, 5], rh(p, np.minimum(dew, p)), np.nan)
        offered = unpack(key, pack(key, updated))
        magnitude = dew - old_dew
        valid = (g[:, 0] > 500.0) & (u[:, K, 4] > g[:, 5])
        if (
            np.max(abs(magnitude)) > 5.001
            or np.any((dew > p) & (magnitude != 0))
            or np.any(magnitude[~valid])
            or (h in (0, 17) and np.any(magnitude))
            or not np.isfinite(magnitude).all()
        ):
            raise ValueError("Invalid forecast correction")
        point = src.projection
        for j in (0, len(g) // 2, len(g) - 1):
            sl = slice(point.indptr[j], point.indptr[j + 1])
            w = np.concatenate([point.indices[sl], point.data[sl]]).astype("f")
            expected = corr.point(w, h, h + 1)[0]
            if (
                valid[j]
                and old_dew[j] <= p[j] + 5.0
                and expected != 0
                and np.minimum(p[j], old_dew[j] + expected.clip(-5.0, 5.0)) != dew[j]
            ):
                raise ValueError("Point disagrees with grid")
        row = {
            "h": h,
            "cells": len(g),
            "cpu": elapsed,
            "dew": summaries(old_dew, dew),
            "humidity": summaries(issued, offered),
        }
        if old is not None and h == stats[-1]["h"] + 1:
            row["hourly"] = summaries(old, magnitude)
        old = magnitude
        row["checks"] = diagnose(src, model, g, u, old_dew, h)
        stats.append(row)
        LOG.info(
            "F%02d %.4fs dew max %.4f RH %s",
            h,
            elapsed,
            row["dew"]["max"],
            row["humidity"],
        )
        del g, u, old_dew, stored, issued, updated, offered, dew, p
    return {
        "stamp": stamp,
        "step": step,
        "code": sha(Path(__file__)),
        "runs": stats,
        "support": info["anchors"],
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    p.add_argument("output", type=Path)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--hours", type=int, nargs="+", default=list(range(18)))
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    document = verify(args.root, args.stamp, args.step, args.hours)
    with args.output.open("x") as file:
        json.dump(document, file, sort_keys=True, allow_nan=False, indent=2)
