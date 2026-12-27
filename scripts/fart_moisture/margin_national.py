"""Replay pressure-driven echo margins on unmodified issued national grids.

The private path consumes published FART reflectivity once, along with its
pre-existing texture, eligible station forecasts, pressure fields and local
precipitation. It does not run a second full national image generator. Cost
excludes replaying the archived inputs and includes the new probability grid.
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_moisture import (
    column_change,
    dry_wake,
    echo_evolution,
    echo_extent,
    echo_tables,
    storm_axis,
    storm_bands,
    storm_motion,
    storm_refresh,
    storm_synthesis,
)
from scripts.fart_moisture import field_national as f

LOG = logging.getLogger(__name__)


def rounded(a: np.ndarray) -> np.ndarray:
    return a.astype("f2").astype("f")


def context(
    field: f.Field,
    fine: np.ndarray,
    base: np.ndarray,
    noise: np.ndarray,
    probability: np.ndarray,
) -> storm_synthesis.State:
    """Use exactly the sampling, units and intermediate precision of radar patches."""
    prev, current = field.history[-2], field.history[-1]
    change = rounded(column_change.moist(field.geo, prev, current))
    air = dry_wake.layer(change, field.sample)
    wind = storm_motion.Wind.read(field.geo, current, field.sample)
    steering = wind.layer("700", 0.83)
    p = rounded(probability)
    cover = np.concatenate(
        [field.sample.interpolate(p), field.sample.interpolate(np.roll(p, 4, axis=-1))],
        -1,
    )
    mask = field.mask
    wx = np.empty((*mask.shape, 5), "f")
    wx[:] = [0, 0, 0, 60, 0]
    wx[mask] = rounded(fine[:, [0, 1, 2, 10, 11]])
    return storm_synthesis.State.compute(
        mask, wx, rounded(noise), base, cover.clip(0, 1), air, steering
    )


def check(candidate: np.ndarray, base: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if (
        candidate.shape != base.shape
        or mask.shape != base.shape
        or not np.isfinite(candidate).all()
        or np.any(candidate[~mask] != f.gen.CLEAR_DBZ)
        or np.any((candidate < 5) & (candidate != f.gen.CLEAR_DBZ))
        or candidate.max() > f.gen.MAX_DBZ
        or not np.array_equal(candidate >= 35, base >= 35)
        or not np.array_equal(candidate[base >= 35], base[base >= 35])
    ):
        raise ValueError("Changed core or invalid echo support")
    packed = np.rint(candidate[mask] * 100).astype("i2")
    if not np.array_equal(packed >= 3500, base[mask] >= 35):
        raise ValueError("Core changed in storage")
    return packed


def run(
    root: Path,
    stamp: str,
    output: Path,
    hours: list[int],
    options: list[str],
    count: int = 3,
    bands: bool = False,
    evolution: str | None = None,
    extent: bool = False,
) -> None:
    if (
        not hours
        or min(hours) < 13
        or max(hours) > 60
        or len(set(hours)) != len(hours)
        or not options
        or len(set(options)) != len(options)
        or (evolution and (bands or evolution not in echo_evolution.FITS))
        or (extent and not evolution)
        or output.exists()
        or root.resolve() not in output.resolve().parents
        or (output.resolve().parent != root.resolve() / "margin")
    ):
        raise ValueError("Fresh private output and valid forecast hours required")
    fit = None
    source = storm_bands if bands else storm_refresh
    if evolution:
        source = echo_extent if extent else echo_evolution
        path = root / "episodes" / "thermal" / f"{evolution}-0-1.npz"
        fit = echo_tables.Tables.load(path, final=True)
        if fit.tag != echo_evolution.FITS[evolution]:
            raise ValueError("Unexpected final transition fit")
    chosen = {k: source.designs()[k] for k in options}
    src = f.Columns(root / "issued", stamp)
    sharp = f.gen.ReflGenCompanion(f.SHARP, f.check(f.SHARP), {}, seed=src.init)
    field = f.Field(root, src.init, count=count)
    output.mkdir(parents=True)
    recipe = {
        "mode": "private",
        "stamp": stamp,
        "models": field.fits,
        "count": count,
        "hours": hours,
        "family": source.__name__,
        "transition_fit": fit.tag if fit is not None else None,
        "changes": {k: asdict(v) for k, v in chosen.items()},
        "code": {
            file.name: f.sha(file)
            for file in [
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (
                        f,
                        column_change,
                        storm_motion,
                        dry_wake,
                        storm_refresh,
                        storm_bands,
                        storm_axis,
                        storm_synthesis,
                        echo_tables,
                        echo_evolution,
                        echo_extent,
                    )
                ),
            ]
        },
    }
    f.write(output / "selection.json", recipe)
    start = time.monotonic()
    records = []
    for h in range(sharp.FIRST, max(hours) + 1):
        p, up = src.profile(h)
        z = sharp.noise.step(
            np.clip(f.raster(up[:, 2, 2], 10.0) * (1.852 / 3), -12, 12),
            np.clip(-f.raster(up[:, 2, 3]) * (1.852 / 3), -12, 12),
            rho=sharp.rho,
        )
        begin = time.process_time()
        if h >= 10:
            field.step(h, p, up)
        capture = time.process_time() - begin
        if h not in hours:
            del p, up, z
            continue
        fine = f.public_weather(src.reader, h, p, up)
        base = f.raster(src.reader._row("reflectivity", h), f.gen.CLEAR_DBZ)
        del p, up
        t1 = time.process_time()
        coarse, unused = field.forecast(h, fine)
        del unused
        t2 = time.process_time()
        state = context(field, fine, base, z, coarse)
        if fit is not None:
            predictors = echo_tables.national(field, fine, coarse, h)
            timing = fit.grid(predictors, field.sample, -1)
            del predictors
        del fine, z
        if bands or fit is not None:
            axis = storm_axis.Axis.read(field.geo, field.history[-1], field.sample)
            inputs = storm_bands.Band.build(state, base, axis)
            del axis
            if fit is not None:
                inputs = echo_evolution.Context.build(inputs, timing)
                del timing
        t3 = time.process_time()
        meta = {
            "issued": src.init,
            "valid": src.init + h,
            "lead": h,
            "capture": capture,
            "field": t2 - t1,
            "context": t3 - t2,
            "public": f.coverage(base[field.mask]),
        }
        maps = {"public": np.rint(base[field.mask] * 100).astype("i2")}
        for name, rule in chosen.items():
            t = time.process_time()
            rain = (
                rule.apply(inputs, h)
                if bands or fit is not None
                else rule.apply(state, h, base)
            )
            cost = time.process_time() - t
            maps[name] = check(rain, base, field.mask)
            meta[name] = {"cpu": cost, "coverage": f.coverage(rain[field.mask])}
            del rain
        del state
        if bands or fit is not None:
            del inputs
        meta.update(
            generated=datetime.now(UTC).isoformat(),
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        dest = output / f"f{h:02d}.npz"
        f.archive(dest, meta=json.dumps(meta, allow_nan=False), **maps)
        records.append({"path": dest.name, "hash": f.sha(dest), **meta})
        LOG.info(
            "%s F%02d %.1fs elapsed CPU %.2f + %.2f + %.2f s | RSS %.0f MiB",
            stamp,
            h,
            time.monotonic() - start,
            t2 - t1,
            t3 - t2,
            cost,
            meta["peak_kib"] / 1024,
        )
    f.write(
        output / "receipt.json",
        {"experiment": f.sha(output / "selection.json"), "hours": records},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    p.add_argument("output", type=Path)
    p.add_argument("--hours", type=int, nargs="+", required=True)
    method = p.add_mutually_exclusive_group()
    method.add_argument("--bands", action="store_true")
    method.add_argument("--evolution", choices=tuple(echo_evolution.FITS))
    p.add_argument(
        "--extent",
        action="store_true",
        help="Apply the postprocessing rule to the transition model",
    )
    p.add_argument("--options", nargs="+", required=True)
    p.add_argument("--members", type=int, default=3)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run(
        args.root,
        args.stamp,
        args.output,
        args.hours,
        args.options,
        args.members,
        args.bands,
        args.evolution,
        args.extent,
    )
