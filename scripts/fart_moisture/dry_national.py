"""Measure spatial echo changes and runtime on private national maps.

Use the same FART forecasts, winds and sharpener for every candidate.
Never open a radar outcome, and never write to a served grid directory.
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

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import column_change, distribution, dry_wake
from scripts.fart_moisture import field_national as old
from scripts.fart_moisture.forecasts import SHARP, check, sha
from scripts.fart_moisture.issued import Columns
from scripts.fart_moisture.national import archive, public_weather, raster
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)


def run(
    base: Path,
    out: Path,
    stamp: str,
    leads: list[int],
    names: list[str],
    count: int = 3,
) -> None:
    if not leads or min(leads) < 13 or max(leads) > 60 or len(set(leads)) != len(leads):
        raise ValueError("Expected F13–60")
    if not names or len(set(names)) != len(names):
        raise ValueError("Missing predictors")
    suite = dry_wake.designs()
    methods = {k: suite[k] for k in names}
    folder = out / stamp
    folder.mkdir(exist_ok=True, parents=True)
    src = Columns(base / "issued", stamp)
    sharp = gen.ReflGenCompanion(SHARP, check(SHARP), {}, seed=src.init)
    sharp.model.to(memory_format=torch.channels_last)
    field = old.Field(base, src.init, count=count)
    spec = {
        "stamp": stamp,
        "fits": field.fits,
        "count": count,
        "lead": leads,
        "spec": {k: asdict(v) for k, v in methods.items()},
        "code": {
            Path(p).name: sha(Path(p))
            for p in (
                __file__,
                column_change.__file__,
                dry_wake.__file__,
                distribution.__file__,
                old.__file__,
            )
        },
    }
    index = folder / "spec.json"
    if index.exists():
        if json.loads(index.read_bytes()) != spec:
            raise ValueError("Changed test spec")
    else:
        write(index, spec)
    for h in range(sharp.FIRST, max(leads) + 1):
        dest = folder / f"f{h:02d}.npz"
        p, up = src.profile(h)
        wind = sharp.noise.step(
            np.clip(raster(up[:, 2, 2], 10.0) * (1.852 / 3.0), -12, 12),
            np.clip(-raster(up[:, 2, 3]) * (1.852 / 3.0), -12, 12),
            rho=sharp.rho,
        )
        if h >= 10:
            field.step(h, p, up)
        if h not in leads or dest.exists():
            del p, up
            continue
        evaluate(
            field,
            src,
            sharp,
            h,
            wind,
            public_weather(src.reader, h, p, up),
            dest,
            methods,
            index,
        )
        del p, up


def evaluate(
    field: old.Field,
    src: Columns,
    sharp: gen.ReflGenCompanion,
    h: int,
    wind: np.ndarray,
    fine: np.ndarray,
    dest: Path,
    methods: dict,
    index: Path,
) -> None:
    results = {}
    time0 = time.process_time()
    coarse, pred = field.forecast(h, fine)
    t1 = time.process_time()
    dry = column_change.moist(field.geo, field.history[-2], field.history[-1])
    air = dry_wake.layer(dry, field.sample)
    t2 = time.process_time()
    high, details = old.strength(sharp, src.init + h, h, fine, wind, pred)
    t3 = time.process_time()
    wx = np.empty((*field.mask.shape, 5), "f")
    wx[:] = [0.0, 0.0, 0.0, 60.0, 0.0]
    wx[field.mask] = fine[:, [0, 1, 2, 10, 11]]
    s = distribution.Structure.prepare(field.mask, wind, high, wx)
    t4 = time.process_time()
    actual = src.reader._row("reflectivity", h)
    stats = {
        "issue": src.init,
        "h": h,
        "valid": src.init + h,
        "path": sha(index),
        "field": t1 - time0,
        "column": t2 - t1,
        "sharp": t3 - t2,
        "shared": t4 - t3,
        "coverage": {"published": old.coverage(actual)},
        "sharp_details": details,
        "cpu": {},
    }
    results["published"] = np.rint(actual * 100).astype("i2")
    results["coarse"] = coarse.astype("f2")
    results["sharp"] = np.rint(high[field.mask] * 100).astype("i2")
    del wx, high
    for name, method in methods.items():
        t = time.process_time()
        y = method.predict(s, pred, air)[field.mask]
        stats["cpu"][name] = time.process_time() - t
        if (
            not np.isfinite(y).all()
            or y.max() > gen.MAX_DBZ
            or np.any((y < 5) & (y != gen.CLEAR_DBZ))
        ):
            raise ValueError("Unphysical echo range")
        stats["coverage"][name] = old.coverage(y)
        results[name] = np.rint(y * 100).astype("i2")
    stats["peak_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats["finished"] = datetime.now(UTC).isoformat()
    archive(dest, meta=json.dumps(stats, allow_nan=False), **results)
    LOG.info("F%02d %s", h, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("stamp")
    p.add_argument("--leads", nargs="+", type=int, required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--count", type=int, default=3)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run(args.base, args.out, args.stamp, args.leads, args.methods, args.count)
