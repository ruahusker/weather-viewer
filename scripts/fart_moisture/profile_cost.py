"""Check national diagnostic equivalence and CPU cost against deployed r27e.

Read only the retained FART grids and the three original, hash-checked
source modules. Always pass the original vertical weights. Alternate the
execution order by block and fail on any changed output or missing value.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import resource
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

from pipeline.plains import columns, profiles
from scripts.fart_moisture.issued import Columns

LOG = logging.getLogger(__name__)
REFERENCE = Path("data/plains/conus/promotion/r27e/plains")
PINS = {
    "columns": "183e4d7c99b77b9aa7af5d4c226e1713b766bd8727d4e0c650d5fa781a0c04cc",
    "profiles": "491f986f29b883e4a5a604bddb4ef073a9f1eddc399193952f58b30228be4df1",
    "parcels": "ad7f9b62ad593302207ff192c0f4f10b7f98174298801fdf921d46b6e5724f9e",
}
BLOCK = 8192


def reference(name: str) -> ModuleType:
    path = REFERENCE / f"{name}.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != PINS[name]:
        raise ValueError(f"Wrong baseline file {path}")
    key = f"pipeline.plains._r27e_{name}"
    spec = importlib.util.spec_from_file_location(key, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def anchors(s: Columns, h: int) -> tuple:
    if h <= 60:
        return s.profile(h)
    left, right = s.join
    a = np.array(s.surface[h, s.cells], copy=True)

    def raw(hour: int) -> np.ndarray:
        return (s.projection @ s.anchors[hour].reshape(s.anchors.shape[1], -1)).reshape(
            -1, 8, 5
        )

    b = raw(h)
    if left < h < right:
        _, last = s.profile(left)
        b += (last - raw(left)) * ((right - h) / (right - left))
    columns.limit_pressure(a, b)
    return a, b


def check(s: Columns, h: int, before: ModuleType, models: dict) -> dict:
    a, b = anchors(s, h)
    lead = s.init + h
    echo = s.reader._row("reflectivity", h)[s.cells] if h <= 60 else None
    perf = {k: [] for k in models}
    digest = hashlib.sha256()
    for i in range(0, len(a), BLOCK):
        w = slice(i, i + BLOCK)
        values = {}
        for key in list(models) if (i // BLOCK + h) % 2 else list(models)[::-1]:
            mod = before if key == "before" else profiles
            warm = np.empty(len(a[w]), np.float32)
            t0 = time.process_time_ns()
            out = mod.Columns.compute(
                models[key],
                lead,
                a[w],
                b[w],
                comparisons=True,
                warmest=warm,
                inflow=True,
                reflectivity=echo[w] if echo is not None else None,
            )
            perf[key].append(time.process_time_ns() - t0)
            out["winter"] = warm
            values[key] = out
        if values["before"].keys() != values["after"].keys():
            raise ValueError("Changed diagnostics")
        for name, v in values["before"].items():
            other = values["after"][name]
            if v.dtype != other.dtype or not np.array_equal(v, other, equal_nan=True):
                unequal = (v != other) & ~(np.isnan(v) & np.isnan(other))
                raise ValueError(
                    f"Changed F{h:02d} {name} at block {i} count {unequal.sum()}"
                )
            digest.update(other.tobytes())
    result = {
        "lead": h,
        "cells": len(a),
        "fields": list(values["before"]),
        "sha256": digest.hexdigest(),
        "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    for k, x in perf.items():
        result[k] = sum(x) / 1.0e9
    LOG.info(
        "F%02d all %d x %d equal CPU %.3f to %.3fs max %.1f MiB",
        h,
        len(a),
        len(out),
        result["before"],
        result["after"],
        result["peak_kib"] / 1024,
    )
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    p.add_argument("output", type=Path)
    p.add_argument("--leads", nargs="+", type=int, required=True)
    p.add_argument("--step", type=int, default=1)
    args = p.parse_args()
    if (
        args.output.exists()
        or min(args.leads) < 0
        or max(args.leads) > 84
        or args.step < 1
    ):
        p.error("Check forecast hours and output")
    original = reference("profiles")
    original.extended = reference("parcels").extended
    c = reference("columns")
    src = Columns(args.root, args.stamp, slice(None, None, args.step))
    path = src.reader.folder / "vertical.npz"
    versions = {
        "before": SimpleNamespace(model=c.Interpolator.load(path)),
        "after": SimpleNamespace(model=columns.Interpolator.load(path)),
    }
    report = {
        "r27e": PINS,
        "stamp": args.stamp,
        "step": args.step,
        "candidate": {
            k: hashlib.sha256(Path(f"pipeline/plains/{k}.py").read_bytes()).hexdigest()
            for k in PINS
        },
        "runs": [],
    }
    # Remove the first-use import and BLAS cost for both arms.
    p0, t0 = src.profile(1)
    for k, mod in [("before", original), ("after", profiles)]:
        mod.Columns.compute(
            versions[k],
            src.init + 1,
            p0[:BLOCK],
            t0[:BLOCK],
            comparisons=True,
            inflow=True,
            warmest=np.empty(len(p0[:BLOCK]), np.float32),
            reflectivity=np.zeros(len(p0[:BLOCK]), np.float32),
        )
    del p0, t0
    for h in args.leads:
        report["runs"].append(check(src, h, original, versions))
        args.output.with_suffix(".part").write_text(json.dumps(report, indent=2) + "\n")
    args.output.with_suffix(".part").replace(args.output)


if __name__ == "__main__":
    main()
