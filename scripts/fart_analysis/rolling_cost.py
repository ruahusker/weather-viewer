"""Measure the full national hourly state update on one machine.

The clock starts with saved FART station data. No radar rendering, network
transport or publication is included. Temporary arrays are released on exit.
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains.kinematics import Geometry
from scripts.fart_analysis import drivers, feedback
from scripts.fart_analysis import national_cost as timing
from scripts.fart_analysis.calendar import digest
from scripts.fart_moisture import environment as env

LOG = logging.getLogger(__name__)


@dataclass
class Mesh:
    geometry: Geometry

    @property
    def mask(self) -> np.ndarray:
        return self.geometry.mask

    @property
    def n(self) -> int:
        return int(self.mask.sum())


def raw(path: Path, h: int) -> feedback.Weather:
    x, u, _ = timing.background(np.load(path, mmap_mode="r"), h)
    a = feedback.Weather.raw(x, u[:, :6])
    # Avoid keeping the eight-level source layout alive through the pass.
    a.pressure = a.pressure.copy()
    a.temp = a.temp.copy()
    return a


def run(root: Path, t: int, km: int, end: int) -> None:
    if shutil.disk_usage(root).free < 18 * 1024**3:
        raise RuntimeError("Check available storage")
    output = root / "cost" / f"rolling-{t}-{km}-{end}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    started = time.monotonic()
    d = drivers.Driver.load(root, t)
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        g, path = timing.project(km // 3, d, Path(scratch), env.Weights(), end)
        mesh = Mesh(g)
        solver = feedback.Update(mesh, km)
        state = base = raw(path, 0)
        stamp = time.monotonic()
        LOG.info("%d km %d columns ready %.1fs", km, mesh.n, stamp - started)
        stats = []
        for h in range(1, end + 1):
            tic = time.monotonic()
            next_hour = raw(path, h)
            state, water, budget = solver.step(state, base, next_hour)
            base = next_hour
            # Report actual state changes after relaxation and clipping.
            diff = state.change(base)
            use = state.ok & base.ok
            rms = [
                float(np.sqrt(np.mean(k[use] ** 2, dtype="d")))
                for k in np.moveaxis(diff, -1, 0)
            ]
            stats.append(
                {
                    "lead": h,
                    "rms": rms,
                    "seconds": time.monotonic() - tic,
                    "wet": float(np.mean(water > 0)),
                    "closure": budget.residual,
                    "dp": float(abs(state.pressure - base.pressure).max()),
                }
            )
            del water, budget, diff
            if h in (1, 3, 12, 24, 36, 48, end):
                LOG.info(
                    "%d km F%02d %.1fs temp RH U V RMS %s",
                    km,
                    h,
                    time.monotonic() - started,
                    np.round(rms, 4),
                )
        finished = time.monotonic()
        record = {
            "start": t,
            "km": km,
            "columns": mesh.n,
            "end": end,
            "records": stats,
            "projection_s": stamp - started,
            "update_s": finished - stamp,
            "total_s": finished - started,
            "max_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "cache_bytes": path.stat().st_size,
            "solver": digest(Path(feedback.__file__)),
            "source": digest(drivers.archive(root, t)),
            "script": digest(Path(__file__)),
        }
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    LOG.info("Rolling forecast %.1fs %s", record["total_s"], digest(output))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--issue", type=int, default=482186)
    p.add_argument("--km", type=int, choices=(3, 6, 9, 15), default=3)
    p.add_argument("--end", type=int, choices=range(3, 61, 3), default=60)
    a = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    run(a.root, a.issue, a.km, a.end)
