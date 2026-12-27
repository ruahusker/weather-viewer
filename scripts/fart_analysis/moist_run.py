"""Time the pre-generation physics on a full-domain FART issue and stream hourly guides."""

from __future__ import annotations

import argparse
import logging
import resource
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import drivers, moist, national_cost
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env

LOG = logging.getLogger(__name__)


def run(
    root: Path,
    issue: int,
    km: int,
    levels: int,
    end: int,
    workers: int,
    step: int,
    tag: str,
    save: bool = True,
    plume: bool = True,
) -> dict:
    if end % 3 or not 3 <= end <= 60 or not tag.isalnum():
        raise ValueError("Invalid experiment")
    if shutil.disk_usage(root).free < 10 * 1024**3:
        raise RuntimeError("Check scratch storage")
    lib = moist.compile_model(root / "moist/bin")
    output = root / "moist" / tag
    output.mkdir(exist_ok=True, parents=True)
    if (output / "summary.json").exists():
        raise FileExistsError(output)
    dt = step or moist.DT[km]
    sig = freeze(
        output / "recipe.json",
        {
            "issue": issue,
            "end": end,
            "km": km,
            "levels": levels,
            "workers": workers,
            "dt": dt,
            "save": save,
            "plume": plume,
            "code": digest(moist.SOURCE),
            "interface": digest(Path(moist.__file__)),
            "runner": digest(Path(__file__)),
            "projection": digest(Path(national_cost.__file__)),
            "driver": digest(drivers.archive(root, issue)),
            "columns": moist.SAVED,
        },
    )
    started = time.monotonic()
    d = drivers.Driver.load(root, issue)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        g, path = national_cost.project(km // 3, d, Path(scratch), env.Weights(), end)
        cache = np.load(path, mmap_mode="r")
        mesh = moist.Domain.project(g, km)
        old = moist.reference(cache[0], mesh, levels)
        if not plume:
            old[2].fill(0)
        state = moist.Solver(lib, mesh, old, workers, dt)
        start = time.monotonic()
        LOG.info(
            "Issue %d, %d km %d layers %d cells x %d steps/h, prepared in %.2fs",
            issue,
            km,
            levels,
            state.n,
            state.steps,
            start - started,
        )
        steps = []
        for k in range(end // 3):
            future = moist.reference(cache[k + 1], mesh, levels)
            if not plume:
                future[2].fill(0)
            for j in range(3):
                h = k * 3 + j + 1
                tic = time.monotonic()
                v = state.advance(old, future, j)
                elapsed = time.monotonic() - tic
                row = moist.audit(v)
                if save:
                    p = output / f"f{h:02}.npy"
                    with p.with_suffix(".part").open("wb") as stream:
                        np.save(stream, np.ascontiguousarray(v[:, moist.FIELDS]))
                    p.with_suffix(".part").replace(p)
                    row["file"] = digest(p)
                row.update(lead=h, solve_s=elapsed, total_s=time.monotonic() - started)
                freeze(output / f"f{h:02}.json", row)
                steps.append(row)
                LOG.info(
                    "F%02d %.2fs total %.2fs wet %.3f rain %.4f/%.3f maxCFL %.3f water %.6f dp %.1f:%.1f wind %.1f",
                    h,
                    elapsed,
                    row["total_s"],
                    row["wet_fraction"],
                    row["means"]["rain"],
                    row["maxima"]["rain"],
                    row["maxima"]["max_cfl"],
                    row["water_max_mm"],
                    row["min_dp"],
                    row["maxima"]["pressure_change"],
                    row["maxima"]["wind_change"],
                )
            old = future
        del cache
    summary = {
        "recipe": sig,
        "count": state.n,
        "start_s": start - started,
        "solve_s": sum(s["solve_s"] for s in steps),
        "total_s": time.monotonic() - started,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "hours": steps,
    }
    LOG.info(
        "Completed %s %.2fs %s",
        tag,
        summary["total_s"],
        freeze(output / "summary.json", summary),
    )
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag")
    p.add_argument("--km", type=int, choices=tuple(moist.DT), default=12)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--issue", type=int, default=485826)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--end", type=int, default=60)
    p.add_argument("--dt", type=int, default=0)
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--no-plume", action="store_true")
    a = p.parse_args()
    run(
        a.root,
        a.issue,
        a.km,
        a.layers,
        a.end,
        a.workers,
        a.dt,
        a.tag,
        not a.no_save,
        not a.no_plume,
    )
