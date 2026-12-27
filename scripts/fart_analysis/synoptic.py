"""Calibrate launch departures using *delayed* observed 00/12 UTC flights.

At these hours FART still sees the previous balloon, never the one being
launched. Compute the predictors first. A different program handles labels.
Only the 2023-24 fitting dates and 2025 development dates can be processed.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from pipeline.atms import MONIKER
from pipeline.plains.forecast import interpolate_profiles
from pipeline.plains.observations import hour, instant
from scripts.fart_analysis.background import Projection
from scripts.fart_analysis.beams import flow
from scripts.fart_analysis.calendar import days
from scripts.fart_analysis.drivers import clocks
from scripts.fart_analysis.satellite import filename, read
from scripts.fart_moisture.forecasts import Frozen, Inputs
from scripts.fart_moisture.microwave_swaths import Pass, sample

LOG = logging.getLogger(__name__)
YEARS = (2023, 2024, 2025)


def times(year: int) -> np.ndarray:
    if year not in YEARS:
        raise ValueError(
            "Extra 00/12 UTC predictors are for training and development only"
        )
    return np.array([hour(d) + h for d in days(year) for h in (0, 12)])


def run(root: Path, device: str) -> None:
    folder = root / "synoptic"
    folder.mkdir(exist_ok=True)
    project = Projection(root)
    mesh = project.mesh
    grid = project.mapper
    model = Frozen(device)
    order = np.argsort(model.base.ids)
    for year in YEARS:
        ts = times(year)
        inputs = Inputs(int(ts[0] - 16), int(ts[-1]))
        for i in range(0, len(ts), 6):
            chunk = ts[i : i + 6]
            surface, balloon, last = clocks(chunk)
            if not np.array_equal(last, chunk - 12):
                raise ValueError("No concurrent sounding may enter a launch")
            w = inputs.hist.inputs(chunk)
            if not (w.age == 12).all():
                raise ValueError("Wrong observation clock")
            s = model.predict(inputs, surface, np.array([0, 3]))[0][:, 1]
            older = model.predict(inputs, balloon, np.array([0, 2]))[2]
            a = interpolate_profiles(inputs.hist.inputs(balloon), older)[:, 2]
            g, raw, air = model.predict(inputs, chunk, np.array([0, 3]))
            r, f = (
                interpolate_profiles(w, prediction)[:, 0] for prediction in (raw, air)
            )
            for j, t in enumerate(chunk):
                dest = folder / f"{t}.npz"
                if dest.exists():
                    continue
                t = int(t)
                state = grid.env.initial(w.surface[j : j + 1, 0])
                ground, upper, _ = grid.prepare(state, t, 0, g[j, 0], r[j], f[j], False)
                passes = []
                issue = instant(t)
                day = issue.replace(hour=0)
                for sat in MONIKER:
                    src = root.parent / "orbits/data" / filename(sat, day)
                    beams = read(src, sat, day)
                    q, age = beams.at(issue)
                    passes.extend(Pass.split(int(sat[1:]), q, age))
                obs = sample(
                    passes, mesh.nodes, flow(upper[: mesh.n, :6], ground[: mesh.n]), 0
                )
                with dest.with_suffix(".part").open("wb") as file:
                    np.savez(
                        file,
                        t=t,
                        previous=last[j],
                        s=w.surface[j, 0],
                        a=w.upper[j, 0],
                        expect_s=s[j, order],
                        expect_a=a[j],
                        ground=ground,
                        air=upper[:, :6],
                        beam=obs,
                    )
                dest.with_suffix(".part").replace(dest)
            LOG.info("%s %d/%d", year, i + len(chunk), len(ts))
        del inputs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    run(args.root, args.device)
