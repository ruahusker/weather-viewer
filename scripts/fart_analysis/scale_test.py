"""M1 timing probe for a complete national grid and a partial physics pass.

Use an archived FART launch for the background. Diagnose water supply in
five layers, then move a paired perturbation on the existing wind analysis
for the first 12 hours. This estimates the cost of the existing solvers.
It cannot estimate the forecast skill of a future dynamical core.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import resource
from pathlib import Path
from time import perf_counter as clock

import cv2
import numpy as np
import torch

from scripts.fart_analysis import background, supply, transport
from scripts.fart_analysis.calendar import digest
from scripts.fart_moisture import environment as env
from scripts.fart_moisture import spatial_air as air

LOG = logging.getLogger(__name__)


def measure(weights: env.Weights, launch: tuple, step: int) -> dict:
    st, init, times, surface, raw, air_out = launch
    start = clock()
    grid = env.Grid.strip(
        weights, slice(step // 2, None, step), slice(step // 2, None, step)
    )
    flow = transport.Flow.build(grid)
    a = grid.begin(st.surface[:, 0], init, times, surface, raw, air_out)
    setup = clock() - start
    start = clock()
    ground = []
    upper = []
    for h in (0, 3, 6, 9, 12):
        i = int(np.flatnonzero(times == h)[0])
        s, u, _ = grid.prepare(a, init, h, surface[i], raw[i], air_out[i], False)
        ground.append(s)
        upper.append(u[:, :6].copy())
    w = background.Weather(
        init, np.stack(ground), np.stack(upper), np.empty(0), np.empty(0)
    )
    projection = clock() - start
    # Difference of two FART projections at issue only. It affects neither
    # the operational forecast nor the selection of a preferred resolution.
    first = grid.profile(raw[0])[: grid.n, :6]
    current = w.air[0]
    mask = background.valid(current, w.ground[0])
    change = np.zeros((*mask.shape, 3), "f")
    change[..., 0] = (
        env.rh(current[..., 0], current[..., 1]) - env.rh(first[..., 0], first[..., 1])
    ).clip(-15, 15)
    change[..., 1:] = (current[..., 2:4] - first[..., 2:4]) * transport.KNOT
    change[~mask] = 0
    control = change.copy()
    control[..., 0] = 0
    start = clock()

    def frame(i: int) -> np.ndarray:
        x = np.column_stack((w.ground[i], w.air[i, :, :5].reshape(grid.n, -1)))
        v = np.full((*grid.mask.shape, 31), np.nan, "f")
        v[grid.mask] = x
        return v

    x = frame(0)
    p, _ = air.fields(grid.geometry, x, x, x)
    encoded = clock() - start
    diag = []
    for _ in range(4):
        start = clock()
        z = supply.physics(p[None], grid.geometry)
        diag.append(clock() - start)
        if not np.isfinite(z).all() or not z.any():
            raise ValueError("Invalid water supply")
        del z
    del p
    start = clock()
    r = transport.evolve(flow, w, change, control, last=12)
    seconds = clock() - start
    if not np.isfinite(r.fields).all():
        raise ValueError("Transport failed")
    result = {
        "spacing_km": step * 3,
        "columns": grid.n,
        "active_levels": int(mask.sum()),
        "issue": init,
        "setup_s": setup,
        "five_backgrounds_s": projection,
        "encode_s": encoded,
        "water_s": diag,
        "transport12_s": seconds,
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "max_closure": float(r.maximum_closure),
        "max_change": float(np.abs(r.fields[0]).max()),
    }
    LOG.info("%s", json.dumps(result, allow_nan=False))
    return result


def run(folder: Path, path: Path) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    src = folder / "v1"
    candidate = min(
        f
        for f in (src / "stations").glob("*-13.npz")
        if 482136 <= int(f.stem.split("-")[0]) < 490896
    )
    launch = env.station_launch(
        src,
        {"key": candidate.stem, "issue": int(candidate.stem.split("-")[0]), "lead": 13},
    )
    start = clock()
    weights = env.Weights()
    data = {"source": digest(candidate), "weights_s": clock() - start, "results": []}
    for step in (10, 5, 10, 5):
        gc.collect()
        data["results"].append(measure(weights, launch, step))
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("path", type=Path)
    a = p.parse_args()
    run(a.folder, a.path)
