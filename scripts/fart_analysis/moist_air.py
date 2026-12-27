"""Independent physical check of the atmosphere that precedes simulated echoes.

Save changes from the same-launch guide at pressure levels and locations of
upper-air stations. Only fixed station locations, schedules and forecast inputs
are used. Compare to subsequent balloon observations in a different program.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import (
    background,
    drivers,
    mapping,
    moist,
    moist_tight,
    national_cost,
    resolution,
    rolling_cost,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env
from scripts.fart_moisture.orbit_weather import sites

LOG = logging.getLogger(__name__)
LEVELS = background.P
COUNT = 12


def isobars(mass: np.ndarray, fields: np.ndarray, rotate: np.ndarray) -> tuple:
    """Sample potential temperature, q and centered flow within the column."""
    n, l, _ = fields.shape
    p = moist.LID + mass[:, None] * (1.0 - (np.arange(l, dtype="f") + 0.5) / l)
    ok = (LEVELS <= p[:, :1]) & (LEVELS >= p[:, -1:])
    index = np.clip((p[:, :, None] > LEVELS).sum(1), 1, l - 1)
    rows = np.arange(n)[:, None]
    bottom = p[rows, index - 1]
    top = p[rows, index]
    fraction = np.clip(np.log(bottom / LEVELS) / np.log(bottom / top), 0, 1)[..., None]
    v = (1 - fraction) * fields[rows, index - 1] + fraction * fields[rows, index]
    theta, q, u, v = np.moveaxis(v, -1, 0)
    t = theta * (LEVELS / 1000.0) ** (287.05 / 1004.0) - 273.15
    vapor = q * LEVELS / (0.622 + 0.378 * q)
    humidity = (100.0 * vapor / (6.112 * np.exp(17.67 * t / (t + 243.5)))).clip(0, 100)
    a, b, c, d = rotate.T[:, :, None]
    det = a * d - b * c
    if (abs(det) < 0.25).any():
        raise ValueError("Degenerate grid rotation")
    physical = np.stack(
        (t, humidity, (d * u - c * v) / det, (a * v - b * u) / det), axis=-1
    )
    if not np.isfinite(physical).all():
        raise ValueError("Invalid atmospheric sample")
    return physical, ok


def station_delta(
    s: moist.Solver, left: tuple, right: tuple, phase: float, points: mapping.Stencil
) -> tuple:
    # Take corrections at the four bracketing columns for each station.
    # The same averaging on faces applies to the guide and solver state.
    ix = points.pick.ravel()
    nb = s.mesh.nb[ix]
    rotate = s.mesh.rotate[ix]
    state = s.state[ix]
    actual = state[..., [0, 1, 4, 5]].copy()

    def blend(k: int, j: np.ndarray) -> np.ndarray:
        return left[k][j] * (1.0 - phase) + right[k][j] * phase

    guide = blend(1, ix)
    for m in (0, 1):
        start, end = nb[:, 2 * m + 1], nb[:, 2 * m]
        actual[..., 2 + m] = 0.5 * (state[..., 4 + m] + s.state[start, :, 4 + m])
        guide[..., 2 + m] = 0.25 * (
            blend(1, start)[..., 2 + m]
            + 2 * guide[..., 2 + m]
            + blend(1, end)[..., 2 + m]
        )
    base, valid = isobars(blend(0, ix), guide, rotate)
    outcome, active = isobars(s.mass[ix], actual, rotate)
    delta = (outcome - base).reshape(len(points.pick), 4, len(LEVELS), 4)
    use = (valid & active).reshape(len(points.pick), 4, len(LEVELS))
    w = points.weight[:, :, None] * use
    amount = w.sum(1)
    change = (w[..., None] * delta).sum(1) / np.maximum(0.5, amount[..., None])
    return change.astype("f"), amount.astype("f")


def advance(
    root: Path,
    folder: Path,
    t: int,
    km: int,
    workers: int,
    lib,
    weights,
    xy: np.ndarray,
) -> tuple:
    schedule = background.schedule(t)
    d = drivers.Driver.load(root, t)
    last = (int(schedule[-1]) + 2) // 3 * 3
    step = km // 3
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        g, path = national_cost.project(step, d, Path(scratch), weights, last)
        points = mapping.Stencil.create(rolling_cost.Mesh(g), (xy - step // 2) / step)
        cache = np.load(path, mmap_mode="r", allow_pickle=False)
        mesh = moist.Domain.project(g, km)
        old = moist.reference(cache[0], mesh, COUNT)
        s = moist.Solver(lib, mesh, old, workers, moist.DT[km])
        values = []
        support = []
        budget = []
        for h in range(1, int(schedule[-1]) + 1):
            j = (h - 1) % 3
            if j == 0:
                following = moist.reference(cache[(h - 1) // 3 + 1], mesh, COUNT)
            row = moist.audit(s.advance(old, following, j))
            budget.append([row["maxima"]["max_cfl"], row["water_max_mm"]])
            if h in schedule:
                value, mask = station_delta(s, old, following, (j + 1) / 3.0, points)
                values.append(value)
                support.append(mask)
            if j == 2:
                old = following
        del cache
    return np.stack(values), np.stack(support), np.asarray(budget)


def run(root: Path, km: int, workers: int, stripe: int) -> None:
    times = list(moist_tight.select(resolution.groups(root, 2025)))
    if len(times) != 24 or len({t // 24 for t in times}) != 24:
        raise ValueError("Schedule changed")
    path = root / "moist" / f"air{km}"
    path.mkdir(exist_ok=True)
    loc = sites()
    xy = np.array([loc["rows"], loc["cols"]])
    if xy.shape != (2, 77):
        raise ValueError("Check station layout")
    sig = freeze(
        path / "method.json",
        {
            "model": digest(moist.SOURCE),
            "interface": digest(Path(moist.__file__)),
            "code": digest(Path(__file__)),
            "weights": "unscaled physical differences and a 0.1 fixed-share check",
            "dates": times,
            "km": km,
            "layers": COUNT,
            "levels": LEVELS.tolist(),
            "threads": workers,
            "xy": xy.tolist(),
            "sites": loc["ids"],
            "source": resolution.DEV,
            "verification": "all five following 00/12 UTC launches, actual atmospheric levels only",
        },
    )
    lib = moist.compile_model(root / "moist/bin")
    weights = env.Weights()
    start = time.monotonic()
    files = {}
    for j, t in enumerate(times[stripe::2], 1):
        dest = path / f"{t}.npz"
        begin = time.monotonic()
        source = digest(drivers.archive(root, t))
        if not dest.exists():
            values, support, audit = advance(
                root, path, t, km, workers, lib, weights, xy
            )
            with dest.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f,
                    method=sig,
                    source=source,
                    issue=t,
                    h=background.schedule(t),
                    values=values,
                    support=support,
                    audit=audit,
                )
            dest.with_suffix(".part").replace(dest)
        with np.load(dest, allow_pickle=False) as f:
            if (
                int(f["issue"]) != t
                or str(f["method"]) != sig
                or str(f["source"]) != source
                or f["values"].shape != (5, 77, 6, 4)
                or not np.isfinite(f["values"]).all()
                or not np.array_equal(f["h"], background.schedule(t))
            ):
                raise ValueError("Stale physical forecast")
        files[str(t)] = digest(dest)
        LOG.info(
            "Air %d %d/12 issue %d %.1fs total %.1fs",
            km,
            j,
            t,
            time.monotonic() - begin,
            time.monotonic() - start,
        )
    LOG.info(
        "Sealed %s",
        freeze(path / f"receipt-{stripe}.json", {"method": sig, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--km", type=int, default=12, choices=(12, 30))
    p.add_argument("--workers", type=int, default=7, choices=range(1, 9))
    p.add_argument("--stripe", type=int, required=True, choices=(0, 1))
    a = p.parse_args()
    run(a.root, a.km, a.workers, a.stripe)
