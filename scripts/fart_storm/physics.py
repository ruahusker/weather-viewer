"""Integrate same-launch national 6 km FART dynamics and retain native radar-area histories.

The operational forecast is untouched. No observed verification arrays enter this module.
Each output sequence contains h-2 through h+2. For each forecast the network will only
see the three states up to that lead. The pressure layers never extend below terrain.
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import drivers, moist, national_cost
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env
from scripts.fart_storm import cases

LOG = logging.getLogger(__name__)
SIZE = 80
KM = 6
LEVELS = 12
STEP = (12, 9)
DIAGNOSTICS = (
    "rain",
    "condensed",
    "evaporated",
    "mean_lift",
    "cloud",
    "falling",
    "import",
    "remaining",
    "pressure_change",
    "peak_lift",
    "plume_energy",
    "plume_water",
    "overturn",
)
FEATURES = (
    *DIAGNOSTICS,
    "low_u",
    "low_v",
    "steer_u",
    "steer_v",
    "low_q",
    "low_rh",
    "mid_rh",
    "theta_gap",
    "low_convergence",
    "low_moisture_convergence",
)
SELECT = [moist.OUTPUT.index(n) for n in DIAGNOSTICS]
DRIVER = "aa1fd2392edfbd82e02b9ec0fbc6dc57d36b33574ac752a44a31dfbc02df5fc3"


def addresses(mask: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Native point (i,j) coincides with 3 km point (2i+1,2j+1)."""
    if mask.ndim != 2 or mask.dtype != bool or at.ndim != 2 or at.shape[1] != 2:
        raise ValueError("Missing native geometry")
    offsets = at // 2 - SIZE // 2
    ids = np.full(mask.shape, -1, "i4")
    ids[mask] = np.arange(mask.sum(), dtype="i4")
    r = offsets[:, 0, None, None] + np.arange(SIZE)[None, :, None]
    c = offsets[:, 1, None, None] + np.arange(SIZE)[None, None, :]
    valid = (r >= 0) & (r < len(mask)) & (c >= 0) & (c < mask.shape[1])
    found = ids[np.clip(r, 0, len(mask) - 1), np.clip(c, 0, mask.shape[1] - 1)]
    return np.where(valid, found, -1), offsets * 2 + 1


def state_features(solver: moist.Solver, index: np.ndarray) -> np.ndarray:
    """Read the final transport state. Grid winds point to increasing column and row."""
    keep = index >= 0
    ids = index[keep]
    out = np.zeros((*index.shape, len(FEATURES)), "f2")
    for begin in range(0, len(ids), 24000):
        ix = ids[begin : begin + 24000]
        z = solver.state[ix, :8]
        theta, q = z[:, :, 0], z[:, :, 1]
        pm = moist.LID + solver.mass[ix, None] * (
            1 - (np.arange(8, dtype="f") + 0.5) / LEVELS
        )
        temp = theta * (pm / 1000) ** (287.05 / 1004) - 273.15
        vapor = 6.112 * np.exp(17.67 * temp / (temp + 243.5))
        sat = 0.622 * vapor / np.maximum(pm - 0.378 * vapor, 1)
        relative = np.clip(q / np.maximum(sat, 1e-8), 0, 1.5)
        # Mean of the two opposing face winds. Retain signed convergence
        # in inverse hours and upwind q flux convergence in g/kg/hour.
        conv = np.zeros((len(ix), 3), "f")
        moist_conv = np.zeros_like(conv)
        winds = []
        for j in (0, 1):
            pos, neg = solver.mesh.nb[ix, 2 * j : 2 * j + 2].T
            v = z[:, :, 4 + j]
            prev = solver.state[neg, :8, 4 + j]
            winds.append(0.5 * (v + prev))
            conv += prev[:, :3] - v[:, :3]
            inflow = np.where(prev[:, :3] >= 0, solver.state[neg, :3, 1], q[:, :3])
            leaving = np.where(v[:, :3] >= 0, q[:, :3], solver.state[pos, :3, 1])
            moist_conv += prev[:, :3] * inflow - v[:, :3] * leaving
        u, v = winds
        extra = np.column_stack(
            (
                u[:, :3].mean(1),
                v[:, :3].mean(1),
                u[:, 2:8].mean(1),
                v[:, 2:8].mean(1),
                q[:, :3].mean(1) * 1000,
                relative[:, :3].mean(1),
                relative[:, 3:7].mean(1),
                theta[:, 5] - theta[:, 0],
                conv.mean(1) * 3.6 / KM,
                moist_conv.mean(1) * 3600 / KM,
            )
        )
        vals = np.column_stack((solver.history[ix[:, None], SELECT], extra))
        if not np.isfinite(vals).all() or np.abs(vals).max() > 65000:
            raise ValueError("Invalid native features")
        if not begin:
            target = np.empty((len(ids), len(FEATURES)), "f2")
        target[begin : begin + len(ix)] = vals
    if not len(ids):
        raise ValueError("Uncovered forecast")
    out[keep] = target
    return out


def source(root: Path, t: int) -> dict:
    return {
        "driver": digest(drivers.archive(root, t)),
        "extension": digest(root / "bridge" / f"{t}.npy")
        if drivers.bounds(t)[0] < 60
        else None,
    }


def solve(
    lib,
    mesh: moist.Domain,
    cache: np.ndarray,
    pairs: list,
    index: np.ndarray,
    dt: int,
    workers: int,
    issue: int,
) -> tuple:
    slots = defaultdict(list)
    for j, (_, h) in enumerate(pairs):
        for k in range(5):
            slots[h - 2 + k].append((j, k))
    block = np.empty((len(index), 5, SIZE, SIZE, len(FEATURES)), "f2")
    left = moist.reference(cache[0], mesh, LEVELS)
    engine = moist.Solver(lib, mesh, left, workers, dt)
    begin = time.monotonic()
    stats = []
    for h in range(1, max(slots) + 1):
        i = (h - 1) % 3
        if not i:
            right = moist.reference(cache[1 + (h - 1) // 3], mesh, LEVELS)
        row = moist.audit(engine.advance(left, right, i))
        if h in slots:
            ix, k = map(np.asarray, zip(*slots[h], strict=True))
            block[ix, k] = state_features(engine, index[ix])
        if i == 2:
            left = right
        stats.append(
            [
                row["maxima"]["max_cfl"],
                row["water_max_mm"],
                row["means"]["rain"],
                row["maxima"]["wind_change"],
            ]
        )
        if h == 1 or not h % 6 or h == max(slots):
            LOG.info(
                "Issue %d F%02d/%02d step %d, %.1fs elapsed, CFL %.3f, residual %.6f mm, mean rain %.5f",
                issue,
                h,
                max(slots),
                dt,
                time.monotonic() - begin,
                *stats[-1][:3],
            )
    return block, np.asarray(stats)


def process(
    root: Path, folder: Path, t: int, info: dict, pin: str, lib, weights, workers: int
) -> dict:
    pairs = cases.pairs(info, t)
    origin = source(root, t)
    saved = folder / f"{t}.json"
    archive = folder / f"{t}.npz"
    if saved.exists():
        rec = json.loads(saved.read_bytes())
        if (
            rec["method"] != pin
            or rec["inputs"] != origin
            or rec["file"] != digest(archive)
            or rec["issue"] != t
        ):
            raise ValueError("Changed forecast")
        return rec
    start = time.monotonic()
    if shutil.disk_usage(root).free < 10 * 1024**3:
        raise OSError("Insufficient temporary projection space")
    acquired = drivers.Driver.load(root, t)
    at = np.asarray([info["centers"][site] for site, _ in pairs], dtype="i4")
    attempts = []
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        end = max(h for _, h in pairs) + 2
        geo, path = national_cost.project(
            2, acquired, Path(scratch), weights, (end + 2) // 3 * 3
        )
        mesh = moist.Domain.project(geo, KM)
        index, offset = addresses(mesh.mask, at)
        if int(mesh.mask.sum()) != 466870 or (index[:, SIZE // 2, SIZE // 2] < 0).any():
            raise ValueError("Missing national grid or antenna")
        cache = np.load(path, mmap_mode="r")
        for dt in STEP:
            try:
                data, stats = solve(lib, mesh, cache, pairs, index, dt, workers, t)
                break
            except ValueError as exc:
                attempts.append({"step": dt, "failure": str(exc)})
                LOG.warning(
                    "Discarding unstable %d s integration for %d. %s", dt, t, exc
                )
                if dt == STEP[-1]:
                    raise
        del cache
    tmp = archive.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            site=[s for s, _ in pairs],
            lead=[h for _, h in pairs],
            at=at,
            offset=offset,
            mask=index >= 0,
            x=data,
            stats=stats,
            issue=t,
            dt=dt,
            source=origin["driver"],
            method=pin,
        )
    with np.load(tmp, allow_pickle=False) as z:
        if not np.array_equal(z["x"], data) or not np.isfinite(data).all():
            raise ValueError("Corrupt transfer")
    tmp.replace(archive)
    record = {
        "issue": t,
        "inputs": origin,
        "method": pin,
        "file": digest(archive),
        "count": len(pairs),
        "end": end,
        "step": dt,
        "failed": attempts,
        "seconds": time.monotonic() - start,
        "bytes": archive.stat().st_size,
        "cfl": float(stats[:, 0].max()),
        "residual_mm": float(stats[:, 1].max()),
        "peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    freeze(saved, record)
    return record


def run(root: Path, group: str, receipt: str, workers: int, limit: int = 0) -> None:
    info = cases.load(root, group, receipt)
    if digest(root / "drivers.json") != DRIVER:
        raise ValueError("Unexpected source release")
    folder = root / "storm" / group / "physics"
    folder.mkdir(exist_ok=True, parents=True)
    work = cases.launches(info)
    manifest = {
        "group": group,
        "plan": receipt,
        "workers": workers,
        "km": KM,
        "levels": LEVELS,
        "steps": STEP,
        "launches": work,
        "fields": FEATURES,
        "grid": digest(national_cost.grid.MASK_FILE),
        "code": digest(Path(__file__)),
        "cases": digest(Path(cases.__file__)),
        "solver": digest(moist.SOURCE),
        "interface": digest(Path(moist.__file__)),
        "projection": digest(Path(national_cost.__file__)),
        "drivers": DRIVER,
        "apply": digest(Path(drivers.__file__)),
        "lags": [-2, -1, 0, 1, 2],
    }
    pin = freeze(folder / "method.json", manifest)
    lib = moist.compile_model(root / "moist/bin")
    weights = env.Weights()
    files = {}
    LOG.info("Frozen %s %s", group, pin)
    for i, t in enumerate(work, 1):
        result = process(root, folder, t, info, pin, lib, weights, workers)
        files[str(t)] = digest(folder / f"{t}.json")
        LOG.info(
            "%s %d/%d, issue %d, %d triplets, %.1fs, %.1f MB, step %d",
            group,
            i,
            len(work),
            t,
            result["count"],
            result["seconds"],
            result["bytes"] / 1e6,
            result["step"],
        )
        if limit == i:
            return
    LOG.info(
        "Complete %s", freeze(folder / "receipt.json", {"method": pin, "files": files})
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=tuple(cases.FAMILIES))
    parser.add_argument("--plan", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run(args.root, args.group, args.plan, args.workers, args.limit)
