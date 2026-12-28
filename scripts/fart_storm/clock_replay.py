"""Replay the same FART forecast three and six hours either side of a fixed time.

Development-only. No radar or training data reader is used here. Every offset
is a complete three-frame replay with the *same* issue, site, seed and frame
position. It tests phase errors, not continuous tracks across spin-up windows.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, parity, reference, weather

LOG = logging.getLogger(__name__)
PLAN = "571529bfbbb4899fe9cfc303d056b303b63f72ff802884ec194b4f9d1b710bb3"
CONTROL = "623d538ac912b630aeb60aa21fdea773e0ce5ca704b51ad0e771ce1a2ba610c5"
WEATHER = "d76ac3e705c641e8295bac7c5bb761742ca68dfc68fe89337e354c63b7c5ce6f"
OFFSETS = (-6, -3, 3, 6)


def slots(leads: np.ndarray) -> np.ndarray:
    """(Original triplet index, offset in hours). Always include both signs."""
    if leads.ndim != 1 or np.any((leads < 13) | (leads > 58)):
        raise ValueError("Expected F13–58 triplet starts")
    return np.array(
        [
            (i, delta)
            for i, h in enumerate(leads)
            for delta in OFFSETS
            if min(int(h) - 13, 58 - int(h)) >= abs(delta)
        ],
        dtype="i4",
    ).reshape(-1, 2)


def path(root: Path) -> Path:
    return root / "storm" / "fit" / "displacement" / "clock"


def keys(info: dict, t: int) -> tuple:
    sites, starts, at = archive.order(info, t)
    rows = slots(starts)
    index, delta = rows.T
    return rows, sites[index], starts[index] + delta, at[index]


@torch.inference_mode()
def prepare(job: tuple) -> tuple:
    """Re-use the archived issue drivers. Stop on any anchor or geography drift."""
    root, temp, info, t, receipt = job
    started = time.monotonic()
    src, _, _ = archive.check(root, info, PLAN, t, "weather", receipt)
    driver = weather.drivers.Driver.load(root, t)
    rows, _, _, _ = keys(info, t)
    d = temp / str(t)
    d.mkdir()
    if shutil.disk_usage(d).free < 15 * 1024**3:
        raise OSError("Insufficient scratch storage")
    shape = (len(rows), 3, 128, 128)
    wx = np.lib.format.open_memmap(
        d / "wx.npy", mode="w+", dtype="f2", shape=(*shape, 14)
    )
    random = np.lib.format.open_memmap(
        d / "noise.npy", mode="w+", dtype="f", shape=shape
    )
    with np.load(src, allow_pickle=False) as z:
        mask, original, seed = z["mask"], z["weather"], z["noise"]
    pairs = cases.pairs(info, t)
    checks = 0
    for i, (s, h) in enumerate(pairs):
        group = np.flatnonzero(rows[:, 0] == i)
        check = i == 0 or h != pairs[i - 1][1]
        if not check and len(group) == 0:
            continue
        area = weather.env.Area(weather.WEIGHTS, tuple(info["centers"][s]))
        if check:
            a, b, m, _ = weather.sequence(area, driver, s, h)
            if (
                not np.array_equal(a, original[i], equal_nan=True)
                or not np.array_equal(b, seed[i])
                or not np.array_equal(m, mask[i])
            ):
                raise ValueError("Recomputed anchor changed")
            checks += 1
            if i == 0:
                LOG.info("Verified anchor %s %s F%02d", t, s, h)
        for k in group:
            lead = h + int(rows[k, 1])
            wx[k], random[k], m, _ = weather.sequence(area, driver, s, lead)
            if not np.array_equal(m, mask[i]):
                raise ValueError("Changed forecast footprint")
    del wx, random
    np.save(d / "mask.npy", mask[rows[:, 0]])
    return t, checks, time.monotonic() - started


def verify(root: Path, info: dict, t: int, method: str) -> dict:
    f = path(root) / f"{t}.npz"
    rows, sites, leads, at = keys(info, t)
    with np.load(f, allow_pickle=False) as z:
        if (
            f.is_symlink()
            or str(z["method"]) != method
            or int(z["issue"]) != t
            or not all(
                np.array_equal(z[name], arr)
                for name, arr in (
                    ("rows", rows),
                    ("site", sites),
                    ("lead", leads),
                    ("at", at),
                )
            )
            or int(z["anchors"]) != len({h for s, h in cases.pairs(info, t)})
        ):
            raise ValueError("Wrong clock replay")
        x, dry = z["base"], z["dry"]
        if (
            x.shape != (len(rows), 3, 128, 128)
            or dry.shape != x.shape
            or dry.dtype != bool
            or not np.isfinite(x).all()
            or (x[dry] >= 5).any()
        ):
            raise ValueError("Invalid timing forecast")
    return {"file": digest(f), "frames": len(rows) * 3}


def save(
    net: object, root: Path, info: dict, t: int, method: str, d: Path, checks: int
) -> None:
    rows, sites, leads, at = keys(info, t)
    wx, noise, mask = [
        np.load(d / (k + ".npy"), mmap_mode="c", allow_pickle=False)
        for k in ("wx", "noise", "mask")
    ]
    x, dry = reference.draw(net, wx, noise, mask, t, leads)
    dest = path(root) / f"{t}.npz"
    tmp = dest.with_suffix(".part")
    with tmp.open("xb") as out:
        np.savez_compressed(
            out,
            issue=t,
            rows=rows,
            site=sites,
            lead=leads,
            at=at,
            base=x,
            dry=dry,
            method=method,
            anchors=checks,
        )
    tmp.replace(dest)


def run(root: Path, workers: int) -> None:
    if not 1 <= workers <= 8:
        raise ValueError("Use 1–8 workers")
    info = cases.load(root, "fit", PLAN)
    _, _, sources = parity.read_control(root, info, PLAN, CONTROL)
    if (
        archive.complete(root, info, PLAN, "weather", WEATHER) != sources
        or digest(Path(weather.gen.__file__)) != weather.GEN
    ):
        raise ValueError("Different weather")
    directory = path(root)
    directory.mkdir(exist_ok=True, parents=True)
    method = freeze(
        directory / "method.json",
        {
            "plan": PLAN,
            "control": CONTROL,
            "weather": WEATHER,
            "offsets": OFFSETS,
            "code": digest(Path(__file__)),
            "r29a": cases.REF,
            "device": "mps",
            "torch": str(torch.__version__),
            "batch": reference.BATCH,
        },
    )
    todo = []
    files = {}
    for t in cases.launches(info):
        if (directory / f"{t}.npz").exists():
            files[str(t)] = verify(root, info, t, method)
        else:
            todo.append(t)
    LOG.info("Clock replay %d launches remain, method %s", len(todo), method)
    if todo:
        net = reference.replay.Generator("mps")
        with (
            tempfile.TemporaryDirectory(dir=directory) as folder,
            ProcessPoolExecutor(
                max_workers=workers,
                initializer=weather.init,
                mp_context=mp.get_context("spawn"),
            ) as pool,
        ):
            temp = Path(folder)
            futures = [
                pool.submit(prepare, (root, temp, info, t, sources[str(t)]))
                for t in todo
            ]
            for future in as_completed(futures):
                t, checks, seconds = future.result()
                save(net, root, info, t, method, temp / str(t), checks)
                rec = files[str(t)] = verify(root, info, t, method)
                shutil.rmtree(temp / str(t))
                LOG.info(
                    "Clock %d/24 t=%d %d frames, %d anchors, %.1fs",
                    len(files),
                    t,
                    rec["frames"],
                    checks,
                    seconds,
                )
    LOG.info(
        "Completed timing forecasts %d %s",
        sum(f["frames"] for f in files.values()),
        freeze(directory / "receipt.json", {"method": method, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.root, args.workers)
