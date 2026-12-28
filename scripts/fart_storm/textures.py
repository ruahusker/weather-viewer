"""Four new random realizations to test whether the speed effect repeats.

The original 2025 weather, the launch and the generator remain unchanged.
Restore and verify the saved trajectory at every site, then repeat the
comparison with four arbitrary, fixed seed labels. Save binary 20 dBZ masks
only, with no radar access or fitting in this process.
"""

from __future__ import annotations

import argparse
import copy
import logging
import multiprocessing as mp
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import (
    archive,
    cases,
    clock_replay,
    parity,
    reference,
    steering,
    weather,
)

LOG = logging.getLogger(__name__)
REPEATS = ("one", "two", "three", "four")
SPEEDS = ("control", "faster")


def folder(root: Path) -> Path:
    return clock_replay.path(root).parent / "textures"


def repeat(
    t: int, site: str, h: int, at: tuple, driver: object, expected: np.ndarray
) -> np.ndarray:
    coarse = weather.env.Grid(
        weather.WEIGHTS, at, weather.env.WIDTH, weather.env.STRIDE
    )
    w0 = coarse.begin(
        driver.obs[None],
        t,
        weather.drivers.HOURS,
        driver.surface,
        driver.raw,
        driver.air,
    )
    flow = []
    for offset in (*weather.ep.OFFSETS, 1, 2):
        lead = h + int(offset)
        state = coarse.prepare(
            w0, t, lead, driver.surface[lead], driver.raw[lead], driver.air[lead], False
        )
        flow.append(weather.col.flow(weather.ep.pressure(coarse, state)))
    start = np.stack(flow[:4])
    delta = [
        steering.deltas(weather.sequence_run.weather_wind(v), at)[[0, 2]]
        for v in flow[4:]
    ]
    out = np.empty((len(REPEATS), len(SPEEDS), *expected.shape), "f")
    for j, tag in enumerate(("", *REPEATS)):
        first = weather.sequence_run.spin(site + tag, t, start)
        for m in range(1 if j == 0 else len(SPEEDS)):
            spin = copy.deepcopy(first)
            a = [spin.field]
            for k, v in enumerate(delta, 1):
                move = v[0 if h + k <= 15 else m]
                a.append(spin.step(move[..., 0], move[..., 1]))
            if j:
                out[j - 1, m] = np.stack(a)
            elif not np.array_equal(np.stack(a), expected):
                raise ValueError("Original noise changed")
    return out


@torch.inference_mode()
def prepare(job: tuple) -> int:
    root, info, t, temp, mark = job
    if shutil.disk_usage(temp).free < 15 * 1024**3:
        raise OSError("Check scratch space")
    path, _, _ = archive.check(root, info, clock_replay.PLAN, t, "weather", mark)
    driver = weather.drivers.Driver.load(root, t)
    with np.load(path, allow_pickle=False) as z:
        expected = z["noise"]
    dest = temp / f"{t}.npy"
    fields = np.lib.format.open_memmap(
        dest, mode="w+", dtype="f", shape=(len(REPEATS), len(SPEEDS), *expected.shape)
    )
    for i, (s, h) in enumerate(cases.pairs(info, t)):
        fields[:, :, i] = repeat(
            t, s, h, tuple(info["centers"][s]), driver, expected[i]
        )
    del fields
    return t


def simulate(
    root: Path, info: dict, t: int, temp: Path, net: object, method: str
) -> None:
    path = folder(root).parent.parent / "weather" / f"{t}.npz"
    with np.load(path, allow_pickle=False) as z:
        leads, wx, mask = z["lead"], z["weather"], z["mask"]
    file = temp / f"{t}.npy"
    fields = np.load(file, mmap_mode="c", allow_pickle=False)
    packed = []
    for sample in fields:
        storms = []
        for flow in sample:
            x, _ = reference.draw(net, wx, flow, mask, t, leads)
            storms.append(np.packbits(x >= 20, axis=-1))
        packed.append(np.stack(storms))
    out = np.stack(packed)
    if not np.array_equal(out[:, 0, :, 0], out[:, 1, :, 0]) or len(
        {v.tobytes() for v in out}
    ) != len(REPEATS):
        raise ValueError("No independent draws or incorrect matching")
    dest = folder(root) / path.name
    with dest.with_suffix(".part").open("xb") as f:
        np.savez_compressed(
            f,
            issue=t,
            method=method,
            site=[s for s, h in cases.pairs(info, t)],
            lead=leads,
            masks=out,
        )
    dest.with_suffix(".part").replace(dest)
    file.unlink()


def run(root: Path, workers: int) -> None:
    info = cases.load(root, "fit", clock_replay.PLAN)
    _, _, wx = parity.read_control(root, info, clock_replay.PLAN, clock_replay.CONTROL)
    if digest(Path(weather.gen.__file__)) != weather.GEN:
        raise ValueError("Generator changed")
    dest = folder(root)
    dest.mkdir(exist_ok=True, parents=True)
    method = freeze(
        dest / "method.json",
        {
            "plan": clock_replay.PLAN,
            "control": clock_replay.CONTROL,
            "release": cases.REF,
            "code": digest(Path(__file__)),
            "device": "mps",
            "repeats": REPEATS,
            "speed": SPEEDS,
            "steering": digest(Path(steering.__file__)),
            "torch": str(torch.__version__),
            "batch": reference.BATCH,
        },
    )
    ticks = cases.launches(info)
    todo = [t for t in ticks if not (dest / f"{t}.npz").exists()]
    if todo:
        net = reference.replay.Generator("mps")
        with (
            tempfile.TemporaryDirectory(dir=dest) as temp,
            ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp.get_context("spawn"),
                initializer=weather.init,
            ) as pool,
        ):
            jobs = [
                pool.submit(prepare, (root, info, t, Path(temp), wx[str(t)]))
                for t in todo
            ]
            for j, future in enumerate(as_completed(jobs), 1):
                t = future.result()
                simulate(root, info, t, Path(temp), net, method)
                LOG.info("Textures %d/%d issue=%d", j, len(todo), t)
    records = {}
    for t in ticks:
        dest = folder(root) / f"{t}.npz"
        with np.load(dest, allow_pickle=False) as z:
            archive.aligned(z, info, t, method)
            if z["masks"].shape != (
                len(REPEATS),
                len(SPEEDS),
                len(z["site"]),
                3,
                128,
                16,
            ):
                raise ValueError("Incomplete repetitions")
        records[str(t)] = digest(dest)
    LOG.info(
        "Textures complete %s",
        freeze(folder(root) / "receipt.json", {"method": method, "files": records}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 6), default=4)
    args = p.parse_args()
    run(args.root, args.workers)
