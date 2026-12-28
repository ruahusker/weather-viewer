"""Private two-step experiment isolating the motion of r29a's seeded texture.

Within each 2025 triplet, lock its first frame, the 700 hPa winds, the
weather, the network weights, and each random innovation. Only the advection
of the texture changes. Keep the original periodic noise boundary, which
limits this to a patch diagnostic. Never read radar while predicting.
"""

from __future__ import annotations

import argparse
import copy
import logging
import multiprocessing as mp
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, clock_replay, parity, reference, weather

LOG = logging.getLogger(__name__)
ARMS = ("control", "rotate", "faster", "both", "still")


def folder(root: Path) -> Path:
    return clock_replay.path(root).parent / "steering"


@lru_cache(maxsize=128)
def jacobian(at: tuple[int, int]) -> np.ndarray:
    loc = weather.env.axes(at, 128, 1)
    g = weather.env.geometry(loc, np.ones((128, 128), bool))
    return np.stack([g.col_east, g.row_east, g.col_north, g.row_north], -1)


def deltas(wind: np.ndarray, at: tuple[int, int]) -> np.ndarray:
    """Pixel dx,dy for a one hour step, with and without the grid rotation."""
    if wind.shape != (128, 128, 2) or not np.isfinite(wind).all():
        raise ValueError("Invalid wind")
    v = wind * (1.852 / 3.0)
    v[..., 1] *= -1
    g = jacobian(at)
    p = 1852.0 * (wind[..., 0, None] * g[..., :2] + wind[..., 1, None] * g[..., 2:])
    return np.stack(
        [
            v.clip(-12, 12),
            p.clip(-12, 12),
            v.clip(-30, 30),
            p.clip(-30, 30),
            np.zeros_like(v),
        ]
    )


def winds(t: int, h: int, driver: object, at: tuple[int, int]) -> list:
    g = weather.env.Grid(weather.WEIGHTS, at, weather.env.WIDTH, weather.env.STRIDE)
    w0 = g.begin(
        driver.obs[None],
        t,
        weather.drivers.HOURS,
        driver.surface,
        driver.raw,
        driver.air,
    )
    result = []
    for lead in (h + 1, h + 2):
        state = g.prepare(
            w0, t, lead, driver.surface[lead], driver.raw[lead], driver.air[lead], False
        )
        flow = weather.col.flow(weather.ep.pressure(g, state))
        result.append(weather.sequence_run.weather_wind(flow))
    return result


def advance(
    t: int, site: str, h: int, at: tuple[int, int], original: np.ndarray, flow: list
) -> tuple:
    """Restore the six-step RNG state, then require pixel-exact control motion."""
    # Each spin takes six identical RNG draws regardless of its wind history.
    w = weather.env.WIDTH
    a = weather.sequence_run.spin(site, t, np.zeros((4, w, w, 2), "f"))
    a.field = original[0].copy()
    states = [copy.deepcopy(a) for name in ARMS]
    fields = np.broadcast_to(original, (len(ARMS), *original.shape)).copy()
    stats = []
    for k, wind in enumerate(flow, 1):
        values = deltas(wind, at)
        stats.append(
            [
                np.mean(np.any(np.abs(wind) > limit / 1.852, axis=-1))
                for limit in (36.0, 90.0)
            ]
        )
        for j, state in enumerate(states):
            dx, dy = np.moveaxis(values[j if h + k > 15 else 0], -1, 0)
            fields[j, k] = state.step(dx, dy)
        if not np.array_equal(fields[0, k], original[k]):
            raise ValueError(f"Changed steering control {t} {site} at F{h + k}")
    return fields[1:], stats


@torch.inference_mode()
def prepare(job: tuple) -> int:
    root, info, t, mark, temp = job
    w, _, _ = archive.check(root, info, clock_replay.PLAN, t, "weather", mark)
    driver = weather.drivers.Driver.load(root, t)
    with np.load(w, allow_pickle=False) as inputs:
        original = inputs["noise"]
    if shutil.disk_usage(temp).free < 10 * 1024**3:
        raise OSError("Check available scratch space")
    out = np.empty((len(ARMS) - 1, *original.shape), "f")
    clip = []
    for i, (s, h) in enumerate(cases.pairs(info, t)):
        at = tuple(info["centers"][s])
        out[:, i], c = advance(t, s, h, at, original[i], winds(t, h, driver, at))
        clip.append(c)
    np.savez(temp / f"{t}.npz", fields=out, clip=clip)
    return t


def draw(
    root: Path, info: dict, t: int, temp: Path, net: object, control: dict, method: str
) -> None:
    src = folder(root).parent.parent
    path = src / "control" / f"{t}.npz"
    if digest(path) != control["files"][str(t)]:
        raise ValueError("Unexpected control")
    with np.load(path, allow_pickle=False) as z:
        archive.aligned(z, info, t, control["method"])
        x, dry = z["base"], z["dry"]
    with np.load(src / "weather" / path.name, allow_pickle=False) as w:
        leads, wx, mask, noise = w["lead"], w["weather"], w["mask"], w["noise"]
    tmp = temp / path.name
    with np.load(tmp, allow_pickle=False) as z:
        clip, variants = z["clip"], z["fields"]
    values = []
    for j, field in enumerate([noise, *variants]):
        frame, blocked = reference.draw(net, wx, field, mask, t, leads)
        if (
            not np.array_equal(blocked, dry)
            or not np.array_equal(frame[:, 0], x[:, 0])
            or (j == 0 and not np.array_equal(frame, x))
            or np.any(
                (leads[:, None, None, None] + np.arange(3)[None, :, None, None] <= 15)
                & (frame != x)
            )
        ):
            raise ValueError("Control drift or earlier-hour change")
        if j:
            values.append(frame[:, 1:])
    dest = folder(root) / path.name
    part = dest.with_suffix(".part")
    with part.open("xb") as f:
        np.savez_compressed(
            f,
            issue=t,
            method=method,
            fields=values,
            clip=clip,
            lead=leads,
            site=[s for s, h in cases.pairs(info, t)],
        )
    part.replace(dest)
    tmp.unlink()


def run(root: Path, workers: int) -> None:
    info = cases.load(root, "fit", clock_replay.PLAN)
    _, control, wx = parity.read_control(
        root, info, clock_replay.PLAN, clock_replay.CONTROL
    )
    if digest(Path(weather.gen.__file__)) != weather.GEN:
        raise ValueError("Generator changed")
    dest = folder(root)
    dest.mkdir(parents=True, exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "plan": clock_replay.PLAN,
            "control": clock_replay.CONTROL,
            "release": cases.REF,
            "code": digest(Path(__file__)),
            "arms": ARMS,
            "device": "mps",
            "torch": str(torch.__version__),
            "batch": reference.BATCH,
        },
    )
    work = cases.launches(info)
    tasks = [t for t in work if not (dest / f"{t}.npz").exists()]
    if tasks:
        net = reference.replay.Generator("mps")
        with (
            tempfile.TemporaryDirectory(dir=dest) as temp,
            ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp.get_context("spawn"),
                initializer=weather.init,
            ) as pool,
        ):
            futures = [
                pool.submit(prepare, (root, info, t, wx[str(t)], Path(temp)))
                for t in tasks
            ]
            for j, future in enumerate(as_completed(futures), 1):
                t = future.result()
                draw(root, info, t, Path(temp), net, control, method)
                LOG.info("Steering %d/%d t=%s", j, len(tasks), t)
    records = {}
    for t in work:
        file = dest / f"{t}.npz"
        with np.load(file, allow_pickle=False) as z:
            archive.aligned(z, info, t, method)
            v = z["fields"]
            if (
                v.shape != (len(ARMS) - 1, len(z["lead"]), 2, 128, 128)
                or not np.isfinite(v).all()
                or z["clip"].shape != (len(z["lead"]), 2, 2)
            ):
                raise ValueError("Bad advection result")
        records[str(t)] = digest(file)
    LOG.info(
        "Steering complete %s",
        freeze(dest / "receipt.json", {"method": method, "files": records}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = p.parse_args()
    run(args.root, args.workers)
