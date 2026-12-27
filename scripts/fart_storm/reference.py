"""Produce r29a replay controls on the M5 with the original generator and seeds."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import replay
from scripts.fart_moisture.forecasts import PINS, SHARP
from scripts.fart_storm import archive, cases, weather

LOG = logging.getLogger(__name__)
BATCH = 18


def context(x: np.ndarray, t: int, h: int) -> tuple:
    if not 13 <= h <= 60 or x.shape != (128, 128, 14):
        raise ValueError("Unexpected weather or lead")
    valid = instant(t + h)
    aux = gen.make_scalar_cond(h, 0.0, valid.hour, valid.timetuple().tm_yday)
    prior = gen.smooth_prior_from_env(*np.moveaxis(x[..., :3], -1, 0))
    return replay.channel(x, h, prior), aux


def draw(
    net: replay.Generator,
    wx: np.ndarray,
    noise: np.ndarray,
    mask: np.ndarray,
    t: int,
    leads: np.ndarray,
) -> tuple:
    n = len(leads)
    shape = (n, 3, 128, 128)
    if (
        wx.shape != (*shape, 14)
        or mask.shape != (n, 128, 128)
        or noise.shape != shape
        or not np.isfinite(noise).all()
        or mask.dtype != bool
    ):
        raise ValueError("Invalid input")
    frames = np.empty(shape, dtype="f")
    dry = np.empty(shape, dtype=bool)
    for i in range(0, 3 * n, BATCH):
        indices = [divmod(j, 3) for j in range(i, min(3 * n, i + BATCH))]
        init = [context(wx[r, k].astype("f"), t, int(leads[r]) + k) for r, k in indices]
        channels, aux = zip(*init, strict=True)
        fields = net.apply(channels, aux, [noise[r, k] for r, k in indices])
        for (r, k), out, (_, support) in zip(indices, fields, channels, strict=True):
            frames[r, k] = np.where(mask[r], out, gen.CLEAR_DBZ)
            dry[r, k] = support[0] <= 0
    if not np.isfinite(frames).all() or np.any(frames[dry] >= 5):
        raise ValueError("Broken reference")
    return frames, dry


def process(
    root: Path,
    info: dict,
    pin: str,
    t: int,
    method: str,
    net: replay.Generator,
    receipt: str,
) -> str:
    folder = root / "storm" / info["group"] / "control"
    dest = folder / f"{t}.npz"
    path, _, _ = archive.check(root, info, pin, t, "weather", receipt)
    if not dest.exists():
        with np.load(path, allow_pickle=False) as z:
            y, dry = draw(net, z["weather"], z["noise"], z["mask"], t, z["lead"])
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    base=y,
                    dry=dry,
                    method=method,
                    weather=receipt,
                    site=z["site"],
                    lead=z["lead"],
                    at=z["at"],
                    issue=t,
                )
        tmp.replace(dest)
    with np.load(dest, allow_pickle=False) as z:
        archive.aligned(z, info, t, method)
        if str(z["weather"]) != receipt or not np.isfinite(z["base"]).all():
            raise ValueError("Different reference")
    return digest(dest)


def run(root: Path, group: str, pin: str, receipt: str) -> None:
    info = cases.load(root, group, pin)
    source = archive.complete(root, info, pin, "weather", receipt)
    folder = root / "storm" / group / "control"
    folder.mkdir(exist_ok=True)
    if (
        digest(Path(gen.__file__)) != weather.GEN
        or digest(SHARP / "manifest.json") != PINS[SHARP]
    ):
        raise ValueError("Unexpected control generator")
    net = replay.Generator("mps")
    work = cases.launches(info)
    method = freeze(
        folder / "method.json",
        {
            "r29a": cases.REF,
            "plan": pin,
            "group": group,
            "code": digest(Path(__file__)),
            "weather": receipt,
            "generator": weather.GEN,
            "weights": PINS[SHARP],
            "torch": str(torch.__version__),
            "device": "mps",
            "batch": BATCH,
            "replay": digest(Path(replay.__file__)),
        },
    )
    files = {}
    start = time.monotonic()
    for j, t in enumerate(work, 1):
        files[str(t)] = process(root, info, pin, t, method, net, source[str(t)])
        LOG.info(
            "Reference %d/%d t=%d cumulative %.1fs",
            j,
            len(work),
            t,
            time.monotonic() - start,
        )
    LOG.info(
        "Reference %s",
        freeze(folder / "receipt.json", {"method": method, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=tuple(cases.FAMILIES))
    p.add_argument("--plan", required=True)
    p.add_argument("--weather", required=True)
    a = p.parse_args()
    run(a.root, a.group, a.plan, a.weather)
