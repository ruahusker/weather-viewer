"""Reconstruct FART's short lead sharpening on held-out radar footprints.

No verifying echo values are read. Models, stations and storm predictors
are fixed. The footprint lacks neighboring radars and live adaptation. Use
an environmental halo outside the disc. The verifying mask stays inside.
Advect reproducible noise with forecast 700 hPa wind at this lead, since the
archive contains only one lead per storm. These are paired reconstructions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from pipeline.plains.observations import instant
from scripts.fart_moisture import (
    following_inputs,
    replay,
    tracked_cases,
    tracked_weather,
)
from scripts.fart_moisture.environment import TILE, Grid, Weights
from scripts.fart_moisture.forecasts import GRID_PINS, PINS, SHARP, sha
from scripts.fart_moisture.national import archive

LOG = logging.getLogger(__name__)
DEFAULTS = (0.0, 0.0, 0.0, 55.0, 45.0, 0.0, 0.0, 8.0, -14.0, 20.0, 10.0, 0.0)
MIN_MARGIN = 6


def publication(h: int, prior: np.ndarray, sharp: np.ndarray) -> np.ndarray:
    if h < 4 or h > 12 or prior.shape != sharp.shape:
        raise ValueError("Expected a tracked forecast at F04–12")
    if h < 6:
        alpha = (h - 3) / 3.0
        blend = np.maximum(prior, 0.0) * (1.0 - alpha) + np.maximum(sharp, 0.0) * alpha
        sharp = np.where(blend >= gen.MIN_DBZ, blend, gen.CLEAR_DBZ)
    out = np.around(sharp, 2).astype("f")
    return np.where(
        out >= gen.MIN_DBZ, out.clip(gen.MIN_DBZ, gen.MAX_DBZ), gen.CLEAR_DBZ
    )


def atmosphere(grid: Grid, file: Path, init: int, h: int) -> np.ndarray:
    with np.load(file, allow_pickle=False) as f:
        if int(f["issue"]) != init or int(f["lead"]) != h:
            raise ValueError("Different weather issue")
        flags = f["wet"]
        observed = np.full((1, len(flags), 16), np.nan, "f")
        observed[0, :, 12:16] = flags
        w0 = grid.env.initial(observed)
        _, u, (w, rate, _) = grid.prepare(
            w0, init, h, f["surface"], f["raw"], f["air"], True
        )
    shear = np.hypot(*(u[:, 3, 2:4] - u[:, 1, 2:4]).T)
    fields = np.column_stack(
        (
            w[:, 10],
            rate,
            w[:, 13],
            w[:, :4],
            u[:, 1, 0],
            u[:, 3, 0],
            shear,
            u[:, 2, 2:4],
        )
    )
    fine = np.empty((*grid.mask.shape, len(DEFAULTS)), "f")
    fine[:] = DEFAULTS
    fine[grid.mask] = fields
    if not np.isfinite(fine).all():
        raise ValueError("Nonfinite weather")
    return fine


def texture(site: str, init: int, h: int, seed: int, wind: np.ndarray) -> np.ndarray:
    signature = hashlib.sha256(f"{site}:{init}:{seed}".encode()).digest()
    state = gen.AdvectedNoise(int.from_bytes(signature[:8], "little"), TILE, TILE)
    u, v = np.moveaxis(wind, -1, 0)
    for _ in range(4, h + 1):
        state.step(
            (u * (1.852 / 3.0)).clip(-12, 12), (-v * (1.852 / 3.0)).clip(-12, 12)
        )
    return state.field


def local(rows: np.ndarray, cols: np.ndarray, at: tuple[int, int]) -> tuple:
    yy = rows.astype(int) + TILE // 2 - at[0]
    xx = cols.astype(int) + TILE // 2 - at[1]
    if (
        len(yy) == 0
        or np.minimum(yy, xx).min() < 0
        or np.maximum(yy, xx).max() >= TILE
        or len(np.unique(yy * TILE + xx)) != len(yy)
    ):
        raise ValueError("Inconsistent radar footprint")
    return yy, xx


def scope(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    inside = np.zeros((TILE, TILE), "u1")
    inside[rows, cols] = 1
    return cv2.distanceTransform(inside, cv2.DIST_L2, 5)[rows, cols] > MIN_MARGIN


def encode(x: np.ndarray) -> np.ndarray:
    if np.isinf(x).any() or np.nanmax(x) > 100 or np.nanmin(x) < -100:
        raise ValueError("Unexpected reflectivity")
    return np.rint(x * 100).astype("i2")


def one(
    grid: Grid,
    at: tuple[int, int],
    directory: Path,
    site: str,
    day: int,
    t: int,
    h: int,
    k: int,
    seed: int,
) -> tuple:
    path = f"{day}.npz"
    with np.load(directory / "tracked" / path, allow_pickle=False) as z:
        if z["sites"][k] != site or int(z["issue"]) != t:
            raise ValueError("Mismatched case")
        sizes = z["sizes"]
        a = int(sizes[:k].sum())
        sl = slice(a, a + int(sizes[k]))
        yy, xx = local(z["rows"][sl], z["cols"][sl], at)
        tracked = z["composite"][sl]
        radar = z["radar"][sl, 0]
        source = str(z["input"])
    if not grid.mask[yy, xx].all():
        raise ValueError("Footprint outside domain")
    fine = atmosphere(grid, directory / "stations" / path, t, h)
    wind = fine[..., 10:]
    fields = list(np.moveaxis(fine[..., :10], -1, 0))
    raw = gen.smooth_prior_from_env(*fields[:3])
    raw[yy, xx] = tracked[:, 0]
    base = gen.despeckle_input_dbz(raw)
    cond = gen.build_cond_channels(base, *fields, has_radar_prior=1.0)
    support = gen.dry_envelope_mask(torch.from_numpy(cond[None]))[0].numpy()
    dt = instant(t + h)
    scalar = gen.make_scalar_cond(h, 1.0, dt.hour, dt.timetuple().tm_yday)
    noise = texture(site, t, h, seed, wind)
    record = {
        "day": day,
        "issue": t,
        "lead": h,
        "site": site,
        "source": source,
        "i": yy.astype("u1"),
        "j": xx.astype("u1"),
        "offset": a,
        "mask": scope(yy, xx),
        "eligible": np.isfinite(radar),
        "at": at,
        "tracked": encode(tracked[:, 0]),
        "low": encode(tracked[:, 1]),
        "base": encode(base[yy, xx]),
        "pop": fine[yy, xx, 0].astype("f2"),
        "rate": fine[yy, xx, 1].astype("f2"),
    }
    return ((cond, support), scalar, noise, base, record)


def batch(generator: replay.Generator, block: list, output: Path) -> None:
    generated = generator.apply(*[[r[k] for r in block] for k in range(3)])
    for (_, _, _, base, row), genmap in zip(block, generated, strict=True):
        yy, xx = row["i"], row["j"]
        forecast = publication(row["lead"], base, genmap)
        row.update(sharp=encode(genmap[yy, xx]), public=encode(forecast[yy, xx]))
        file = output / f"{row['day']}-{row['site']}.npz"
        archive(file, **row)


def run(root: Path, sample: str, device: str, seed: int, limit: int) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    directory = root / sample
    results = directory / f"sharpen-{seed}"
    results.mkdir(exist_ok=True)
    track = directory / "tracked/forecasts.json"
    stations = directory / "stations/weather.json"
    proof = json.loads(stations.read_bytes())
    if (
        proof["code"] != sha(Path(tracked_weather.__file__))
        or proof["cohort"] != sample
        or proof["frozen"] != {p.name: v for p, v in PINS.items()}
    ):
        raise ValueError("Wrong weather source")
    meta = {
        "weather": sha(stations),
        "radar": sha(track),
        "seed": seed,
        "device": device,
        "grid": {p.name: s for p, s in GRID_PINS.items()},
        "generator": PINS[SHARP],
        "code": sha(Path(__file__)),
        "margin": MIN_MARGIN,
    }
    config = results / "config.json"
    desc = json.dumps(meta, sort_keys=True, indent=1)
    if config.exists() and config.read_text() != desc:
        raise ValueError("This test already exists")
    if not config.exists():
        config.write_text(desc)
    work = defaultdict(list)
    for d, t, h in tracked_weather.plan(root, sample):
        p = f"{d}.npz"
        if sha(directory / "stations" / p) != proof["files"][p]:
            raise ValueError("Inconsistent station forecast")
        with np.load(directory / "tracked" / p, allow_pickle=False) as z:
            for k, site in enumerate(z["sites"].tolist()):
                work[site].append((d, t, h, k))
    generator = replay.Generator(device)
    release = Weights()
    block = []
    n = 0
    total = sum(map(len, work.values()))
    start = time.monotonic()
    for site, cases in sorted(work.items()):
        at = following_inputs.center(site)
        grid = Grid(release, at, TILE, 1)
        for d, t, h, k in cases:
            n += 1
            if not (results / f"{d}-{site}.npz").exists():
                block.append(one(grid, at, directory, site, d, t, h, k, seed))
            if len(block) >= 12 or n == total or n == limit:
                if block:
                    batch(generator, block, results)
                block.clear()
            if n % 120 == 0 or n == total or n == limit:
                LOG.info(
                    "%s %d/%d in %.1fs", sample, n, total, time.monotonic() - start
                )
            if n == limit:
                return
        del grid
    files = {p.name: sha(p) for p in sorted(results.glob("*.npz"))}
    if len(files) != total:
        raise ValueError("Incomplete sharpened forecast file list")
    final = results / "receipt.json"
    receipt = json.dumps(
        {"config": sha(config), "files": files}, indent=1, sort_keys=True
    )
    if final.exists() and final.read_text() != receipt:
        raise ValueError("Existing forecasts changed")
    final.write_text(receipt)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("sample", choices=tracked_cases.SAMPLES)
    p.add_argument("--device", choices=["mps", "cpu"], default="cpu")
    p.add_argument("--seed", type=int, default=2574)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.sample, a.device, a.seed, a.limit)
