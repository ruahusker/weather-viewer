"""Forecast three-hour scenes on the daily 2025 calendar with moving texture."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import echo_satellite as abi
from scripts.fart_analysis import column_replay as col
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env
from scripts.fart_moisture import episode_weather as ep
from scripts.fart_moisture import sequence_run
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    arrays,
    atmosphere,
    calendar,
    draft,
    features,
    inputs,
    native,
    network,
    satellite,
    trio,
    trio_driver,
)

LOG = logging.getLogger(__name__)
RADAR = "1ba391133f520eb6fafc40384965b74db99901bea5e6e991987052867882da9e"


def simulate(d: atmosphere.Driver, site: str, h: int) -> tuple:
    """Match the original triplet, including F+1 and F+2 pressure tendencies."""
    if not 13 <= h <= 58:
        raise ValueError("Need three valid hours within F13-60")
    a = native.geometry(site)
    f, c = a.image, a.air

    def init(g: env.Grid) -> np.ndarray:
        return g.begin(d.obs[None], d.t, d.times, d.surface, d.raw, d.air)

    image = init(f)
    coarse = init(c)

    def prepare(g: env.Grid, k: int, fine: bool = False) -> tuple:
        i = d.index(k)
        return g.prepare(
            image if g is f else coarse, d.t, k, d.surface[i], d.raw[i], d.air[i], fine
        )

    wind = {
        i: col.flow(ep.pressure(c, prepare(c, i)))
        for i in (h - 6, h - 3, h - 1, h, h + 1, h + 2)
    }
    texture = sequence_run.spin(
        site, d.t, np.stack([wind[h + int(j)] for j in ep.OFFSETS])
    )
    prev = prepare(f, h - 1)[0]
    weather = []
    noise = []
    for i in range(h, h + 3):
        if i != h:
            sequence_run.advect(texture, sequence_run.weather_wind(wind[i]))
        state = prepare(f, i, True)
        x = ep.fine(f, prev, state)
        if not np.array_equal(np.isfinite(x[..., 0]), f.mask):
            raise ValueError("Broken weather geometry")
        x[~f.mask] = col.EMPTY
        weather.append(x)
        noise.append(texture.field.copy())
        prev = state[0]
    return np.stack(weather), np.stack(noise), f.mask.copy()


@torch.inference_mode()
def proof(root: Path) -> list:
    plan = satellite.PLANS["extra"]
    info = cases.load(root, "extra", plan)
    verified = archive.complete(root, info, plan, "weather", draft.WEATHER["extra"])
    result = []
    for t in cases.launches(info)[:2]:
        path, _, _ = archive.check(root, info, plan, t, "weather", verified[str(t)])
        d = atmosphere.Driver.read(root, t, True)
        with np.load(path, allow_pickle=False) as z:
            wx, noise, mask = z["weather"], z["noise"], z["mask"]
            for i in [int(z["lead"].argmin()), int(z["lead"].argmax()), len(mask) // 2]:
                s, h = cases.pairs(info, t)[i]
                for b, m in zip(
                    simulate(d, s, h), (wx[i], noise[i], mask[i]), strict=True
                ):
                    if (
                        b.shape != m.shape
                        or b.dtype != m.dtype
                        or b.tobytes() != m.tobytes()
                    ):
                        raise ValueError("Unmatched reference weather or texture")
                result.append([t, s, h])
    return result


@lru_cache(maxsize=1)
def reader(root: Path) -> arrays.Forecasts:
    return arrays.Forecasts(root, "development", {"development": RADAR})


def features_at(
    root: Path, d: atmosphere.Driver, day: int, rows: list[tuple]
) -> np.ndarray:
    """Use the exact initial reports and short radar history of each daily example."""
    fc = reader(root)
    saved = fc.get(d.t)
    sky = abi.STORE / f"{day}.npz"
    cloud = digest(sky) if sky.is_file() else ""
    with np.load(fc.home / "inputs" / f"{d.t}.npz", allow_pickle=False) as z:
        if cloud != str(z["abi"]):
            raise ValueError("Changed cloud observations")
    image = inputs.scene(sky, d.t)
    result = []
    lookup = {
        (s, int(j)): x
        for s, j, x in zip(saved.sites, saved.leads, saved.data, strict=True)
    }
    sites = sorted({s for s, h in rows})
    patches = {
        s: atmosphere.field(
            d, s, [j for k, h in rows if k == s for j in range(h, h + 3)]
        )
        for s in sites
    }
    for s, h in rows:
        end = lookup[(s, h + 2)]
        ground = end[..., network.WX : network.LAND]
        # Radar channels after F12 are entirely launch-based. The advection
        # channels are zero beyond F12, as in local.evidence.
        radar = end[..., network.SKY :]
        for j in range(h, h + 3):
            state = patches[s][j]
            wx, wind = features.forecast(state, s, d.t, j)
            values = np.concatenate(
                (wx, ground, image.make(s, wind, j), radar), -1
            ).astype("f2")
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite inputs")
            if j == h + 2 and not np.array_equal(values, end):
                diff = np.flatnonzero((values != end).any((0, 1)))
                raise ValueError(f"Endpoint mismatch {s} {d.t} {j} {diff}")
            result.append(values)
    return np.stack(result)


@torch.inference_mode()
def process(job: tuple) -> tuple:
    root, pin, method, t, rows, day = job
    folder = root / "unified" / "triplets" / "weather"
    path = folder / f"{t}.npz"
    site, h = map(np.array, zip(*rows, strict=True))
    if not path.exists():
        if shutil.disk_usage(root).free < 27 * 2**30:
            raise RuntimeError("Research disk limit")
        d = trio_driver.get(root, t, pin)
        context = features_at(root, d, day, rows)
        w, r, m = zip(*(simulate(d, s, h0) for s, h0 in rows), strict=True)
        with path.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                method=method,
                issue=t,
                site=site,
                lead=h,
                mask=np.stack(m),
                features=context,
                weather=np.stack(w),
                noise=np.stack(r),
            )
        path.with_suffix(".part").replace(path)
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["method"]) != method
            or int(z["issue"]) != t
            or not np.array_equal(z["site"], site)
            or not np.array_equal(z["lead"], h)
            or z["features"].shape != (3 * len(h), 32, 32, network.TOTAL)
            or z["weather"].shape != (len(h), 3, 128, 128, 14)
            or not np.isfinite(z["noise"]).all()
        ):
            raise ValueError("Invalid triplet")
    return str(t), digest(path), len(h)


def run(root: Path, pin: str, workers: int, probe: bool) -> None:
    checks = proof(root)
    LOG.info("Replayed %d three-hour calibration sequences", len(checks))
    pairs = trio.read(root, trio_driver.PLAN)
    days = calendar.roster()
    if probe:
        for t in list(pairs)[::75]:
            x = features_at(root, trio_driver.get(root, t, pin), days[t], pairs[t])
            LOG.info("Endpoint proof %d %s", t, x.shape)
        return
    folder = root / "unified" / "triplets" / "weather"
    folder.mkdir(exist_ok=True)
    method = freeze(
        folder / "method.json",
        {
            "drivers": pin,
            "code": digest(Path(__file__)),
            "plan": trio_driver.PLAN,
            "source": {
                m.__name__: digest(Path(m.__file__))
                for m in (
                    trio_driver,
                    atmosphere,
                    native,
                    features,
                    inputs,
                    sequence_run,
                )
            },
            "original": arrays.INPUTS["development"],
            "radar": RADAR,
            "proof": checks,
        },
    )
    jobs = [(root, pin, method, t, pairs[t], days[t]) for t in sorted(pairs)]
    files = {}
    start = time.monotonic()
    count = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, (k, s, n) in enumerate(pool.map(process, jobs), 1):
            files[k] = s
            count += n * 3
            if j in (1, 10, len(jobs)) or j % 25 == 0:
                LOG.info(
                    "Weather %d/%d %d frames %.1fs",
                    j,
                    len(jobs),
                    count,
                    time.monotonic() - start,
                )
    LOG.info(
        "Weather %s",
        freeze(
            folder / "receipt.json", {"method": method, "files": files, "frames": count}
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("drivers")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    p.add_argument("--probe", action="store_true")
    a = p.parse_args()
    run(a.root, a.drivers, a.workers, a.probe)
