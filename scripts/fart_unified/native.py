"""Reconstruct FART's existing weather and noise for daily map-error examples.

Each site and valid hour is a first frame with the standard six-hour noise
spin-up. No target volume, quality flag, or later-issued input is read here.
"""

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

from scripts.fart_analysis import column_replay as col
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import environment as env
from scripts.fart_moisture import episode_weather as ep
from scripts.fart_moisture import sequence_run
from scripts.fart_moisture.following_inputs import center
from scripts.fart_storm import archive, cases, weather
from scripts.fart_unified import arrays, atmosphere, draft, inputs, origin, satellite

LOG = logging.getLogger(__name__)
LOOKBACK = "e0e7074caf1aad203157639e69b948794435ac514dfa98cd83f4140d3c8e29eb"
GROUPS = ("train", "development")


def roster(root: Path, group: str) -> dict:
    if group not in GROUPS:
        raise ValueError("Only daily calendars")
    pairs = {}
    for t, row in sorted(atmosphere.roster(root, group).items()):
        h = np.array([k for s, k in row])
        ok = arrays.same_year(t, h) & (h >= 13)
        if not ok.any():
            continue
        arrays.training_split(t, h[ok])
        pairs[t] = [p for p, valid in zip(row, ok, strict=True) if valid]
        if len(set(pairs[t])) != len(pairs[t]):
            raise ValueError("Duplicate issue and location")
    return pairs


@lru_cache(maxsize=6)
def geometry(site: str) -> env.Area:
    return env.Area(atmosphere.weights(), center(site))


def frame(d: atmosphere.Driver, site: str, h: int) -> tuple:
    """Reference first frame of a 3-hour replay on a sparse list of leads."""
    if not 13 <= h <= 60:
        raise ValueError("Lead outside long replay")
    area = geometry(site)
    f, c = area.image, area.air

    def init(g: env.Grid) -> np.ndarray:
        return g.begin(d.obs[None], d.t, d.times, d.surface, d.raw, d.air)

    image = init(f)
    coarse = init(c)

    def make(g: env.Grid, k: int, fine: bool = False) -> tuple:
        i = d.index(k)
        return g.prepare(
            image if g is f else coarse, d.t, k, d.surface[i], d.raw[i], d.air[i], fine
        )

    wind = np.stack([col.flow(ep.pressure(c, make(c, h + int(j)))) for j in ep.OFFSETS])
    noise = sequence_run.spin(site, d.t, wind).field
    x = ep.fine(f, make(f, h - 1)[0], make(f, h, True))
    if (
        not np.array_equal(np.isfinite(x[..., 0]), f.mask)
        or not np.isfinite(noise).all()
    ):
        raise ValueError("Bad noise or atmospheric coverage")
    x[~f.mask] = col.EMPTY
    return x.astype("f2"), noise.astype("f"), f.mask.copy()


@torch.inference_mode()
def proof(root: Path) -> list[dict]:
    """Compare independent code paths and both sides of the upper-air cutoff."""
    plan = satellite.PLANS["extra"]
    info = cases.load(root, "extra", plan)
    controls = archive.complete(root, info, plan, "weather", draft.WEATHER["extra"])
    result = []
    for t in cases.launches(info)[:2]:
        path, _, _ = archive.check(root, info, plan, t, "weather", controls[str(t)])
        d = atmosphere.Driver.read(root, t, True)
        with np.load(path, allow_pickle=False) as z:
            pairs = cases.pairs(info, t)
            h = z["lead"]
            wx = z["weather"][:, 0]
            noise = z["noise"][:, 0]
            mask = z["mask"]
            for i in sorted(
                {0, int(h.argmin()), int(h.argmax()), len(h) // 2, len(h) - 1}
            ):
                s, k = pairs[i]
                if tuple(z["at"][i]) != center(s):
                    raise ValueError("Wrong center")
                found = frame(d, s, k)
                for name, a, b in zip(
                    ("weather", "noise", "coverage"),
                    found,
                    (wx[i], noise[i], mask[i]),
                    strict=True,
                ):
                    if (
                        a.dtype != b.dtype
                        or a.shape != b.shape
                        or a.tobytes() != b.tobytes()
                    ):
                        raise ValueError(f"Different {name} {t} {s} F{k:02d}")
                result.append(
                    {"issue": int(t), "site": str(s), "lead": int(k), "row": int(i)}
                )
    if len(result) < 6:
        raise ValueError("Too few comparisons")
    return result


def validate(z, t: int, pairs: list, method: str) -> None:
    n = len(pairs)
    if (
        int(z["issue"]) != t
        or str(z["method"]) != method
        or not np.array_equal(z["site"], [s for s, h in pairs])
        or not np.array_equal(z["lead"], [h for s, h in pairs])
        or z["weather"].shape != (n, 128, 128, 14)
        or z["weather"].dtype != np.float16
        or z["mask"].shape != (n, 128, 128)
        or z["mask"].dtype != bool
        or z["noise"].shape != (n, 128, 128)
        or z["noise"].dtype != np.float32
    ):
        raise ValueError("Daily archive changed")


@torch.inference_mode()
def process(job: tuple) -> tuple:
    root, group, t, pairs, method = job
    dest = root / "unified" / group / "native"
    path = dest / f"{t}.npz"
    if not path.exists():
        if shutil.disk_usage(root).free < 25 * 2**30:
            raise RuntimeError("Storage reserve")
        d = origin.get(root, t, LOOKBACK)
        weather_tiles, noise, mask = zip(
            *(frame(d, s, h) for s, h in pairs), strict=True
        )
        with path.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                issue=t,
                method=method,
                site=np.array([s for s, h in pairs]),
                lead=np.array([h for s, h in pairs]),
                weather=np.stack(weather_tiles),
                noise=np.stack(noise),
                mask=np.stack(mask),
            )
        path.with_suffix(".part").replace(path)
    with np.load(path, allow_pickle=False) as z:
        validate(z, t, pairs, method)
    return str(t), digest(path), len(pairs)


def run(root: Path, group: str, workers: int) -> None:
    checks = proof(root)
    LOG.info("%d matched reference weather, mask and texture checks", len(checks))
    if group == "proof":
        return
    schedule = roster(root, group)
    dest = root / "unified" / group / "native"
    dest.mkdir(exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "group": group,
            "count": sum(map(len, schedule.values())),
            "code": {
                m.__name__: digest(Path(m.__file__))
                for m in (origin, atmosphere, weather, env, ep, sequence_run, col)
            },
            "native": digest(Path(__file__)),
            "lookback": LOOKBACK,
            "primary": inputs.STATIONS,
            "tail": inputs.CONTINUE,
            "proof": checks,
            "control": draft.WEATHER["extra"],
            "generator": weather.GEN,
        },
    )
    start = time.monotonic()
    files = {}
    n = 0
    jobs = [(root, group, t, row, method) for t, row in schedule.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, (t, sha, cnt) in enumerate(pool.map(process, jobs), 1):
            files[t] = sha
            n += cnt
            if j in (1, 10) or j % 40 == 0 or j == len(jobs):
                LOG.info(
                    "%s %d/%d (%d forecasts) %.1fs",
                    group,
                    j,
                    len(jobs),
                    n,
                    time.monotonic() - start,
                )
    LOG.info(
        "Complete %s", freeze(dest / "receipt.json", {"method": method, "files": files})
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=(*GROUPS, "proof"))
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = p.parse_args()
    run(args.root, args.group, args.workers)
