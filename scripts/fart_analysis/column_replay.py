"""Make the same forecast twice, changing only the wind and humidity analysis.

Retain the paired fine weather arrays and separate echo probabilities so
we can assess analysis, precipitation physics, and rendering independently.
No verifying weather is needed to prepare a reserved forecast.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains.kinematics import KNOT
from scripts.fart_analysis import (
    air_report,
    drivers,
    integrate,
    mapping,
    radar_archive,
    supply,
    supply_net,
    weights,
)
from scripts.fart_analysis import background as bg
from scripts.fart_analysis.calendar import digest, freeze, issues
from scripts.fart_moisture import environment as env
from scripts.fart_moisture import (
    episode_pairs,
    sequence_run,
    spatial_fit,
    spatial_score,
    spatial_tiles,
)
from scripts.fart_moisture import episode_weather as ep
from scripts.fart_moisture import spatial_air as air
from scripts.fart_moisture.diagnostics import AREA, SUBSET
from scripts.fart_moisture.following_inputs import center

LOG = logging.getLogger(__name__)
EMPTY = np.array([0, 0, 0, 55, 45, 0, 0, 8, -14, 20, 60, 0, 0, 0], "f2")
LEVELS = bg.NLEVEL


def roster(root: Path, year: int) -> list[tuple[str, int, int, int]]:
    if year == 2025:
        f = root.parent / "episodes/observed/paired.npz"
        if digest(f) != episode_pairs.OBSERVED:
            raise ValueError("Changed development samples")
        jobs = []
        times = issues(year).tolist()
        with np.load(f, allow_pickle=False) as z:
            for name, valid, at in zip(z["site"], z["valid"], z["at"], strict=True):
                if tuple(at) != center(str(name)):
                    raise ValueError("Moved development target")
                for t in times:
                    lead = int(valid) - t
                    if 14 <= lead <= 60:
                        jobs.append((str(name), t, lead - 1, 2))
        if len(jobs) != 1279:
            raise ValueError("Changed development windows")
    elif year == 2026:
        jobs = [
            (s, j["issue"], j["lead"], 3)
            for j in radar_archive.read(root / "radar-plan.json")
            for s in j["sites"]
        ]
        if len(jobs) != 4608:
            raise ValueError("Changed confirmation windows")
    else:
        raise ValueError("Expected 2025 or 2026")
    if len(set(jobs)) != len(jobs) or any(
        h < 13 or h + n - 1 > 60 for s, t, h, n in jobs
    ):
        raise ValueError("Bad sample")
    return sorted(jobs)


def correct(
    s: np.ndarray, u: np.ndarray, humidity: np.ndarray, wind: np.ndarray
) -> np.ndarray:
    """Map an additive humidity change over liquid to an equivalent dew point."""
    if (
        u.ndim != 3
        or humidity.shape != (len(s), LEVELS)
        or wind.shape != (*humidity.shape, 2)
    ):
        raise ValueError("Correction geometry")
    out = u.copy()
    a = out[:, :LEVELS]
    ok = bg.valid(a, s)
    use = ok & (humidity != 0)
    t, d = a[..., 0][use], a[..., 1][use]
    wet = (env.rh(t, d) + humidity[use]).clip(0.01, 100)
    v = np.log(wet / 100) / 17.625 + t / (243.04 + t)
    a[..., 1][use] = np.minimum(t, 243.04 * v / (1 - v))
    a[..., 2:4][ok] += wind[ok] / KNOT
    if not np.isfinite(out).all():
        raise ValueError("Invalid projection")
    return out


def stencil(
    mesh: bg.Mesh, at: tuple[int, int], g: env.Grid, stride: int
) -> mapping.Stencil:
    index = env.axes(at, len(g.mask), stride)
    x = np.stack(
        [(a[g.mask] - b[0]) / bg.STEP for a, b in zip(index, bg.AXES, strict=True)]
    )
    return mapping.Stencil.create(mesh, x)


def predictor(
    area: env.Area, t: int, h: int, levels: np.ndarray, fine: np.ndarray
) -> tuple:
    """Identical three-hour column history and local inputs to Patch.compute."""
    g = area.air.geometry
    p = levels.astype("f")
    p[..., 0] += 925
    profile, travel = air.fields(g, *p)
    use = air.state(p[-1], 2, g.mask)[1] & air.state(p[-2], 2, g.mask)[1]
    local = air.point(
        fine[SUBSET].astype("f"), spatial_tiles.longitude(area.at), t + h, h, use[AREA]
    )
    return profile, local, travel[AREA]


def flow(p: np.ndarray) -> np.ndarray:
    v = p[..., 18:20].astype("f")
    v[p[..., 20] <= p[..., 5]] = np.nan
    return v


@dataclass
class Launch:
    data: drivers.Driver
    weather: bg.Weather
    delta: np.ndarray

    @classmethod
    def make(cls, root: Path, t: int, receipt: dict) -> Launch:
        path = integrate.file(root, t)
        if digest(path) != receipt["hourly"] or receipt["issue"] != t:
            raise ValueError("Unverified analysis")
        return cls(
            drivers.Driver.load(root, t),
            bg.Weather.load(root, t, True),
            np.load(path, mmap_mode="r"),
        )

    def field(self, h: int) -> tuple:
        w = self.weather
        valid = bg.valid(mapping.at_hour(w.air, h, 3), mapping.at_hour(w.ground, h, 3))
        return integrate.decode(self.delta[h]), valid


class Producer:
    def __init__(self, root: Path, source: dict):
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        self.root = root
        self.source = source
        self.mesh = bg.Mesh.build()
        self.gain = weights.Gain.read(root / "gain.npy", air_report.GAIN)
        self.models = [supply_net.load(root, m, "cpu")[0] for m in supply_net.MODES]
        self.base = env.Weights()
        self.name = None
        self.launch = lru_cache(maxsize=8)(self._launch)

    def _launch(self, t: int) -> Launch:
        return Launch.make(self.root, t, self.source[t])

    def setup(self, site: str) -> None:
        if self.name == site:
            return
        self.name = site
        at = center(site)
        self.area = env.Area(self.base, at)
        self.coarse = stencil(self.mesh, at, self.area.air, env.STRIDE)
        self.fine = stencil(self.mesh, at, self.area.image, 1)

    def sequence(self, site: str, t: int, h: int, n: int) -> list:
        self.setup(site)
        run = self.launch(t)
        d = run.data
        c, f = self.area.air, self.area.image

        def start(g: env.Grid) -> np.ndarray:
            return g.begin(d.obs[None], t, drivers.HOURS, d.surface, d.raw, d.air)

        w0 = start(f)
        a0 = start(c)

        def make(g: env.Grid, i: int, fine: bool = False) -> tuple:
            return g.prepare(
                w0 if g is f else a0, t, i, d.surface[i], d.raw[i], d.air[i], fine
            )

        def adjust(i: int, source: tuple, where: mapping.Stencil) -> tuple:
            ground, upper, extra = source
            q, v = self.gain.values(where.apply(*run.field(i)), i, "joint")
            return ground, correct(ground, upper, q, v), extra

        coarse = {}
        history = {i - lag for i in range(h, h + n) for lag in (3, 1, 0)}
        for i in sorted(history | {h - 6}):
            original = make(c, i)
            coarse[i] = (
                ep.pressure(c, original),
                ep.pressure(c, adjust(i, original, self.coarse))
                if i in history
                else None,
            )
        noise = sequence_run.spin(
            site, t, np.stack([flow(coarse[h + int(j)][0]) for j in ep.OFFSETS])
        )
        prev = make(f, h - 1)[0]
        rows = []
        predictors = []
        for i in range(h, h + n):
            if i != h:
                sequence_run.advect(
                    noise, sequence_run.weather_wind(flow(coarse[i][0]))
                )
            state = make(f, i, True)
            wx = ep.fine(f, prev, state)
            analysis = ep.fine(f, prev, adjust(i, state, self.fine))
            if not np.array_equal(
                np.isfinite(wx[..., 0]), f.mask
            ) or not np.array_equal(wx[..., :9], analysis[..., :9], equal_nan=True):
                raise ValueError("Changed shared weather")
            for arm, x in enumerate((wx, analysis)):
                p = np.stack([coarse[i - lag][arm] for lag in (3, 1, 0)])
                predictors.append(predictor(self.area, t, i, p, x))
                x[~f.mask] = EMPTY
            prev = state[0]
            rows.append(
                {
                    "name": site,
                    "at": self.area.at,
                    "support": f.mask,
                    "coarse": f.mask[SUBSET],
                    "valid": t + i,
                    "lead": i,
                    "offset": i - h,
                    "noise": noise.field.copy(),
                    "weather": wx,
                    "analysis": analysis[..., 9:12],
                }
            )
        raw, local, travel = [
            np.stack(a).astype("f2") for a in zip(*predictors, strict=True)
        ]
        physical = supply.physics(raw, c.geometry)
        x = supply_net.inputs(raw, physical[:, supply.INSET, supply.INSET])
        predictors = tuple(spatial_fit.tensor(v, "cpu") for v in (x, local, travel))
        p = np.stack(
            [spatial_score.probability(models, predictors) for models in self.models],
            axis=1,
        )
        for k, row in enumerate(rows):
            row["prob"] = p[k * 2 : k * 2 + 2].astype("f2")
            row["supply"] = physical[k * 2 : k * 2 + 2][:, AREA[0], AREA[1]].astype(
                "f2"
            )
        return rows


MAKER: Producer | None = None


def init(root: Path, source: dict) -> None:
    global MAKER
    MAKER = Producer(root, source)


@torch.inference_mode()
def bundle(args: tuple) -> tuple[str, str, int]:
    if MAKER is None:
        raise RuntimeError("Missing forecast engine")
    group, output, identity = args
    count = sum(j[3] for j in group)
    if not output.exists():
        data = [r for job in group for r in MAKER.sequence(*job)]
        tmp = output.with_suffix(".part")
        with tmp.open("wb") as out:
            np.savez(
                out,
                identity=identity,
                **{k: np.stack([d[k] for d in data]) for k in data[0]},
            )
        tmp.replace(output)
    with np.load(output, allow_pickle=False) as f:
        got = list(zip(f["name"], f["valid"], f["lead"], f["offset"], strict=True))
        if str(f["identity"]) != identity or got != expected(group):
            raise ValueError("Inconsistent weather cache")
    return output.name, digest(output), count


def expected(group: list) -> list:
    return [(s, t + h + i, h + i, i) for s, t, h, n in group for i in range(n)]


def groups(jobs: list) -> dict:
    sites = defaultdict(list)
    for job in jobs:
        sites[job[0]].append(job)
    return {
        f"{site}-{i:03d}.npz": group[i : i + 6]
        for site, group in sorted(sites.items())
        for i in range(0, len(group), 6)
    }


def run(root: Path, year: int, workers: int, limit: int = 0) -> None:
    if shutil.disk_usage(root).free < 40 * 1024**3:
        raise ValueError("Check available scratch space")
    jobs = roster(root, year)
    if limit:
        jobs = jobs[:limit]
    folder = root / ("pilot" if limit else "columns") / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    src = root / f"hourly/inventory-{year}.json"
    source = {j["issue"]: j for j in json.loads(src.read_bytes())["cases"]}
    receipts = {m: supply_net.load(root, m, "cpu")[1] for m in supply_net.MODES}
    sig = freeze(
        folder / "manifest.json",
        {
            "year": year,
            "paths": jobs,
            "code": digest(Path(__file__)),
            "models": receipts,
            "weather": digest(src),
            "gain": air_report.GAIN,
        },
    )
    work = [(group, folder / name, sig) for name, group in groups(jobs).items()]
    files = {}
    start = time.monotonic()
    seen = 0
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(root, source)
    ) as pool:
        for j, (key, sha, n) in enumerate(pool.map(bundle, work), 1):
            files[key] = sha
            seen += n
            if j == 1 or j % 20 == 0 or j == len(work):
                LOG.info(
                    "%s %d/%d %d maps %.1fs",
                    year,
                    j,
                    len(work),
                    seen,
                    time.monotonic() - start,
                )
    LOG.info(
        "Paired atmosphere %s",
        freeze(
            folder / "receipt.json", {"manifest": sig, "files": files, "count": seen}
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--year", type=int, choices=(2025, 2026), required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.year, a.workers, a.limit)
