"""Transfer a 2025 development rule to the earlier F23–24, 35–36, 47–48 and 59–60 archive.

This is a sensitivity analysis on previously seen dates, not independent
verification. Only FART's original station forecasts are used. The shorter
archive supports backward pressure tendency, and lacks the microwave and
Doppler corrections. Never infer a centered tendency from another launch.
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import column_replay as col
from scripts.fart_analysis import ingredients as data
from scripts.fart_analysis import resolution as mesh
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import archive, samples
from scripts.fart_moisture import environment as env
from scripts.fart_moisture import episode_weather as ep
from scripts.fart_moisture import sequence_run as flow
from scripts.fart_moisture.diagnostics import AREA, SUBSET

LOG = logging.getLogger(__name__)
WORK = None


def roster(root: Path) -> list:
    src = root.parent / "v1"
    if digest(src / "main.json") != samples.PLAN_HASH["main"]:
        raise ValueError("Changed development plan")
    cases = [
        r for r in archive.cases(src, "main", 2025) if r["lead"] in (24, 36, 48, 60)
    ]
    if len(cases) != 1356 or sum(len(r["sites"]) for r in cases) != 6584:
        raise ValueError("Development calendar")
    return cases


class Engine:
    def __init__(self, root: Path):
        self.root = root
        self.models = [
            col.supply_net.load(root, m, "cpu")[0] for m in col.supply_net.MODES
        ]
        self.solver = mesh.Solver(15)
        weights = env.Weights()
        self.area = lru_cache(maxsize=12)(
            lambda name: env.Area(weights, mesh.center(name))
        )

    def fields(self, state: tuple, names: list) -> dict:
        st, t, times, surface, raw, air = state
        solver = self.solver
        # Archive runs stop at the requested hour, even when a later
        # forecast exists. The backward three-hour tendency uses h-3 and h.
        anchors = {j: np.empty((solver.n, 46), "f") for j in (-4, -1)}
        offset = 0
        for g in solver.parts:
            ctx = g.begin(st.surface[:, 0], t, times, surface, raw, air)
            for j in anchors:
                s, u, _ = g.prepare(
                    ctx, t, int(times[j]), surface[j], raw[j], air[j], False
                )
                v = anchors[j][offset : offset + g.n]
                v[:, :6] = s
                v[:, 6:] = u.reshape(g.n, -1)
            offset += g.n
        if offset != solver.n:
            raise ValueError("Atmospheric coverage mismatch")
        change = (anchors[-1][:, 0] - anchors[-4][:, 0]) / 3
        result = {}
        for j in (-2, -1):
            q = anchors[-1] if j == -1 else (anchors[-1] * 2 + anchors[-4]) / 3
            z, _ = solver.physics.diagnose(
                q[:, :6], q[:, 6:].reshape(solver.n, 8, 5), change
            )
            for name in names:
                result[name, t, int(times[j])] = mesh.extract(
                    z, 5, mesh.center(name), solver.mask
                )[0]
        return result

    def prepare(self, job: dict) -> tuple:
        folder = self.root.parent / "v1"
        state = env.station_launch(folder, job)
        st, t, times, surface, raw, air = state
        names = [x["site"] for x in job["sites"]]
        physics = self.fields(state, names)
        rows = []
        args = []
        for site in names:
            area = self.area(site)
            c, f = area.air, area.image
            coarse = c.begin(st.surface[:, 0], t, times, surface, raw, air)
            fine = f.begin(st.surface[:, 0], t, times, surface, raw, air)
            prev = f.prepare(
                fine, t, int(times[-3]), surface[-3], raw[-3], air[-3], False
            )[0]
            ids = {j + int(lag) for j in (-2, -1) for lag in ep.OFFSETS}
            hist = {
                j: ep.pressure(
                    c,
                    c.prepare(
                        coarse, t, int(times[j]), surface[j], raw[j], air[j], False
                    ),
                )
                for j in sorted(ids)
            }
            noise = flow.spin(
                site, t, np.stack([col.flow(hist[-2 + int(k)]) for k in ep.OFFSETS])
            )
            for j in (-2, -1):
                h = int(times[j])
                if j == -1:
                    flow.advect(noise, flow.weather_wind(col.flow(hist[-1])))
                current = f.prepare(fine, t, h, surface[j], raw[j], air[j], True)
                x = ep.fine(f, prev, current)
                prev = current[0]
                profile, local, travel = col.predictor(
                    area, t, h, np.stack([hist[j - k] for k in (3, 1, 0)]), x
                )
                x[~f.mask] = col.EMPTY
                w = col.supply.physics(profile[None].astype("f2"), c.geometry)[0]
                args.append((profile, local, travel, w))
                rows.append(
                    {
                        "name": site,
                        "at": area.at,
                        "lead": h,
                        "valid": t + h,
                        "offset": j + 2,
                        "noise": noise.field.copy(),
                        "coarse": f.mask[SUBSET],
                        "support": f.mask,
                        "weather": x,
                    }
                )
        a = {k: np.stack([d[k] for d in rows]) for k in rows[0]}
        profile, local, travel, water = [
            np.stack(g).astype("f2") for g in zip(*args, strict=True)
        ]
        x = col.supply_net.inputs(profile, water[:, col.supply.INSET, col.supply.INSET])
        tensors = tuple(col.spatial_fit.tensor(z, "cpu") for z in (x, local, travel))
        prob = np.stack(
            [col.spatial_score.probability(m, tensors) for m in self.models], 1
        ).astype("f2")
        a["prob"] = np.stack([prob, prob], 1)
        a["supply"] = water[:, None, AREA[0], AREA[1]]
        a["analysis"] = a["weather"][..., 9:12]
        return a, physics


def init(root: Path) -> None:
    global WORK
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    WORK = Engine(root)


@torch.inference_mode()
def prepare(job: dict) -> tuple:
    if WORK is None:
        raise RuntimeError("Missing worker")
    dest = WORK.root / "repeat" / (job["key"] + ".npz")
    if dest.exists():
        return job, None, None
    return job, *WORK.prepare(job)


def run(root: Path, n: int, limit: int) -> None:
    start = time.monotonic()
    cases = roster(root)
    folder = root / "repeat"
    folder.mkdir(parents=True, exist_ok=True)
    bands = data.load_bands(root, 2025, sorted({j["issue"] for j in cases}))
    ident = freeze(
        folder / "method.json",
        {
            "script": digest(Path(__file__)),
            "code": {
                m.__name__: digest(Path(m.__file__))
                for m in (data, mesh, col, data.rain, env)
            },
            "band": digest(
                data.band.folder(root, 2025, data.band_net.SEEDS) / "receipt.json"
            ),
            "plan": samples.PLAN_HASH["main"],
            "forecast": "raw backward 15km",
            "sequences": len(cases),
        },
    )
    gen = data.rain.replay.Generator("mps")
    files = {}
    count = 0
    if limit:
        cases = cases[:limit]
    with ProcessPoolExecutor(max_workers=n, initializer=init, initargs=(root,)) as pool:
        for j, (job, a, physics) in enumerate(pool.map(prepare, cases), 1):
            dest = folder / (job["key"] + ".npz")
            if a is not None:
                maps = data.rain.pack(a, gen)
                z = data.forecast(a, maps, bands, physics)
                with dest.with_suffix(".part").open("wb") as f:
                    np.savez(f, **z, identity=ident)
                dest.with_suffix(".part").replace(dest)
            with np.load(dest, allow_pickle=False) as f:
                if (
                    str(f["identity"]) != ident
                    or not np.all(f["valid"] - f["lead"] == job["issue"])
                    or not np.all(f["lead"] - f["offset"] == job["lead"] - 1)
                    or list(f["name"])
                    != [d["site"] for d in job["sites"] for i in [0, 1]]
                ):
                    raise ValueError("Mismatched episode")
                count += len(f["valid"])
            files[dest.name] = digest(dest)
            if j == 1 or j % 30 == 0 or j == len(cases):
                LOG.info(
                    "%d/%d %d maps %.1fs",
                    j,
                    len(cases),
                    count,
                    time.monotonic() - start,
                )
    if not limit:
        LOG.info(
            "Archive %s",
            freeze(
                folder / "receipt.json",
                {"manifest": ident, "count": count, "files": files},
            ),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 10), default=6)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run(a.root, a.workers, a.limit)
