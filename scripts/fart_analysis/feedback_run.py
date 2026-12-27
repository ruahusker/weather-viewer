"""Run reset and rolling FART atmospheres. Only forecast files are opened.

The dense arrays live for one step. Retain the differences at exact balloon
locations and on the same 15 km inputs to each held-out radar patch. Both
the 15 and 60 km experiments use numerical guidance from one FART launch.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import background as bg
from scripts.fart_analysis import drivers, feedback, mapping, rolling_cost, transport
from scripts.fart_analysis import resolution as res
from scripts.fart_analysis.calendar import digest, freeze, issues

LOG = logging.getLogger(__name__)
STATE = None


def folder(root: Path, year: int, km: int) -> Path:
    return root / "rolling" / str(year) / str(km)


def schedule(year: int, km: int) -> list:
    if year not in (2023, 2024, 2025) or km not in (15, 60):
        raise ValueError("Development only")
    return issues(year).tolist()


class Analysis:
    def __init__(self, root: Path, km: int):
        self.km = km
        self.root = root
        g = bg.Mesh.build()
        self.nation = None
        if km == 60:
            self.mesh = g
            self.offset = np.asarray([axis[0] for axis in bg.AXES])
        else:
            self.nation = res.Solver(km)
            self.mesh = rolling_cost.Mesh(self.nation.physics.g)
            self.offset = np.array([km // 6, km // 6])
        self.coordinates = np.array(g.indices)[:, -len(g.ids) :]
        self.solver = feedback.Update(self.mesh, km)
        self.points = self.stencil(self.coordinates)
        self.keys = res.groups(root, 2025)

    def stencil(self, xy: np.ndarray) -> mapping.Stencil:
        return mapping.Stencil.create(
            self.mesh, (xy - self.offset[:, None]) / (self.km / 3)
        )

    def initial(self, t: int) -> bg.Weather:
        w = bg.Weather.load(self.root, t, True)
        if self.nation is not None:
            d = drivers.Driver.load(self.root, t)
            cache = self.nation.weather(d, list(range(len(bg.TIME))))
            w.ground = np.stack([cache[i][:, :6] for i in range(len(cache))])
            w.air = np.stack(
                [cache[i][:, 6:].reshape(-1, 8, 5)[:, :6] for i in range(len(cache))]
            )
        return w

    def evolve(self, t: int) -> dict:
        w = self.initial(t)
        solver = self.solver
        times = bg.schedule(t)
        schedule = defaultdict(list)
        for site, h in self.keys.get(t, []):
            schedule[h].append(site)
        site_xy = {}
        for site, _ in self.keys.get(t, []):
            if site in site_xy:
                continue
            a = res.env.axes(res.center(site), 128, 1)
            site_xy[site] = self.stencil(np.stack([r[res.SUBSET].ravel() for r in a]))
        earlier = base = feedback.Weather.from_run(w, 0)
        samples = []
        sites = []
        fields = []
        leads = []
        stats = []
        for h in range(1, 61):
            after = feedback.Weather.from_run(w, h)
            proposals = []
            for previous in (base, earlier):
                current, wet, budget = solver.step(previous, base, after)
                proposals.append((current.change(after), current.ok))
                stats.append(
                    [
                        budget.residual,
                        float(np.mean(wet > 0)),
                        float(np.mean(wet)),
                        float(np.max(abs(current.pressure - after.pressure))),
                    ]
                )
            earlier = current
            base = after
            # A buried pressure level gets a zero increment. The same
            # common above-ground targets are enforced during scoring.
            valid = proposals[0][1] & proposals[1][1] & after.ok
            both = np.concatenate([v[0] for v in proposals], -1)
            if not np.isfinite(both).all():
                raise ValueError("Missing correction")
            if h in times:
                samples.append(self.points.apply(both, valid))
            for site in schedule[h]:
                sites.append(site)
                leads.append(h)
                fields.append(
                    site_xy[site].apply(both, valid).reshape(25, 25, 6, 8).astype("f2")
                )
        if len(samples) != 5:
            raise ValueError("Missed flight")
        return {
            "h": times,
            "values": np.stack(samples),
            "pressure": np.reshape(stats, (60, 2, 4)),
            "sites": sites,
            "lead": leads,
            "fields": np.asarray(fields, dtype="f2"),
        }


def init(root: Path, km: int) -> None:
    global STATE
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    STATE = Analysis(root, km)


def one(args: tuple) -> tuple:
    t, dest, key = args
    if STATE is None:
        raise RuntimeError("Missing engine")
    src = bg.path(STATE.root, t)
    if not dest.exists():
        x = STATE.evolve(t)
        with dest.with_suffix(".part").open("wb") as f:
            np.savez(f, t=t, identity=key, source=digest(src), **x)
        dest.with_suffix(".part").replace(dest)
    with np.load(dest, allow_pickle=False) as f:
        if (
            str(f["identity"]) != key
            or int(f["t"]) != t
            or str(f["source"]) != digest(src)
            or not np.array_equal(f["h"], bg.schedule(t))
            or f["values"].shape != (5, 77, 6, 8)
            or not np.isfinite(f["fields"]).all()
            or list(zip(f["sites"], f["lead"], strict=True)) != STATE.keys.get(t, [])
        ):
            raise ValueError("Mismatched forecast")
    return t, digest(dest)


def run(root: Path, years: list, km: int, workers: int, limit: int) -> None:
    begin = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(root, km)
    ) as pool:
        for y in years:
            out = folder(root, y, km)
            out.mkdir(exist_ok=True, parents=True)
            times = schedule(y, km)
            sig = freeze(
                out / "method.json",
                {
                    "code": digest(Path(__file__)),
                    "year": y,
                    "km": km,
                    "hours": times,
                    "sources": {
                        x.__name__: digest(Path(x.__file__))
                        for x in (
                            feedback,
                            feedback.bal,
                            transport,
                            mapping,
                            bg,
                            res,
                            drivers,
                        )
                    },
                },
            )
            files = {}
            work = [(t, out / f"{t}.npz", sig) for t in times[: limit or None]]
            for j, (t, sha) in enumerate(pool.map(one, work), 1):
                files[str(t)] = sha
                if j == 1 or j % 12 == 0 or j == len(work):
                    LOG.info(
                        "%d km %d %d/%d %.1fs",
                        km,
                        y,
                        j,
                        len(work),
                        time.monotonic() - begin,
                    )
            if not limit:
                LOG.info(
                    "Replay %s",
                    freeze(out / "receipt.json", {"method": sig, "files": files}),
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--km", type=int, choices=(60, 15), required=True)
    p.add_argument(
        "--years", type=int, choices=(2023, 2024, 2025), nargs="+", required=True
    )
    p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.years, a.km, a.workers, a.limit)
