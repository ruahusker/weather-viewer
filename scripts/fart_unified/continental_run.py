"""Private continental application and latency study. No verification targets.

For a single issued FART cycle, advance the original noise through every lead
and evaluate the initiation, location and count corrections. Measure boundaries,
coverage, handoffs and timings using the same publication precision. Never
publish or change live files. The archive reconstruction is intentionally timed
apart from operations that would need to be added to the production loop.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import resource
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import grids
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime import national
from scripts.fart_moisture.forecasts import SHARP, check
from scripts.fart_moisture.national import raster
from scripts.fart_unified import continental_draw as draw
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_radar as radar
from scripts.fart_unified import continental_rank as cr

LOG = logging.getLogger(__name__)
RADAR = "4559e0ce368001a6e45907c37b6d8201a414bc087878e5bee07d180ad80a7a73"
FORECASTS = ("original", "fixed", "location", "mild", "count", "half")
CONTROL = (16, 36, 60)
CHUNK = 160000
START = 4
EXAMPLE = (12, 13, 15, 16, 18, 24, 35, 36, 37, 48, 59, 60)
FIELDS = (
    "index.json",
    "anchors.f32",
    "aloft.npy",
    "layers.npz",
    "projection.npy",
    "velocity.npy",
    "velocity_gain.npy",
    *(n + ".z16" for n in sorted(["reflectivity", *ci.CoarseRows.KEYS])),
)


def fingerprint(raw: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(raw).view("u1")).hexdigest()


def identity(folder: Path) -> dict:
    """Bind one completed FART archive, never include another model or future radar."""
    if folder.name != ci.STAMP or folder.is_symlink() or not folder.is_dir():
        raise ValueError("Wrong FART launch")
    rd = grids.Reader(folder.parent, ci.STAMP)
    if (
        not rd.extended
        or rd.horizon != 84
        or rd.ready != 84
        or max(rd.hours["reflectivity"]) != 60
    ):
        raise ValueError("The chosen FART run has not completed yet")
    src = {}
    for name in FIELDS:
        f = folder / name
        if f.is_symlink() or not f.is_file():
            raise ValueError("Missing forecast component")
        src[name] = digest(f)
    return src


class Part:
    def __init__(self, rows: dict, h: int, cells: np.ndarray) -> None:
        self.rows, self.h, self.cells = rows, h, cells

    def _row(self, k: str, h: int) -> np.ndarray:
        if k not in ci.CoarseRows.KEYS or self.h != h:
            raise ValueError("Mismatched forecast row")
        return self.rows[k][self.cells]


def exclude_underground(x: np.ndarray, s: np.ndarray, u: np.ndarray) -> None:
    """Neutralize unsupported temperatures, shear, humidity and pressure motion."""
    valid = (s[:, 0, None] > np.asarray(ci.LEVELS)[None]) & (u[..., 4] > s[:, 5, None])
    for k, j in [(7, 1), (8, 3), (10, 2), (11, 2)]:
        x[~valid[:, j], k] = np.nan
    x[~(valid[:, 1] & valid[:, 3]), 9] = np.nan


class Replay:
    def __init__(self, root: Path, issued: Path) -> None:
        started = time.perf_counter()
        self.data = ci.Inputs(root, issued)
        self.reader = self.data.src.reader
        self.sharp = draw.gen.ReflGenCompanion(SHARP, check(SHARP), {}, seed=ci.ISSUE)
        self.sharp.model.to(memory_format=torch.channels_last)
        self.model = cr.Ensemble(root)
        self.chunks = []
        for i in range(0, self.reader.cells, CHUNK):
            idx = np.arange(i, min(i + CHUNK, self.reader.cells))
            self.chunks.append(ci.Columns(issued, ci.STAMP, idx))
        if (
            not np.array_equal(self.sharp.mask, self.data.area[ci.EDGE])
            or self.sharp.FIRST != START
        ):
            raise ValueError("Original activation changed")
        self.previous = {}
        self.old = []
        setup = time.perf_counter()
        self.radar, self.log = radar.build(root, RADAR)
        self.log.update(loading=setup - started, assembly=time.perf_counter() - setup)
        self.cursor = START - 1

    def original(self, h: int) -> np.ndarray:
        b = np.full(ci.SIZE, draw.gen.CLEAR_DBZ, "f")
        b[self.data.area] = self.reader._row("reflectivity", h)
        if not np.isfinite(b).all() or np.any((b < 5) & (b != draw.gen.CLEAR_DBZ)):
            raise ValueError("Missing original grid")
        return b

    def inputs(self, h: int) -> tuple:
        if self.cursor + 1 != h or not START <= h <= 60:
            raise ValueError("Noise must advance on each lead")
        wind = np.empty((self.reader.cells, 2), "f")
        active = h >= 16
        if active:
            rows = {k: self.reader._row(k, h) for k in ci.CoarseRows.KEYS}
            weather = np.empty((self.reader.cells, 14), "f")
        for sub in self.chunks:
            ground, u = sub.profile(h)
            ids = sub.cells
            shear = (ground[:, 0] > 700) & (u[:, 2, 4] > ground[:, 5])
            wind[ids] = np.where(shear[:, None], u[:, 2, 2:4], np.array([10, 0], "f"))
            if active:
                fine = ci.public_weather(Part(rows, h, ids), h, ground, u)
                exclude_underground(fine, ground, u)
                weather[ids] = fine
            del ground, u
        u = raster(wind[:, 0], 10.0) * (1.852 / 3.0)
        v = -raster(wind[:, 1]) * (1.852 / 3.0)
        z = self.sharp.noise.step(u.clip(-12, 12), v.clip(-12, 12), rho=self.sharp.rho)
        self.cursor = h
        if not active:
            return None, z
        field = np.empty((*self.sharp.mask.shape, 14), "f")
        field[:] = [0, 0, 0, 55, 45, 0, 0, 8, -14, 20, 60, 0, 0, 0]
        field[self.sharp.mask] = weather
        if not np.isfinite(weather[:, :7]).all():
            raise ValueError("Missing published weather")
        return field, z

    def generate(self, h: int) -> tuple:
        then = time.perf_counter()
        fine, z = self.inputs(h)
        timing = {"rebuild": time.perf_counter() - then}
        if h < 12:
            return {}, timing, {}
        original = self.original(h)
        valid = self.data.area
        if h <= 15:
            maps = dict.fromkeys(FORECASTS, original)
            info = {}
        else:
            then = time.perf_counter()
            features = self.data.features(h, self.radar)
            rebuild = time.perf_counter()
            p, q, raw = self.model.predict(features, valid, h)
            preds = time.perf_counter()
            fixed, info = draw.pair(
                self.sharp,
                ci.ISSUE,
                h,
                fine,
                z,
                raw["full"],
                features,
                original,
                valid,
                h in CONTROL,
            )
            drawn = time.perf_counter()
            location, mild, limited = cr.refine(original, fixed, valid, h, p, q)
            half = draw.half(tuple(self.old), original, limited, valid, h)
            maps = dict(
                zip(
                    FORECASTS,
                    (original, fixed, location, mild, limited, half),
                    strict=True,
                )
            )
            timing.update(
                weather=rebuild - then,
                net=preds - rebuild,
                sampling=drawn - preds,
                region=time.perf_counter() - drawn,
            )
            info["rank"] = fingerprint(p)
            info["area"] = fingerprint(q)
        self.old = [*self.old[-1:], original]
        values = {k: draw.serialized(v, original, valid, h) for k, v in maps.items()}
        return values, timing, info


def boundary(field: np.ndarray, ok: np.ndarray, line: int) -> list:
    """Count 20 dBZ crossings at fixed grid lines and the neighboring columns."""
    wet = field >= 20
    checks = []
    for a, m in ((wet, ok), (wet.T, ok.T)):
        valid = m[:, 1:] & m[:, :-1]
        cross = (a[:, 1:] != a[:, :-1]) & valid
        idx = np.arange(1, a.shape[1]) % line
        checks.append(
            [
                [int(cross[:, idx == s].sum()), int(valid[:, idx == s].sum())]
                for s in (line - 1, 0, 1)
            ]
        )
    return checks


def metrics(x: np.ndarray, b: np.ndarray, prior: np.ndarray, ok: np.ndarray) -> dict:
    if x.shape != b.shape or prior.shape != x.shape or x.shape != ok.shape:
        raise ValueError("Mixed spatial grids")
    cross = (x >= 20) != (b >= 20)
    return {
        "sha": fingerprint(x),
        "changed20": int(np.count_nonzero(cross & ok)),
        "up20": int(np.count_nonzero((x >= 20) & cross & ok)),
        "new5": int(np.count_nonzero((x >= 5) & (b < 5) & ok)),
        "frames": national.measures(x, prior, ok),
        "seams": {str(k): boundary(x, ok, k) for k in (32, 96, 128)},
    }


def design(pin: str) -> dict:
    modules = [
        ci,
        cr,
        draw,
        radar,
        draw.gen,
        draw.draft,
        draw.replay,
        cr.rank,
        cr.overlap,
        cr.nearby_flow,
        draw.revival,
        draw.allocation,
        draw.tendency,
        draw.budget,
        ci.f,
        ci.local,
        cr.forecast,
        grids,
        national,
    ]
    return {
        "stamp": ci.STAMP,
        "source": pin,
        "station": ci.OBS,
        "satellite": ci.CLOUD,
        "radar": RADAR,
        "models": cr.PINS,
        "control": list(CONTROL),
        "cuda": False,
        "torch": str(torch.__version__),
        "maps": list(FORECASTS),
        "code": digest(Path(__file__)),
        "modules": {m.__name__: digest(Path(m.__file__)) for m in modules},
    }


@torch.inference_mode()
def run(root: Path, issued: Path, limit: int, tag: str) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if (
        limit not in (16, 60)
        or tag not in ("pilot", "audit")
        or (limit == 60) != (tag == "audit")
    ):
        raise ValueError("Invalid private replay")
    name = ci.directory(root)
    folder = name / tag
    folder.mkdir(exist_ok=True)
    pin = freeze(name / "issued.json", identity(issued / ci.STAMP))
    method = freeze(folder / "method.json", design(pin))
    if (folder / "receipt.json").exists():
        raise FileExistsError("The timing report is already complete")
    clock = time.perf_counter()
    state = Replay(root, issued)
    LOG.info("Launch sensors %s", state.log)
    results = {}
    prior = {}
    for h in range(START, limit + 1):
        if shutil.disk_usage(folder).free < 35 * 2**30:
            raise RuntimeError("Archive headroom")
        start = time.perf_counter()
        cpu = time.process_time()
        values, cost, info = state.generate(h)
        cost.update(total=time.perf_counter() - start, cpu=time.process_time() - cpu)
        measures = {}
        if values:
            for key, v in values.items():
                measures[key] = metrics(
                    v, values["original"], prior.get(key, v), state.data.area
                )
            if h in EXAMPLE:
                dest = folder / f"{h:02d}.npz"
                packed = {
                    k: grids.pack("reflectivity", v[ci.EDGE]) for k, v in values.items()
                }
                if not dest.exists():
                    with dest.with_suffix(".part").open("wb") as f:
                        np.savez_compressed(f, method=method, lead=h, **packed)
                    dest.with_suffix(".part").replace(dest)
                with np.load(dest, allow_pickle=False) as f:
                    if (
                        str(f["method"]) != method
                        or int(f["lead"]) != h
                        or any(not np.array_equal(f[k], x) for k, x in packed.items())
                    ):
                        raise ValueError("Changed private output")
                info["example"] = digest(dest)
            prior = values
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        results[str(h)] = {
            "time": cost,
            "details": info,
            "maps": measures,
            "peak_kib": peak,
        }
        LOG.info(
            "F%02d %.1fs (CPU %.1fs), %.0f MiB peak, %s",
            h,
            cost["total"],
            cost["cpu"],
            peak / 1024,
            [measures[k]["changed20"] for k in measures],
        )
    if identity(issued / ci.STAMP) != json.loads((name / "issued.json").read_bytes()):
        raise ValueError("Forecast changed during reconstruction")
    receipt = freeze(
        folder / "receipt.json",
        {
            "method": method,
            "launch": state.log,
            "results": results,
            "wall": time.perf_counter() - clock,
        },
    )
    LOG.info("Private %s %s", tag, receipt)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("tag", choices=("pilot", "audit"))
    parser.add_argument("--issued", type=Path, default=Path("data/plains/grids"))
    args = parser.parse_args()
    run(args.root, args.issued, 16 if args.tag == "pilot" else 60, args.tag)
