"""Time identical specialist passes on archived FART launch conditions."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import resource
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from pipeline.plains.gusts import GustModel
from pipeline.plains.phase import Phase
from scripts.fart_moisture import environment
from scripts.fart_moisture.forecasts import BASE, sha

LOG = logging.getLogger(__name__)
PINS = {
    "input.sha256": "95aaf584f3be8a0f3dad0919e570b2674993c6676d86429c760f4c15af48d90e",
    "conditions_r29.py": "17e41f0a5b0673c3ad07c4e7cea8f624ddb735f45cb29ef6d901a3059f09a596",
    "conditions_trial.py": "1ca59122b4750a37c11362bfc62eafdd2a92902fa27c0345b4899829a26a7aba",
}
GUST = "677fa442e2478376b7c4ba53b7d60de000d52c0e5d7347b54b1904974e160ab5"


def verify(folder: Path) -> None:
    for name, value in PINS.items():
        if sha(folder / name) != value:
            raise ValueError(f"Changed {name}")
    for line in (folder / "input.sha256").read_text().splitlines():
        digest, rel = line.split()
        if sha(folder / rel) != digest:
            raise ValueError(f"Changed {rel}")
    gust = BASE.parent / "fart-gust-fast-v1"
    manifest = gust / "manifest.json"
    if sha(manifest) != GUST:
        raise ValueError("Changed gust weights")
    for name, checksum in json.loads(manifest.read_text())["files"].items():
        if sha(gust / name) != checksum:
            raise ValueError(f"Changed gust file {name}")


class Watch(ThreadPoolExecutor):
    def __init__(self) -> None:
        super().__init__(max_workers=1)
        self.count = 0
        self.previous = None

    def submit(self, func, *args, **kw) -> Future:
        if self.previous is not None and not self.previous.done():
            raise RuntimeError("Overlapping gust blocks")
        self.count += 1
        self.previous = super().submit(func, *args, **kw)
        return self.previous


def conditions(
    folder: Path, kind: str, release: SimpleNamespace, grid: environment.Grid
):
    path = folder / ("conditions_" + kind + ".py")
    spec = importlib.util.spec_from_file_location(
        "pipeline.plains.benchmark_" + kind, path
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    points = grid.patch.layout.points
    return m.Conditions(
        release,
        points,
        np.arange(grid.n, len(points)),
        grid.patch.elev,
        qpf=m.QPFFastCompanion(BASE.parent / "fart-qpf-fast-v1", {}, {}),
        gusts=m.GustFastCompanion(BASE.parent / "fart-gust-fast-v1", {}, {}),
        residual=m.SurfaceResponseFastCompanion(
            BASE.parent / "fart-response-fast-v1", {}, {}
        ),
    )


def digest(c, h: int, result: np.ndarray, layers: dict) -> dict:
    parts = dict(
        layers,
        **c.probabilities(result),
        response=result,
        phase=c.phase,
        intensity=c.predicted,
        qpf=c.qpf_rate,
        wet_distribution=c.wet_distribution,
        wet=c.wet_input(h, result),
    )
    if not all(np.isfinite(v).all() for v in parts.values()):
        raise ValueError("Nonfinite conditions")
    return {
        k: hashlib.sha256(str((v.shape, v.dtype)).encode() + v.tobytes()).hexdigest()
        for k, v in parts.items()
    }


def measure(folder: Path, out: Path, rows: int, cols: int, repeats: int) -> None:
    verify(folder)
    weights = environment.Weights()
    grid = environment.Grid.strip(
        weights, slice(320, 320 + rows), slice(740, 740 + cols)
    )
    release = SimpleNamespace(
        precip=weights.rain,
        residual=True,
        gusts=GustModel.load(BASE / "gusts.pt"),
        phase=Phase.load(BASE / "phase.npz"),
        snow=None,
        ground=None,
        water=None,
    )
    control, trial = [conditions(folder, k, release, grid) for k in ("r29", "trial")]
    cases = []
    with Watch() as pool:
        available = Future()
        available.set_result(None)
        busy = Future()
        for key in ("473545-13", "473674-36", "473605-60"):
            init, lead = map(int, key.split("-"))
            st, now, times, surface, raw, _ = environment.station_launch(
                folder, {"issue": init, "lead": lead, "key": key}
            )
            h = int(times[-1])
            core = grid.core(surface[-1], h, now + h)
            upper = grid.profile(raw[-1])
            core.setflags(write=False)
            upper.setflags(write=False)
            for obj in (control, trial):
                obj.start(now, st.surface[0], None)
                obj.wet_day_enabled = True
                obj.initial = core.copy()
            reference = None
            timings = []
            for tag in ["r29", "overlap", "busy", "off"] + [
                "r29",
                "overlap",
                "overlap",
                "r29",
            ] * repeats:
                obj = control if tag == "r29" else trial
                kwargs = (
                    {}
                    if tag in ("r29", "off")
                    else {"history": (pool, available if tag == "overlap" else busy)}
                )
                before = pool.count
                wall = time.perf_counter()
                cpu = time.process_time()
                result, layers = obj.apply(h, core, upper, **kwargs)
                delta = time.perf_counter() - wall
                consumed = time.process_time() - cpu
                if pool.count - before != (len(obj.blocks) if tag == "overlap" else 0):
                    raise RuntimeError("Wrong number of blocks")
                check = digest(obj, h, result, layers)
                if reference is None:
                    reference = check
                if check != reference:
                    raise RuntimeError(
                        f"Changed {key} {tag} {[k for k, v in check.items() if reference.get(k) != v]}"
                    )
                timings.append({"mode": tag, "wall": delta, "cpu": consumed})
            speed = {
                tag: float(
                    np.median([a["wall"] for a in timings[4:] if a["mode"] == tag])
                )
                for tag in ("r29", "overlap")
            }
            cases.append(
                {
                    "key": key,
                    "lead": h,
                    "digests": reference,
                    "timings": timings,
                    "medians": speed,
                    "blocks": len(control.blocks),
                }
            )
            LOG.info(
                "F%d %d cells, %d fields exact, median wall %s",
                h,
                len(core),
                len(reference),
                speed,
            )
    meta = {
        "files": PINS,
        "cases": cases,
        "rows": rows,
        "cols": cols,
        "platform": sys.platform,
        "rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "submitted": pool.count,
    }
    with out.open("x") as file:
        json.dump(meta, file, sort_keys=True, allow_nan=False)
    LOG.info("Receipt %s", sha(out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--cols", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    measure(args.folder, args.output, args.rows, args.cols, args.repeats)
