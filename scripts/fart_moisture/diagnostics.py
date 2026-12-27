"""Run the transported and stationary-column calculations on matching histories."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import moisture_area
from pipeline.plains.moisture import Domain, Kernel, Options, Sequence
from scripts.fart_moisture.bridge import bridging
from scripts.fart_moisture.environment import (
    GRID_VERSION,
    STRIDE,
    TILE,
    WIDTH,
    axes,
    environment_file,
    geometry,
    inside,
    work,
)

LOG = logging.getLogger(__name__)
VERSION = 1
SIZE = TILE // STRIDE
PAD = (WIDTH - SIZE) // 2
AREA = np.s_[PAD:-PAD, PAD:-PAD]
SUBSET = np.s_[TILE // 2 % STRIDE :: STRIDE, TILE // 2 % STRIDE :: STRIDE]


def diagnostic_file(root: Path, name: str, job: dict) -> Path:
    return (
        root
        / ("water-joined" if bridging(job) else "water")
        / name
        / f"{job['key']}.npz"
    )


def area_file(root: Path, name: str, job: dict) -> Path:
    return root / "neighborhood" / name / f"{job['key']}.npz"


def thermal_file(root: Path, name: str, job: dict) -> Path:
    return root / "adiabatic" / name / f"{job['key']}.npz"


def simulate(
    domain: Domain,
    hours: np.ndarray,
    levels: np.ndarray,
    area: bool = False,
    thermal: bool = False,
) -> dict:
    frames = [domain.prepare(a, int(h)) for h, a in zip(hours, levels, strict=True)]
    report = {}
    budget = []
    arms = (
        [("thermal", Options(adiabatic=True))]
        if thermal
        else [
            ("transport", Options()),
            ("column", Options(transport=False)),
        ]
    )
    for key, options in arms:
        seq = Sequence(domain, int(hours[0]), frames[0], options)
        for i in range(1, len(hours)):
            item = seq.chunk(int(hours[i]), frames[i])
        state = seq.readout(item)
        values = state[AREA].astype(np.float16)
        if area or thermal:
            fields = moisture_area.diagnose(
                levels[-1], domain.metric, domain.mask, state
            )
            report[f"{key}_area"] = fields[AREA].astype(np.float16)
        if not np.isfinite(values).all():
            raise ValueError("Invalid packed weather diagnostics")
        report[key] = values
        budget.extend(seq.budgets)
    report["max_error"] = max(abs(b.relative) for b in budget)
    report["max_cfl"] = max(b.courant for b in budget)
    report["minimum"] = min(b.minimum for b in budget)
    return report


def process(
    root: Path,
    years: list[int],
    group: str,
    shard: int,
    shards: int,
    library: Path,
    limit: int,
    bridge_only: bool = False,
    area: bool = False,
    thermal: bool = False,
) -> None:
    kernel = Kernel(library)
    path = thermal_file if thermal else (area_file if area else diagnostic_file)
    start = time.monotonic()
    count = 0
    for i, (name, items) in enumerate(work(root, years, group).items()):
        if i % shards != shard:
            continue
        todo = [
            j
            for j, _ in items
            if (not bridge_only or bridging(j)) and not path(root, name, j).is_file()
        ]
        if not todo:
            continue
        domain = None
        if shutil.disk_usage(root).free < 12 * 1024**3:
            raise OSError("Preserve Mac working space")
        for n, job in enumerate(todo):
            where = environment_file(root, name, job)
            with np.load(where, allow_pickle=False) as f:
                times = f["times"]
                if (
                    int(f["grid_version"]) != GRID_VERSION
                    or int(f["init"]) != job["issue"]
                    or int(times[-1]) != job["lead"]
                ):
                    raise ValueError("Mismatched case")
                if domain is None:
                    at = f["at"]
                    coords = axes(at, WIDTH, STRIDE)
                    domain = Domain(kernel, geometry(coords, inside(coords)))
                if not np.array_equal(at, f["at"]):
                    raise ValueError("Changing site geometry")
                if not np.array_equal(
                    np.isfinite(f["fine"][SUBSET][..., 0]), domain.mask[AREA]
                ):
                    raise ValueError("Misaligned forecast grids")
                raw = f["levels"].astype(np.float32)
                raw[..., 0] += 925.0
                results = simulate(domain, times, raw, area, thermal)
            if thermal:
                results["names"] = moisture_area.FIELDS
                with np.load(diagnostic_file(root, name, job)) as prev:
                    # Even with potential temperature carried through the
                    # column the forcing and environmental control must agree.
                    if not np.array_equal(
                        results["thermal"][..., 11:18], prev["transport"][..., 11:18]
                    ):
                        raise ValueError("Changed thermal control")
            if area:
                with np.load(diagnostic_file(root, name, job)) as prev:
                    for mode in ("transport", "column"):
                        if not np.array_equal(results.pop(mode), prev[mode]):
                            raise ValueError(
                                "Neighborhood solve differs from the original integration"
                            )
                results["names"] = moisture_area.FIELDS
            dest = path(root, name, job)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.with_suffix(".part").open("wb") as output:
                np.savez(
                    output,
                    version=VERSION,
                    at=at,
                    issue=job["issue"],
                    lead=job["lead"],
                    **results,
                )
            dest.with_suffix(".part").replace(dest)
            count += 1
            if count <= 2 or count % 50 == 0 or n + 1 == len(todo):
                LOG.info(
                    "%s %s %d/%d %d done, %.3fs each, max residual %.2g CFL %.3f",
                    name,
                    job["key"],
                    n + 1,
                    len(todo),
                    count,
                    (time.monotonic() - start) / count,
                    results["max_error"],
                    results["max_cfl"],
                )
            if limit and count >= limit:
                return


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", nargs="+", type=int, required=True)
    p.add_argument("--group", choices=["main", "replication"], default="main")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--library", type=Path, default=Path("results/build/moisture.so"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--bridge-only", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--area-only", action="store_true")
    group.add_argument("--thermal-only", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    if not 0 <= a.shard < a.shards:
        p.error("Invalid shard")
    process(
        a.root,
        a.years,
        a.group,
        a.shard,
        a.shards,
        a.library,
        a.limit,
        a.bridge_only,
        a.area_only,
        a.thermal_only,
    )


if __name__ == "__main__":
    main()
