"""Private end-to-end national replay for the new rolling precipitation chance.

This uses the cached surface and balloon window, the same core, terrain,
ground-to-aloft features, hourly and daily precipitation models, packing
and renderer. It omits live refresh, sensor updates and other map families.
A separate check exercises the measured public bounds. No output is sent to
the hourly service and these replays never enter accuracy statistics.
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import shutil
import time
from collections import deque
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from PIL import Image

from pipeline.plains import (
    companions,
    conditions,
    daily,
    grids,
    live,
    products,
    publish,
    wet_day,
    wet_release,
)
from pipeline.plains.coverage import EXTENDED
from pipeline.plains.forecast import constrain, interpolate_profiles
from pipeline.plains.interpolation import Analysis
from pipeline.plains.observations import hour
from pipeline.plains.release import Release
from pipeline.plains.render import Maps
from scripts.fart_moisture.forecasts import BASE, sha

LOG = logging.getLogger(__name__)
FIELD = wet_day.PRODUCT


def memory() -> int:
    """Linux resident high water in MiB."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def require_room(scratch: Path) -> None:
    info = {
        k: int(v.split()[0])
        for k, v in (
            line.split(":", 1)
            for line in Path("/proc/meminfo").read_text().splitlines()
        )
    }
    if (
        info["MemAvailable"] < 5 * 1024**2
        or shutil.disk_usage(scratch).free < 48 * 1024**3
    ):
        raise OSError("Leave room for public forecasts")


def join_rate(h: int, fields: dict, old: deque, new: np.ndarray) -> None:
    """Check each contained period after applying the viewer's actual packing."""
    if len(old) != 19 or not np.isfinite(new).all() or new.min() < 0 or new.max() > 100:
        raise ValueError(f"Incomplete probability F{h:02}")
    codes = grids.pack(FIELD, new)
    for value in (
        *old,
        grids.pack("liquid_ge05", fields["liquid_ge05"]),
        grids.pack("liquid_ge1", fields["liquid_ge1"]),
    ):
        if np.any(value > codes):
            raise ValueError(f"Non-nested wet day at F{h:02}")


def replay(folder: Path, stamp: str, last: int = 60) -> dict:
    if not EXTENDED or not 1 <= last <= 60 or len(stamp) != 10:
        raise ValueError("Requires national FART")
    start = time.monotonic()
    instant = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    now = hour(instant)
    require_room(folder)
    cfg = companions.configured("wet_day", BASE, now)
    if cfg is None:
        raise ValueError("An explicitly verified precipitation release is required")
    opts = []
    for name in ("core12_v5", "qpf_fast", "residual_fast", "terrain_v2b"):
        item = companions.configured(name, BASE, now)
        if item is None:
            raise ValueError(f"Missing companion {name}")
        opts.append(item)
    history = wet_release.open_history(
        cfg[0], folder, json.loads((BASE / "manifest.json").read_bytes()), *opts
    )
    release = Release.load(BASE)
    window, stats = live.collect(now, refresh=False)
    LOG.info(
        "Cached observations %s",
        {k: v for k, v in stats.items() if isinstance(v, (int, float))},
    )
    initial, anchors = release.forecaster.predict(window)
    model = conditions.CoreEnsembleCompanion(*opts[0])
    initial, anchors, _ = model.blend(window, initial, anchors, now, refresh=False)
    del model
    surface = initial[0]
    profiles = interpolate_profiles(window, anchors)[0]
    analysis = Analysis(release.forecaster.ids, softness=release.manifest["softness"])
    terrain = conditions.TerrainPhysicsV2bCompanion(
        *opts[3], analysis.layout.points, release.forecaster.ids
    )
    qpf = conditions.QPFFastCompanion(*opts[1])
    residual = conditions.SurfaceResponseFastCompanion(*opts[2])
    # Keep the exact hourly moisture path without retaining unused sensor arrays.
    forecast = conditions.Conditions(
        replace(release, phase=None, gusts=None),
        analysis.layout.points,
        publish.local_cells(),
        analysis.elev,
        qpf=qpf,
        residual=residual,
    )
    forecast.wet_day_enabled = True
    forecast.start(now, window.surface[0], None)
    heavy = daily.Rolling(release.daily, scratch=folder)
    writer = grids.Writer(folder / "grids" / stamp, horizon=84)
    maps = Maps(folder / "rendered" / stamp, writer)
    logged = []
    hours = deque(maxlen=6)
    six = deque(maxlen=19)
    work = render = joint = 0.0
    count = 0
    parity = 0
    method = qpf.distribution

    def checked(x: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nonlocal joint, parity
        begin = time.process_time()
        amounts, extra = method(x, prior)
        joint += time.process_time() - begin
        if parity < 1 or parity % 11 == 0:
            np.testing.assert_array_equal(qpf.predict(x, prior), amounts)
        parity += 1
        return amounts, extra

    qpf.distribution = checked
    for h in range(last + 1):
        require_room(folder)
        interpolated = analysis.surface(
            surface[h : h + 1], np.array([now + h]), release.terrain
        )[0]
        core = release.calibration.apply(
            constrain(interpolated), h, now + h, analysis.layout
        )
        del interpolated
        if h:
            core = terrain.apply(core, now + h)
        layer = profiles[h]
        upper = (analysis.aloft @ layer.reshape(len(layer), -1)).reshape(-1, 8, 5)
        fields = heavy.append(h, core, upper, analysis.elev) if h else {}
        weather, _ = forecast.apply(h, core, upper)
        del core, upper
        if not h:
            LOG.info("%s cells. F00 %s MiB", writer.cells, memory())
            continue
        hours.append(weather[:, 10].copy())
        if h >= 6:
            fields["pop_6h"] = 100 * products.union_probability(
                weather[:, 17], np.stack(hours)
            )
            six.append(grids.pack("pop_6h", fields["pop_6h"]))
        t = time.process_time()
        output = history.append(
            h, weather[:, 10], forecast.wet_input(h, weather), fields
        )
        work += time.process_time() - t
        if output is not None:
            join_rate(h, fields, six, output)
            t = time.process_time()
            maps.render(h, products.Hour({FIELD: output}, {}))
            render += time.process_time() - t
            count += len(output)
            logged.append([h, *map(float, np.percentile(output, [0, 10, 50, 90, 100]))])
        del fields, weather, output
        if h in (1, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60):
            LOG.info(
                "F%02d elapsed %.1fs wet %.2fs render %.2fs peak %s MiB",
                h,
                time.monotonic() - start,
                work,
                render,
                memory(),
            )
    writer.finish()
    hours_out = list(range(24, last + 1))
    reader = grids.Reader(folder / "grids", stamp)
    if reader.hours.get(FIELD, []) != hours_out:
        raise ValueError("Unexpected daily forecast hours")
    if hours_out:
        reader.storage.verify(FIELD, hours_out)
    checks = []
    for h in hours_out:
        file = maps.folder / FIELD / f"f{h:02}.webp"
        with Image.open(file) as frame:
            frame.load()
            if frame.getbbox() is None:
                raise ValueError("Invisible precipitation map")
        item = reader.point(FIELD, h, 39.0997, -94.5786)
        if not item or item["period_hours"] != 24 or not 0 <= item["value"] <= 100:
            raise ValueError(f"Invalid point content {item}")
        checks.append([h, sha(file), item["value"]])
    return {
        "stamp": stamp,
        "first": 24,
        "last": last,
        "forecast_cells": writer.cells,
        "values": count,
        "release": cfg[1]["version"],
        "conditions": sha(Path(conditions.__file__)),
        "qpf_blocks": parity,
        "exact_qpf_checks": (parity + 10) // 11,
        "seconds_joint_qpf": joint,
        "seconds_extra_work": work,
        "seconds_new_render": render,
        "seconds_elapsed": time.monotonic() - start,
        "peak_mib": memory(),
        "summary": logged,
        "maps": checks,
        "bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stamp")
    parser.add_argument("output", type=Path)
    parser.add_argument("--last", type=int, default=60)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.output.exists() or not args.output.resolve().is_relative_to(
        publish.BASE.parent / "performance"
    ):
        raise ValueError("Use a new private research folder")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as d:
        workdir = Path(d)
        report = replay(workdir, args.stamp, args.last)
        (workdir / "replay.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        workdir.rename(args.output)
    LOG.info("Private maps at %s", args.output)
