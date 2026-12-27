"""Offline national end-to-end replay of the published late-echo product.

Use the stored full-precision anchors and issue-specific pressure calibration.
Verify the rebuilt r27e maps against their actual grids where available.
Scalar weather channels are read at their public archive precision.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import extended_grid as grid
from pipeline.plains import refl_gen as gen
from pipeline.plains.moisture_echo import NO_TRANSPORT, THRESHOLDS, Calibration, Driver
from pipeline.plains.observations import instant
from pipeline.plains.products import rh
from scripts.fart_moisture.forecasts import SHARP, check, sha
from scripts.fart_moisture.issued import Columns
from scripts.fart_moisture.replay import configurations

LOG = logging.getLogger(__name__)


def raster(values: np.ndarray, fill: float = 0.0) -> np.ndarray:
    a = np.full(grid.mask().shape, fill, np.float32)
    a[grid.mask()] = np.nan_to_num(values, nan=fill)
    return a


def archive(dest: Path, **data: np.ndarray) -> None:
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **data)
    dest.with_suffix(".part").replace(dest)


def issued(
    folder: Path, stamp: str, out: Path, fit: Path, config: Path, hours: list[int]
) -> None:
    configs, settings = configurations(config)
    methods = ["r27e", *configs]
    if min(hours) < 13 or max(hours) > 60:
        raise ValueError("Invalid late hour")
    source = Columns(folder / "issued", stamp)
    reader = source.reader
    domain = Driver(folder / "build" / "moisture.so", source.init)
    modes = sorted({mode for mode, c in configs.values()})
    if set(modes).intersection(NO_TRANSPORT):
        raise ValueError("Use the untransported control in the local replay")
    nets = {}
    for mode in modes:
        net = fit / f"{mode}.npz"
        meta = json.loads(net.with_suffix(".json").read_bytes())
        if meta["sha256"] != sha(net) or meta["last_year"] > 2024:
            raise ValueError("Mismatched learned model")
        nets[mode] = Calibration.load(net, mode)
    sharp = gen.ReflGenCompanion(SHARP, check(SHARP), {}, seed=source.init)
    sharp.model.to(memory_format=torch.channels_last)
    out = out / stamp
    out.mkdir(exist_ok=True, parents=True)
    report = {
        "stamp": stamp,
        "methods": methods,
        "config": settings,
        "models": {k: sha(fit / f"{k}.npz") for k in modes},
        "records": [],
    }
    manifest = out / "selection.json"
    if manifest.is_file():
        prior = json.loads(manifest.read_bytes())
        if any(report[k] != prior[k] for k in ("methods", "stamp", "config", "models")):
            raise ValueError("Pre-existing replay with different configuration")
    else:
        manifest.write_text(json.dumps(report, indent=2))
    issued_hours = reader.hours.get("reflectivity", [])
    finish = max(hours)
    start = time.monotonic()
    for h in range(1, finish + 1):
        p, up = source.profile(h)
        t = time.monotonic()
        domain.step(h, p, up)
        solve = time.monotonic() - t
        if h >= sharp.FIRST:
            u7 = raster(up[:, 2, 2], 10.0)
            v7 = raster(up[:, 2, 3], 0.0)
            noise = sharp.noise.step(
                np.clip(u7 * (1.852 / 3), -12, 12),
                np.clip(-v7 * (1.852 / 3), -12, 12),
                rho=sharp.rho,
            )
            del u7, v7
        dest = out / f"f{h:02d}.npz"
        if h not in hours or dest.exists():
            if h % 6 == 0:
                LOG.info(
                    "%s budget through F%02d in %.1fs",
                    stamp,
                    h,
                    time.monotonic() - start,
                )
            del p, up
            continue
        rec = {
            "hour": h,
            "physics_seconds": solve,
            "valid": source.init + h,
            "residual": domain.sequence.budgets[-1].relative,
            "methods": {},
        }

        def row(name: str, lead: int = h) -> np.ndarray:
            return reader._row(name, lead)

        weather = np.zeros((len(p), 14), np.float32)
        weather[:, :2] = p[:, 1:3] * 1.8 + 32.0
        weather[:, 2:4] = p[:, 3:5] * 1.150779448
        weather[:, 10] = row("pop_1h") * 0.01
        weather[:, 13] = row("thunder_1h") * 0.01
        rate = row("precip")
        echo = np.column_stack([row("echo_20dbz"), row("echo_35dbz")]) * 0.01
        omega = row("omega_700mb")
        humidity = np.where(p[:, 0] > 700, rh(up[:, 2, 0], up[:, 2, 1]), np.nan)
        tick = time.monotonic()
        probs = {
            k: domain.probability(net, p, weather, rate, humidity, omega, echo)
            for k, net in nets.items()
        }
        rec["probability_seconds"] = time.monotonic() - tick
        pop, r, th = (raster(x) for x in (weather[:, 10], rate, weather[:, 13]))
        base = gen.smooth_prior_from_env(pop, r, th)
        temp = raster(weather[:, 0], 55.0)
        dew = raster(weather[:, 1], 45.0)
        u, v = raster(weather[:, 2]), raster(weather[:, 3])
        a, b = raster(up[:, 1, 0], 8.0), raster(up[:, 3, 0], -14.0)
        shear = raster(np.hypot(*(up[:, 3, 2:4] - up[:, 1, 2:4]).T), 20.0)
        del up, p, weather, rate, echo
        humidity = raster(humidity, 60.0)
        omega = raster(omega)
        dt = instant(source.init + h)
        scalar = gen.make_scalar_cond(h, 0.0, dt.hour, dt.timetuple().tm_yday)
        arrays = {}
        for method in methods:
            t = time.monotonic()
            if method == "r27e":
                prior, pp, rr = base, pop, r
            else:
                mode, c = configs[method]
                values = domain.sample.interpolate(probs[mode])
                prior, pp, rr = c.change(h, base, pop, r, values, th)
                del values
            cond = gen.build_cond_channels(
                prior, pp, rr, th, temp, dew, u, v, a, b, shear, has_radar_prior=0.0
            )
            elapsed = time.monotonic() - t
            dbz, stats = gen.run_conus_tiles(
                sharp.model,
                cond,
                scalar,
                noise,
                stride=sharp.stride,
                batch_size=sharp.batch_size,
                device="cpu",
                rh700=humidity,
                omega700=omega,
            )
            del cond, prior, pp, rr
            screen = gen.despeckle_output_dbz(dbz, min_area=12, keep_peak_dbz=22.0)[
                grid.mask()
            ]
            result = {
                "total_seconds": time.monotonic() - t,
                "condition_seconds": elapsed,
                "tiles": stats.active_tiles,
                "peak": float(screen.max()),
                "coverage": [int((screen >= k).sum()) for k in THRESHOLDS],
            }
            if method == "r27e" and h in issued_hours:
                actual = row("reflectivity")
                delta = np.maximum(screen, 0.0) - np.maximum(actual, 0.0)
                result.update(
                    mean_absolute_dbz=float(np.abs(delta).mean()),
                    disagree=[
                        float(np.mean((actual >= k) != (screen >= k)))
                        for k in THRESHOLDS
                    ],
                    actual=[int((actual >= k).sum()) for k in THRESHOLDS],
                )
                arrays["published"] = np.rint(actual * 100).astype("i2")
            arrays[method] = np.rint(screen * 100).astype("i2")
            rec["methods"][method] = result
            del dbz, screen
        rec["computed_at"] = datetime.now(UTC).isoformat()
        arrays.update(
            {f"probability_{k}": x.astype(np.float16) for k, x in probs.items()}
        )
        archive(dest, meta=json.dumps(rec, allow_nan=False), **arrays)
        LOG.info(
            "%s F%02d after %.2fs physics %.2fs 20dBZ cells %s, disagreement %s",
            stamp,
            h,
            time.monotonic() - start,
            solve,
            [v["coverage"][1] for v in rec["methods"].values()],
            rec["methods"]["r27e"].get("disagree"),
        )
        del arrays, temp, dew, u, v, a, b, shear, humidity, omega, pop, r, th, base
    for h in sorted(hours):
        with np.load(out / f"f{h:02d}.npz") as z:
            report["records"].append(json.loads(str(z["meta"])))
    (out / "complete.json").write_text(json.dumps(report, indent=1, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("stamp")
    p.add_argument("out", type=Path)
    p.add_argument("fit", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("--hours", type=int, nargs="+")
    p.add_argument("--end", type=int, default=60)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    issued(
        args.folder,
        args.stamp,
        args.out,
        args.fit,
        args.config,
        args.hours or list(range(13, args.end + 1)),
    )
