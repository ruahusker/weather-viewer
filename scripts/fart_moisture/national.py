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
from pipeline.plains.moisture_echo import (
    ADIABATIC,
    NO_TRANSPORT,
    NO_WATER,
    THRESHOLDS,
    Calibration,
    Driver,
)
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


class Reconstruction:
    """Complete stored 3 km weather from the same historical station launch.

    For initial noise transport before the first saved forecast use the
    corresponding 15 km profile wind. Both arms get the same random field.
    All evaluation hours carry the 3 km wind.
    """

    def __init__(self, folder: Path, stamp: str) -> None:
        from scripts.fart_moisture.native import HEIGHT, bounds, init_hour

        self.init = init_hour(stamp)
        self.first, self.last = bounds(stamp)
        file = folder / "weather.json"
        self.digest = sha(file)
        record = json.loads(file.read_bytes())
        if record["stamp"] != stamp or record["lead"] != [self.first, self.last]:
            raise ValueError("Wrong replay period")
        files = [
            "pressure.npy",
            *(f"rows-{j:04}.npy" for j in range(0, grid.HEIGHT, HEIGHT)),
        ]
        if any(sha(folder / k) != record["files"][k] for k in files):
            raise ValueError("Reconstructed weather changed")
        self.profiles = np.load(folder / files[0], mmap_mode="r")
        self.parts = [np.load(folder / k, mmap_mode="r") for k in files[1:]]

    def image(self, h: int) -> np.ndarray | None:
        if h < self.first:
            return None
        if h > self.last:
            raise ValueError("Outside reconstructed period")
        return np.concatenate(
            [part[h - self.first] for part in self.parts], axis=0, dtype=np.float32
        )

    def wind(
        self, h: int, driver: Driver, weather: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if weather is not None:
            return raster(weather[:, 14], 10.0), raster(weather[:, 15])
        # Use the nearest available above-ground steering level.
        x = self.profiles[h - 1]
        valid = (x[:, 0] > 700.0) & (x[:, 20] > x[:, 5])
        u, v = np.where(valid[:, None], x[:, 18:20], x[:, 23:25]).T
        result = []
        for field, fill in [(u, 10.0), (v, 0.0)]:
            a = np.zeros(driver.active.shape, np.float32)
            a[driver.active] = field
            b = cv2.remap(
                a,
                driver.sample.x,
                driver.sample.y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            result.append(np.where(grid.mask(), b / driver.sample.den, fill))
        return tuple(result)


def public_weather(reader, h: int, p: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Shared historical generator order and units, from the issued series."""

    def row(key: str) -> np.ndarray:
        return reader._row(key, h)

    humidity = np.where(
        (p[:, 0] > 700) & (up[:, 2, 4] > p[:, 5]), rh(up[:, 2, 0], up[:, 2, 1]), np.nan
    )
    return np.column_stack(
        (
            row("pop_1h") * 0.01,
            row("precip"),
            row("thunder_1h") * 0.01,
            p[:, 1:3] * 1.8 + 32.0,
            p[:, 3:5] * 1.150779448,
            up[:, 1, 0],
            up[:, 3, 0],
            np.hypot(*(up[:, 3, 2:4] - up[:, 1, 2:4]).T),
            humidity,
            row("omega_700mb"),
            row("echo_20dbz") * 0.01,
            row("echo_35dbz") * 0.01,
        )
    ).astype(np.float32, copy=False)


def issued(
    folder: Path,
    stamp: str,
    out: Path,
    fit: Path,
    config: Path,
    hours: list[int],
    *,
    reconstruction: bool = False,
    device: str = "cpu",
) -> None:
    configs, settings = configurations(config)
    methods = ["r27e", *configs]
    if min(hours) < 13 or max(hours) > 60:
        raise ValueError("Invalid late hour")
    if reconstruction:
        source = Reconstruction(folder / "recent" / stamp, stamp)
        if min(hours) < source.first or max(hours) > source.last:
            raise ValueError("No weather for this hour")
        reader = None
    else:
        source = Columns(folder / "issued", stamp)
        reader = source.reader
    modes = sorted({mode for mode, c in configs.values()})
    thermal = bool(set(modes).intersection(ADIABATIC))
    if thermal and set(modes) - set(ADIABATIC) - set(NO_WATER):
        raise ValueError("Use a separate integration for the two thermal schemes")
    domain = Driver(folder / "build" / "moisture.so", source.init, adiabatic=thermal)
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
    sharp.model.to(device=device, memory_format=torch.channels_last)
    out = out / stamp
    out.mkdir(exist_ok=True, parents=True)
    report = {
        "stamp": stamp,
        "source": source.digest if reconstruction else "issued",
        "device": device,
        "kernel": sha(folder / "build" / "moisture.so"),
        "methods": methods,
        "config": settings,
        "models": {k: sha(fit / f"{k}.npz") for k in modes},
        "records": [],
    }
    manifest = out / "selection.json"
    if manifest.is_file():
        prior = json.loads(manifest.read_bytes())
        if any(
            report[k] != prior[k]
            for k in (
                "methods",
                "stamp",
                "config",
                "models",
                "source",
                "device",
                "kernel",
            )
        ):
            raise ValueError("Pre-existing replay with different configuration")
    else:
        manifest.write_text(json.dumps(report, indent=2))
    issued_hours = [] if reconstruction else reader.hours.get("reflectivity", [])
    finish = max(hours)
    start = time.monotonic()
    for h in range(1, finish + 1):
        p = up = stored = None
        if reconstruction:
            stored = source.image(h)
            surface = source.profiles[h - 1, :, :6]
            t = time.monotonic()
            domain.step_centers(h, source.profiles[h - 1])
        else:
            p, up = source.profile(h)
            surface = p[domain.site]
            t = time.monotonic()
            domain.step(h, p, up)
        solve = time.monotonic() - t
        if h >= sharp.FIRST:
            if reconstruction:
                u7, v7 = source.wind(h, domain, stored)
            else:
                u7 = raster(up[:, 2, 2], 10.0)
                v7 = raster(up[:, 2, 3])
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

        fine = stored[:, :14] if reconstruction else public_weather(reader, h, p, up)
        del p, up, stored
        tick = time.monotonic()
        coarse = fine[domain.site]
        probs = {k: domain.evaluate(net, surface, coarse) for k, net in nets.items()}
        rec["probability_seconds"] = time.monotonic() - tick
        pop, r, th, temp, dew, u, v, a, b, shear, humidity, omega = (
            raster(x, f)
            for x, f in zip(
                fine[:, :12].T,
                (0.0, 0.0, 0.0, 55.0, 45.0, 0.0, 0.0, 8.0, -14.0, 20.0, 60.0, 0.0),
                strict=True,
            )
        )
        del fine, coarse, surface
        base = gen.smooth_prior_from_env(pop, r, th)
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
                device=device,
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
                actual = reader._row("reflectivity", h)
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
    p.add_argument("--reconstruction", action="store_true")
    p.add_argument("--device", choices=("mps", "cpu"), default="cpu")
    args = p.parse_args()
    if args.reconstruction and not args.hours:
        from scripts.fart_moisture.native import bounds

        start, stop = bounds(args.stamp)
        args.hours = list(range(start, stop + 1))
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    issued(
        args.folder,
        args.stamp,
        args.out,
        args.fit,
        args.config,
        args.hours or list(range(13, args.end + 1)),
        reconstruction=args.reconstruction,
        device=args.device,
    )
