"""Private national replay of the frozen spatial echo method on issued FART fields.

The same model produces one set of spatial probabilities across all 3 km
tiles. The private outputs are separate from the hourly operational forecast,
including when the same issue also belongs to the earlier live comparison.
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import extended_grid as grid
from pipeline.plains import refl_gen as gen
from pipeline.plains.moisture import native_columns
from pipeline.plains.moisture_echo import Interpolation
from pipeline.plains.observations import instant
from scripts.fart_moisture import distribution, environment, spatial_fit, spatial_score
from scripts.fart_moisture import spatial_air as air
from scripts.fart_moisture.forecasts import SHARP, check, sha
from scripts.fart_moisture.issued import Columns
from scripts.fart_moisture.national import archive, public_weather, raster
from scripts.fart_moisture.sequence_report import SEAL
from scripts.fart_moisture.sequence_run import FAST, write

LOG = logging.getLogger(__name__)
HERE = Path(__file__)
LOCK = HERE.resolve().parents[2] / "docs/fart-sequence-lock-20261227.json"
SITE = np.s_[2::5, 2::5]
DEFAULTS = (0.0, 0.0, 0.0, 55.0, 45.0, 0.0, 0.0, 8.0, -14.0, 20.0, 60.0, 0.0)
LIMITS = (5.0, 20.0, 35.0, 45.0)


def packed(raw: np.ndarray) -> np.ndarray:
    """Match the pressure anomaly and storage used in the radar tile studies."""
    result = raw.copy()
    result[..., 0] -= 925.0
    result = result.astype("f2").astype("f")
    result[..., 0] += 925.0
    return result


def inputs(
    g,
    longitude: np.ndarray,
    history: tuple[np.ndarray, ...],
    fine: np.ndarray,
    valid: int,
    lead: int,
) -> tuple:
    """One national forecast tensor with the same 13-cell outer halo as training."""
    old, prior, present = history
    if g.mask.shape != longitude.shape or fine.shape != (*g.mask.shape, 14):
        raise ValueError("Different activation grid")
    profile, paths = air.fields(g, old, prior, present)
    use = air.state(prior, 2, g.mask)[1] & air.state(present, 2, g.mask)[1]
    point = air.point(fine, longitude, valid, lead, use)
    p = air.CONTEXT
    profile = np.pad(profile, ((p, p), (p, p), (0, 0)))
    return tuple(
        spatial_fit.tensor(a[None].astype("f2"), "cpu") for a in (profile, point, paths)
    )


class Field:
    """Hold only the four most recent 15 km pressure states from one issue."""

    def __init__(
        self, folder: Path, init: int, mode: str = "field_path", count: int = 3
    ) -> None:
        if (
            sha(LOCK) != SEAL
            or mode not in ("field_path", "field")
            or not 1 <= count <= 3
        ):
            raise ValueError("Invalid private test")
        spec = json.loads(LOCK.read_bytes())
        self.init = init
        self.history = deque(maxlen=4)
        self.last = 9
        self.recipe = distribution.Synthesis(**spec["synthesis"])
        nets, self.fits = spatial_score.load(folder / "context", mode, "cpu")
        if len(nets) != 3 or any(
            spec["fits"].get(k) != v for k, v in self.fits.items()
        ):
            raise ValueError("Unfrozen weights")
        self.nets = nets[:count]
        self.mask = grid.mask()
        self.site = grid.indices()[SITE][self.mask[SITE]]
        self.lon = grid.grid()[0][SITE].astype("f")
        self.geo = environment.geometry(
            np.meshgrid(
                np.arange(2, self.mask.shape[0], 5),
                np.arange(2, self.mask.shape[1], 5),
                indexing="ij",
            ),
            self.mask[SITE],
        )
        self.sample = Interpolation(self.geo.mask, self.mask.shape, 2)

    def step(self, h: int, p: np.ndarray, up: np.ndarray) -> None:
        if (
            h != self.last + 1
            or not 10 <= h <= 60
            or len(p) != self.mask.sum()
            or len(up) != len(p)
        ):
            raise ValueError("Incomplete or nonconsecutive forecast")
        a = np.zeros((*self.geo.mask.shape, 31), "f")
        a[self.geo.mask] = packed(native_columns(p[self.site], up[self.site]))
        self.history.append(a)
        self.last = h

    @torch.inference_mode()
    def forecast(self, h: int, fine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if h != self.last or h < 13 or len(self.history) != 4:
            raise ValueError("Missing forecast history")
        weather = np.full((*self.geo.mask.shape, 14), np.nan, "f")
        weather[self.geo.mask] = fine[self.site].astype("f2").astype("f")
        args = inputs(
            self.geo,
            self.lon,
            tuple(self.history[i] for i in [0, 2, 3]),
            weather,
            self.init + h,
            h,
        )
        part = spatial_score.probability(self.nets, args)[0]
        if (
            part.shape != (*self.geo.mask.shape, 8)
            or not np.isfinite(part).all()
            or part.min() < 0
            or part.max() > 1
            or np.any(part[..., 4:] < part[..., :4])
        ):
            raise ValueError("Invalid probabilities")
        part[~self.geo.mask] = 0.0
        area = self.sample.interpolate(part)
        any_echo = self.sample.interpolate(np.roll(part, 4, axis=-1))
        prediction = np.concatenate((area, any_echo), axis=-1)
        np.clip(prediction, 0, 1, out=prediction)
        return part, prediction


def coverage(x: np.ndarray) -> list[int]:
    return [int((x >= v).sum()) for v in LIMITS]


def strength(
    sharp: gen.ReflGenCompanion,
    valid: int,
    h: int,
    fine: np.ndarray,
    noise: np.ndarray,
    forecast: np.ndarray | None,
) -> tuple[np.ndarray, dict]:
    start = time.process_time()
    pop, rate, th, t, d, u, v, a, b, shear, rh, omega = (
        raster(row, default)
        for row, default in zip(fine[:, :12].T, DEFAULTS, strict=True)
    )
    dt = instant(valid)
    auxiliary = gen.make_scalar_cond(h, 0.0, dt.hour, dt.timetuple().tm_yday)
    prior = gen.smooth_prior_from_env(pop, rate, th)
    if forecast is not None:
        prior, pop, rate = FAST.change(h, prior, pop, rate, forecast, th)
    cond = gen.build_cond_channels(
        prior, pop, rate, th, t, d, u, v, a, b, shear, has_radar_prior=0.0
    )
    del pop, rate, prior, th, t, d, u, v, a, b, shear
    condition = time.process_time() - start
    dbz, stats = gen.run_conus_tiles(
        sharp.model,
        cond,
        auxiliary,
        noise,
        stride=sharp.stride,
        batch_size=sharp.batch_size,
        device="cpu",
        rh700=rh,
        omega700=omega,
    )
    screen = gen.despeckle_output_dbz(dbz)
    return screen, {
        "cpu": time.process_time() - start,
        "conditioning": condition,
        "tiles": int(stats.active_tiles),
        "coverage": coverage(screen[grid.mask()]),
    }


def realize(
    recipe: distribution.Synthesis,
    noise: np.ndarray,
    prior: np.ndarray,
    wx: np.ndarray,
    predicted: np.ndarray,
    support: np.ndarray,
) -> np.ndarray:
    state = distribution.Structure.prepare(support, noise, prior, wx)
    return recipe.predict(state, predicted)


def run(
    folder: Path,
    stamp: str,
    base: Path,
    hours: list[int],
    mode: str,
    count: int,
    control: bool,
) -> None:
    if min(hours) < 13 or max(hours) > 60 or len(set(hours)) != len(hours):
        raise ValueError("Expected F13–60")
    start = time.monotonic()
    target = base / stamp
    target.mkdir(exist_ok=True, parents=True)
    src = Columns(folder / "issued", stamp)
    sharp = gen.ReflGenCompanion(SHARP, check(SHARP), {}, seed=src.init)
    sharp.model.to(memory_format=torch.channels_last)
    field = Field(folder, src.init, mode, count)
    meta = {
        "stamp": stamp,
        "mode": mode,
        "count": count,
        "code": sha(HERE),
        "lock": SEAL,
        "baseline": control,
        "fits": field.fits,
        "device": "cpu",
    }
    spec = target / "selection.json"
    if spec.exists() and json.loads(spec.read_bytes()) != meta:
        raise ValueError("A different experiment already used this folder")
    if not spec.exists():
        write(spec, meta)
    for h in range(sharp.FIRST, max(hours) + 1):
        dest = target / f"f{h:02d}.npz"
        p, up = src.profile(h)
        now = time.process_time()
        noise = sharp.noise.step(
            np.clip(raster(up[:, 2, 2], 10.0) * (1.852 / 3.0), -12, 12),
            np.clip(-raster(up[:, 2, 3]) * (1.852 / 3.0), -12, 12),
            rho=sharp.rho,
        )
        setup = time.process_time()
        if h >= 10:
            field.step(h, p, up)
        capture = time.process_time()
        if h not in hours or dest.exists():
            del p, up
            continue
        info = {
            "issue": src.init,
            "valid": src.init + h,
            "lead": h,
            "capture": capture - setup,
            "noise": setup - now,
        }
        fine = public_weather(src.reader, h, p, up)
        del p, up
        actual = src.reader._row("reflectivity", h)
        info["published"] = coverage(actual)
        result = {"published": np.rint(actual * 100).astype("i2")}
        if control:
            original, info["baseline"] = strength(
                sharp, src.init + h, h, fine, noise, None
            )
            a = original[field.mask]
            info["baseline"]["differ"] = [
                float(((a >= v) != (actual >= v)).mean()) for v in LIMITS
            ]
            result["baseline"] = np.rint(a * 100).astype("i2")
            del original, a
        last = time.process_time()
        coarse, predicted = field.forecast(h, fine)
        info["field"] = time.process_time() - last
        result["probability"] = coarse.astype("f2")
        prior, info["sharp"] = strength(sharp, src.init + h, h, fine, noise, predicted)
        last = time.process_time()
        wx = np.empty((*field.mask.shape, 5), "f")
        wx[:] = [0.0, 0.0, 0.0, 60.0, 0.0]
        wx[field.mask] = fine[:, [0, 1, 2, 10, 11]]
        del fine
        y = realize(field.recipe, noise, prior, wx, predicted, field.mask)[field.mask]
        info["synthesis"] = time.process_time() - last
        if (
            not np.isfinite(y).all()
            or y.max() > gen.MAX_DBZ
            or ((y < 5) & (y != gen.CLEAR_DBZ)).any()
        ):
            raise ValueError("Out of range reflectivity")
        info["high_water_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        info["candidate"] = coverage(y)
        info["completed"] = datetime.now(UTC).isoformat()
        result.update(
            sharp=np.rint(prior[field.mask] * 100).astype("i2"),
            candidate=np.rint(y * 100).astype("i2"),
        )
        del predicted, prior, wx
        archive(dest, meta=json.dumps(info, allow_nan=False), **result)
        LOG.info("%s F%02d at %.2fs %s", stamp, h, time.monotonic() - start, info)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("stamp")
    p.add_argument("--leads", nargs="+", type=int, required=True)
    p.add_argument("--mode", choices=["field", "field_path"], default="field_path")
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--control", action="store_true")
    opt = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    run(opt.folder, opt.stamp, opt.output, opt.leads, opt.mode, opt.count, opt.control)
