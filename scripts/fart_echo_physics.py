"""Private matched-lead FART radar replay. No production writes or external guidance.

Run from an isolated national research directory with sharp_best.pt and the
observation archives. Each target is the same whole-hour scan at all five leads.
"""

from __future__ import annotations

import argparse
import logging
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import extended_grid as grid
from pipeline.plains import refl_gen as gen
from pipeline.plains import train_refl_gen as train
from pipeline.plains.columns import surface_anchor
from pipeline.plains.forecast import interpolate_profiles
from pipeline.plains.kinematics import KNOT, Geometry
from pipeline.plains.products import rh
from pipeline.plains.thermo import mixing

LOG = logging.getLogger(__name__)
LEADS = (13, 24, 36, 48, 60)
FEATURES = (
    "pop",
    "log_rain",
    "thunder",
    "temperature",
    "dewpoint",
    "wind",
    "t850",
    "t500",
    "shear",
    "depth_rh",
    "mid_rh",
    "lift",
    "flux",
    "lapse",
    "humid_lift",
    "humid_flux",
    "dry_depth",
)
LEVELS = (925, 850, 700, 500)


def blocks(field: np.ndarray) -> np.ndarray:
    """Keep whole, non-overlapping 33 km squares within 15–150 km of the site."""
    cube = field[9:119, 9:119].reshape(10, 11, 10, 11, -1).transpose(0, 2, 1, 3, 4)
    return cube[VALID].reshape(-1, 121, cube.shape[-1])


AXIS = np.arange(110) - 54.5
DISTANCE = 3 * np.hypot(AXIS[:, None], AXIS[None, :]).reshape(10, 11, 10, 11)
VALID = (DISTANCE.min((1, 3)) >= 15) & (DISTANCE.max((1, 3)) <= 150)


def scans(year: int) -> list[tuple]:
    """Select hours by calendar before examining reflectivity."""
    jobs = []
    for path in sorted(train.RADAR_DIR.glob(f"{year}*.npz")):
        day = int(path.stem.split("_")[0])
        if not 106 <= day % 10000 <= 1215:
            continue
        with np.load(path, allow_pickle=False) as z:
            selected = []
            for i, (valid, start, produced) in enumerate(z["times"]):
                hour = int(valid // 3600)
                if valid % 3600 or hour % 6 != (hour // 24) % 6:
                    continue
                if valid - 900 <= start <= produced <= valid:
                    selected.append((i, hour))
            if selected:
                dbz = z["dbz"]
                for i, hour in selected:
                    jobs.append(
                        (
                            day,
                            hour,
                            str(z["site"]),
                            *map(float, z["coords"]),
                            blocks(dbz[i, 8:136, 8:136])[..., 0],
                        )
                    )
    return jobs


@lru_cache(maxsize=12)
def tile(lon: float, lat: float) -> tuple:
    x, y = train._tile_lonlat(lon, lat)
    gx, gy = grid.transform().transform(x, y)
    row = ((grid.TOP - gy) // grid.SPACING).astype(int)
    col = ((gx - grid.LEFT) // grid.SPACING).astype(int)
    if not ((row >= 0) & (row < grid.HEIGHT) & (col >= 0) & (col < grid.WIDTH)).all():
        raise ValueError("Tile extends past available terrain")
    terrain = grid.terrain()[row, col]
    if not np.isfinite(terrain).all():
        raise ValueError("Missing elevation")
    geom = Geometry.from_centers(x, y, np.ones_like(x, dtype=bool))
    return train.xy(np.column_stack((x.ravel(), y.ravel()))), terrain.ravel(), geom


def diagnostics(
    geom: Geometry, ground: np.ndarray, air: np.ndarray, prev: np.ndarray
) -> tuple:
    """Pressure-integrated moisture convergence (mm/h) and above-ground predictors."""
    omega = geom.pressure_motion(ground, air, prev)
    pressure, temp, dew, _u, _v, _z = ground.T
    flux = np.zeros((len(ground), 2), np.float32)
    humidity = np.zeros(len(ground), np.float32)
    last_p = pressure
    last_rh = rh(temp, dew)
    ratio = mixing(dew + 273.15, pressure)
    last_f = ground[:, 3:5] * (ratio / (1 + ratio))[:, None]
    for i, level in enumerate(LEVELS[:3]):
        # Ignore buried layers and integrate from the actual ground.
        here = pressure > level
        dp = np.maximum(last_p - level, 0)
        a = np.where(here[:, None], air[:, i], ground[:, 1:])
        ratio = mixing(a[:, 1] + 273.15, level)
        f = a[:, 2:4] * (ratio / (1 + ratio))[:, None]
        humid = rh(a[:, 0], a[:, 1])
        flux += (last_f + f) * dp[:, None] * (0.5 * KNOT * 100 / 9.80665)
        humidity += (last_rh + humid) * dp * 0.5
        last_f = np.where(here[:, None], f, last_f)
        last_rh = np.where(here, humid, last_rh)
        last_p = np.minimum(last_p, level)
    east, north, known = geom._vector(flux[:, 0], flux[:, 1], 6.0)
    conv = -(geom._east(east) + geom._north(north) - geom.curvature * north) * 3600
    conv = np.where((pressure > 700) & known.ravel(), conv.ravel(), 0)
    lift = np.clip(np.nan_to_num(-omega), -1, 1)
    low = np.where(
        pressure > 700, humidity / np.maximum(pressure - 700, 0.01), rh(temp, dew)
    )
    rh7 = np.where(pressure > 700, last_rh, np.nan)
    mid = rh(air[:, 3, 0], air[:, 3, 1])
    base = np.where((pressure > 850)[:, None], air[:, 1], ground[:, 1:])
    lapse = (
        (base[:, 0] - air[:, 3, 0]) * 1000 / np.maximum(500, air[:, 3, 4] - base[:, 4])
    )
    shear = np.hypot(air[:, 3, 2] - base[:, 2], air[:, 3, 3] - base[:, 3])
    moist = np.clip((low - 60) / 30, 0, 1)
    physics = (
        low,
        mid,
        lift,
        conv,
        lapse,
        moist * np.maximum(lift, 0),
        moist * np.maximum(conv, 0),
        (temp - dew) * (1 - low / 100),
    )
    return rh7, omega, base[:, 0], shear, physics


def fields(
    job: tuple,
    lead: int,
    sf: np.ndarray,
    ua: np.ndarray,
    surface_xy: np.ndarray,
    upper_xy: np.ndarray,
) -> tuple:
    _, valid, _, lon, lat, _ = job
    xy, elev, geom = tile(lon, lat)
    weather = train._idw_tile(
        surface_xy, sf.transpose(1, 0, 2).reshape(len(surface_xy), -1), xy
    ).reshape(-1, 2, sf.shape[-1])
    upper = train._idw_tile(
        upper_xy, ua.reshape(len(upper_xy), -1), xy, k=6, radius_km=280.0
    ).reshape(-1, 2, 8, 5)
    w, a = weather[:, 1], upper[:, 1]
    ground = surface_anchor(w, elev, a)
    prev = surface_anchor(weather[:, 0], elev, upper[:, 0])[:, 0]
    rh7, omega, t85, shear, extra = diagnostics(geom, ground, a, prev)
    pop, thunder = w[:, 10], w[:, 13]
    rain = pop * w[:, 11]
    features = np.column_stack(
        (
            pop,
            np.log1p(rain * 100),
            thunder,
            w[:, :2],
            np.hypot(w[:, 2], w[:, 3]),
            t85,
            a[:, 3, 0],
            shear,
            *extra,
        )
    )
    features = blocks(features.reshape(128, 128, len(FEATURES))).mean(1)
    if not np.isfinite(features).all():
        raise ValueError("Invalid forecast")
    args = [
        v.reshape(128, 128)
        for v in (pop, rain, thunder, *w[:, :4].T, t85, a[:, 3, 0], shear)
    ]
    cond = gen.build_cond_channels(
        gen.smooth_prior_from_env(*args[:3]), *args, has_radar_prior=0.0
    )
    dt = train.instant(valid)
    scalar = gen.make_scalar_cond(lead, 0.0, dt.hour, dt.timetuple().tm_yday)
    noise = gen.correlated_noise_2d(np.random.default_rng(valid * 100 + lead), 128, 128)
    return features, cond, scalar, noise, rh7, omega


@torch.inference_mode()
def replay(year: int, output: Path, limit: int) -> None:
    """Freeze and store only matched patch diagnostics, echo grids and observations."""
    start = time.monotonic()
    jobs = scans(year)[: limit or None]
    history = train.History.load(jobs[0][1] - 60 - 72, jobs[-1][1])
    model = train.Forecaster([train.RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])
    sites = train.catalog()
    surface_xy = train.xy(train.coordinates(sites["surface"])[model.ids, :2])
    upper_xy = train.xy(train.coordinates(sites["balloons"])[:, :2])
    sharp = gen.ReflSharpNet()
    sharp.load_state_dict(
        torch.load("sharp_best.pt", map_location="cpu", weights_only=True)["model"]
    )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    sharp.eval().to(device=device, memory_format=torch.channels_last)
    LOG.info("%d targets, %d patches per scan", len(jobs), VALID.sum())
    output.mkdir(exist_ok=True, parents=True)
    for h in LEADS:
        dest = output / f"{year}-{h}.npz"
        if dest.exists():
            raise FileExistsError(dest)
        xs, forecasts = [], []
        for i in range(0, len(jobs), 12):
            batch = jobs[i : i + 12]
            window = history.inputs(np.array([j[1] - h for j in batch]))
            sf, anchors = model.predict(window, np.array([h - 1, h]))
            ua = interpolate_profiles(window, anchors)[:, h - 1 : h + 1]
            data = [
                fields(j, h, s, a, surface_xy, upper_xy)
                for j, s, a in zip(batch, sf, ua)
            ]
            x, cond, scalar, noise, humid, omega = (
                torch.from_numpy(np.stack(a)) for a in zip(*data)
            )
            support = gen.dry_envelope_mask(
                cond,
                rh700=humid.reshape(-1, 1, 128, 128),
                omega700=omega.reshape(-1, 1, 128, 128),
            )
            pred = sharp.sample(
                cond.to(device),
                scalar.to(device),
                z0=noise[:, None].to(device),
                support=support.to(device),
            )
            xs.extend(x.numpy())
            for dbz in gen.norm_to_dbz(pred[:, 0]):
                forecasts.append(blocks(gen.despeckle_output_dbz(dbz))[..., 0])
            if i % 300 == 0:
                LOG.info(
                    "F%02d %d/%d, %.1fs",
                    h,
                    i + len(batch),
                    len(jobs),
                    time.monotonic() - start,
                )
        with dest.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(
                stream,
                day=[j[0] for j in jobs],
                valid=[j[1] for j in jobs],
                site=[j[2] for j in jobs],
                obs=[j[-1] for j in jobs],
                x=xs,
                names=FEATURES,
                pred=np.asarray(forecasts, np.float16),
            )
        dest.with_suffix(".tmp").replace(dest)
        LOG.info("Saved %s after %.1fs", dest, time.monotonic() - start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, choices=(2025, 2026))
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    replay(args.year, args.output, args.limit)
