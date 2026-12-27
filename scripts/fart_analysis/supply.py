"""Physical rain predictors for measured-atmosphere FART columns.

Estimate the water an ascending parcel can supply, and the capacity of drier
air beneath the source to evaporate it. These are predictors. No observed
future rain or other forecasts enter the calculation. Winds are earth-relative.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from pipeline.plains.kinematics import KNOT, Geometry
from pipeline.plains.thermo import mixing
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime.archive import files
from scripts.fart_moisture import lift, spatial_fit, spatial_tiles
from scripts.fart_moisture import spatial_air as air
from scripts.fart_moisture.following_inputs import center

LOG = logging.getLogger(__name__)
P = np.array(air.LEVELS, "f")
T = np.array(air.THERMAL, "f")
EDGES = np.r_[0.5 * (P[:-1] + P[1:]), 350].astype("f")
# 13 cells of halo in the training matrices. Retain six for the network.
MARGIN = 6
TRIM = air.CONTEXT - MARGIN
INSET = slice(TRIM, -TRIM)
# The operational crop requires the same halo. No statistics across a tile.
BASE = tuple(range(13)) + tuple(
    13 + j * 12 + i for j in range(5) for i in (0, 1, 2, 3, 4, 6, 7)
)
EXTRA = (
    "transport",
    "terrain_lift",
    "convergence",
    "source",
    "delivered",
    "dry_capacity",
    "precipitable",
    "shear",
    "condensation_height",
    "ice_fraction",
    "slope_air",
    "saturation",
)
LAYERS = ("saturation", "vapor", "lift", "loss", "source", "mixed")
COUNT = len(EXTRA) + len(P) * len(LAYERS)


def derivatives(x: np.ndarray, g: Geometry) -> tuple[np.ndarray, np.ndarray]:
    """Earth-relative horizontal gradients for batch, y, x and layer arrays."""
    col = np.gradient(x, axis=2)
    row = np.gradient(x, axis=1)
    return (
        col * g.col_east[..., None] + row * g.row_east[..., None],
        col * g.col_north[..., None] + row * g.row_north[..., None],
    )


def vap(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    r = mixing(t + 273.15, p)
    return r / (1 + r)


def lifted(t: np.ndarray, q: np.ndarray, loss: np.ndarray) -> np.ndarray:
    """Approximate kg/kg condensed in a dry adiabatic displacement, then
    reduce condensation for latent warming by linearizing the saturation curve.
    """
    to = (P - loss.clip(0, 120)).clip(min=250)
    kelvin = (273.15 + t) * (to / P) ** np.float32(0.2854)
    target = vap(kelvin - 273.15, to)
    heat = 1 + 2.5e6**2 * target / (1004.0 * 461.5 * kelvin**2)
    return np.maximum(0, q - target) / heat


def physics(raw: np.ndarray, g: Geometry) -> np.ndarray:
    """Diagnose a bounded one-hour moisture budget from FART's coarse fields."""
    if (
        raw.ndim != 4
        or raw.shape[1:3] != g.mask.shape
        or raw.shape[-1] != air.PROFILE_COUNT
    ):
        raise ValueError("Invalid column geometry")
    a = raw.astype("f", copy=False)
    inside = a[..., 0] > 0.5
    if not np.array_equal(inside, np.broadcast_to(g.mask, inside.shape)):
        raise ValueError("Forecast footprint changed")
    ps = 950 + 90 * a[..., 1]
    z = 1300 * a[..., 2]
    surface_e, surface_n = (a[..., j] * (15 * KNOT) for j in (6, 7))
    levels = a[..., 13:].reshape(*a.shape[:3], 5, 12)
    active = (levels[..., 0] > 0.5) & inside[..., None]
    t = levels[..., 1] * 15 + T
    d = t - np.maximum(0.0, levels[..., 2] * 12)
    u = levels[..., 3] * (30 * KNOT)
    v = levels[..., 4] * (30 * KNOT)

    def blur(q: np.ndarray) -> np.ndarray:
        return gaussian_filter(
            q, sigma=(0, 1.35, 1.35, 0), radius=(0, 4, 4, 0), mode="nearest"
        )

    weight = blur(active.astype("f"))

    def smooth(q: np.ndarray) -> np.ndarray:
        return blur(np.where(active, q, np.float32(0))) / np.maximum(weight, 0.01)

    # Account for slope forcing and vertical divergence on a resolved scale.
    smooth_u, smooth_v = smooth(u), smooth(v)
    dx, _ = derivatives(smooth_u, g)
    _, dy = derivatives(smooth_v, g)
    div = np.where(
        active & (weight > 0.60), dx + dy - smooth_v * g.curvature[..., None], 0
    )
    zz = blur((z * inside)[..., None]) / np.maximum(
        blur(inside[..., None].astype("f")), 0.01
    )
    sx, sy = derivatives(zz, g)
    slope = (surface_e * sx[..., 0] + surface_n * sy[..., 0]).clip(-0.4, 0.4)
    border = blur(inside[..., None].astype("f"))[..., 0] > 0.9
    slope = np.where(border, slope, 0.0)
    # Thickness in hPa. Pressure clipping is only for weighting. Do not
    # create any below-terrain level. omega is positive toward higher pressure.
    top = np.where(active, EDGES, ps[..., None])
    bottom = np.concatenate((ps[..., None], top[..., :-1]), axis=-1)
    dp = np.where(active, np.maximum(0.0, bottom - top), 0.0)
    den = dp.sum(-1, keepdims=True).clip(min=1)
    residual = div - (dp * div).sum(-1, keepdims=True) / den
    rise = -3600 * (np.cumsum(residual * dp, -1) - residual * np.clip(P - top, 0, dp))
    # One-hour upslope displacement, converted using local hydrostatic scale
    # height. Do not let a single topographic gradient dominate the column.
    lower = np.exp(-np.maximum(0.0, ps[..., None] - P) / 150.0)
    terrain = (
        slope[..., None] * 3600 * P / (29.27 * np.maximum(t + 273.15, 180)) * lower
    )
    lift_hpa = np.where(active, np.clip(rise + terrain, -85, 85), 0)
    q = np.where(active, vap(d, P), 0.0)
    qs = vap(t, P)
    humidity = (q / np.maximum(qs, 1.0e-7)).clip(0, 1)
    water = dp * (100.0 / 9.80665)
    source = water * lifted(t, q, lift_hpa)
    # Also evaluate a small envelope of vertical displacement. The network
    # can distinguish uncertain saturation from a parcel already condensing.
    excess = water * lifted(t, q, 1.4 * np.maximum(lift_hpa, 0) + 22)
    deficit = water * np.maximum(0.0, qs - q)
    below = np.cumsum(deficit, axis=-1) - 0.5 * deficit
    delivered = source * np.exp(-below / 8.0)
    water_mass = q * water
    speed = np.hypot(u, v)
    east, north = derivatives(smooth(q), g)
    import_rate = np.where(
        active & (weight > 0.65), -(u * east + v * north + q * div) * water * 3600, 0.0
    )
    cold = source * (t < 0.0)
    shear = np.where(
        active[..., 1] & active[..., 3],
        np.hypot(u[..., 1] - u[..., 3], v[..., 1] - v[..., 3]),
        0.0,
    )
    vectors = [
        (humidity - 0.65) * 3.0,
        np.log1p(q * 1000),
        lift_hpa / 25,
        np.log1p(deficit),
        np.log1p(15 * source),
        np.log1p(5 * excess),
    ]
    bulk = [
        np.arcsinh(import_rate.sum(-1) * 0.5),
        np.arcsinh(slope * 15),
        np.arcsinh(-(dp * div).sum(-1) * 150),
        np.log1p(10 * source.sum(-1)),
        np.log1p(10 * delivered.sum(-1)),
        np.log1p(deficit[..., :3].sum(-1)),
        water_mass.sum(-1) / 30,
        shear / 20,
        ((ps[..., None] - P) * source).sum(-1) / (300 * (0.01 + source.sum(-1))),
        cold.sum(-1) / (0.01 + source.sum(-1)),
        (np.where(active, np.maximum(0.0, speed - 10) * humidity, 0)).max(-1) / 15,
        ((dp * humidity).sum(-1) / den[..., 0] - 0.6) * 4,
    ]
    out = np.concatenate(
        [np.stack(bulk, -1), *(np.where(active, x, 0.0) for x in vectors)], axis=-1
    )
    if out.shape[-1] != COUNT or not np.isfinite(out).all():
        raise ValueError("Invalid moisture flux")
    return np.where(inside[..., None], np.clip(out, -6, 6), 0.0).astype("f")


def one(job: tuple[str, Path], folder: Path) -> int:
    site, path = job
    output = folder / f"{site}.npy"
    if not output.exists():
        g = lift.geometry_at(center(site))
        with np.load(path, allow_pickle=False) as src:
            if tuple(src["code"]) != spatial_tiles.KEY or str(src["name"]) != site:
                raise ValueError("Column schema")
            raw = src["profile"]
        packed = np.empty((len(raw), 37, 37, COUNT), dtype="f2")
        for first in range(0, len(raw), 12):
            part = raw[first : first + 12]
            packed[first : first + len(part)] = physics(part, g)[:, INSET, INSET]
        with output.with_suffix(".part").open("wb") as f:
            np.save(f, packed, allow_pickle=False)
        output.with_suffix(".part").replace(output)
    return len(np.load(output, mmap_mode="r"))


def collect(root: Path, split: str, workers: int) -> None:
    folder = root / "supply" / split
    folder.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(root).free < 25 * 1024**3:
        raise RuntimeError("Transport scratch space")
    start = time.monotonic()
    sources = files(root.parent, split)
    n = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, count in enumerate(
            pool.map(partial(one, folder=folder), sources.items()), 1
        ):
            n += count
            if i % 10 == 0 or i == 1 or i == len(sources):
                LOG.info(
                    "%s %s %s %d records %.1fs",
                    split,
                    i,
                    len(sources),
                    n,
                    time.monotonic() - start,
                )
    if n != spatial_fit.RECORDS[split][0]:
        raise ValueError("Missing flight")
    LOG.info(
        "Physics inventory %s",
        freeze(
            folder / "inventory.json",
            {
                "source": spatial_fit.RECORDS[split],
                "implementation": digest(Path(__file__)),
                "count": n,
                "files": {s: digest(folder / f"{s}.npy") for s in sources},
            },
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    p.add_argument(
        "--splits", nargs="+", choices=["train", "dev"], default=["train", "dev"]
    )
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for group in a.splits:
        collect(a.root, group, a.workers)
