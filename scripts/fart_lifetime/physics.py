"""Pressure, wind and moisture features common to the five-year and replay grids.

Read only instantaneous FART weather. The earlier 2020–24 tensors also hold
the labels used by the spatial network. Neither those labels nor a prediction
from a network trained on them enters this conditional transition model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.plains.kinematics import Geometry
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_lifetime import labels
from scripts.fart_moisture import lift, spatial_tiles, storm_motion
from scripts.fart_moisture import spatial_air as air
from scripts.fart_moisture.diagnostics import AREA, SUBSET

# The first group uses only FART's surface forecast and the time of day.
# The rest describe the local column and contrasts in the steering direction.
LOCAL = (
    "lead",
    "sun_sin",
    "sun_cos",
    "pop",
    "rate",
    "thunder",
    "elevation",
    "mslp",
    "surface_t",
    "spread",
    "surface_speed",
)
COLUMN = (
    "depth",
    "sat_low",
    "sat_mid",
    "sat_high",
    "vapor",
    "contrast",
    "lapse",
    "speed",
    "shear",
    "flow_into_drier_air",
    "inflow_change",
    "along_rain",
    "gradient",
    "speed_difference",
)
COLUMNS = (*LOCAL, *COLUMN)


def geometry(at: tuple[int, int]) -> Geometry:
    g = lift.geometry_at(at)
    return Geometry(*(getattr(g, k)[AREA] for k in Geometry.__dataclass_fields__))


def weight_blend(
    values: np.ndarray, mask: np.ndarray, weights: tuple[float, ...]
) -> np.ndarray:
    weight = mask * np.asarray(weights, dtype="f")
    total = weight.sum(-1)
    return np.divide(
        (weight * values).sum(-1), total, out=np.zeros_like(total), where=total > 0.0
    )


def steering(g: Geometry, levels: np.ndarray, sample: Interpolation) -> np.ndarray:
    vectors = []
    for i in range(len(air.LEVELS)):
        wind = np.zeros((*g.mask.shape, 4), "f")
        wind[..., 2:4] = 30 * levels[..., i, 3:5]
        vectors.append(air.grid_rate(g, wind) * 5.0)
    ok = np.moveaxis(levels[..., 0].astype(bool), -1, 0)
    wind = storm_motion.Wind(sample, np.asarray(vectors), ok, np.zeros_like(vectors[0]))
    return wind.layer(labels.LAYER, labels.STEER)


@dataclass
class Inputs:
    features: np.ndarray
    cells: np.ndarray
    mask: np.ndarray


def compute(
    profile: np.ndarray, point: np.ndarray, g: Geometry, sample: Interpolation
) -> Inputs:
    mask = g.mask
    if (
        profile.shape != (*mask.shape, air.PROFILE_COUNT)
        or point.shape != (*mask.shape, len(air.LOCAL))
        or not np.array_equal(profile[..., 0].astype(bool), mask)
        or not np.array_equal(sample.mask, mask)
    ):
        raise ValueError("Mismatched forecast grids")
    levels = profile[..., len(air.SURFACE) :].reshape(*mask.shape, 5, len(air.COLUMN))
    use = levels[..., 0].astype(bool)
    cells = steering(g, levels, sample)
    # Read the exact wind sampled at coarse-grid centers, on both tile
    # and nationwide meshes. Use the same map orientation for both.
    origin = round(-5.0 * float(sample.x[0, 0]))
    if origin not in (2, 4) or origin != round(-5.0 * float(sample.y[0, 0])):
        raise ValueError("Unknown grid center convention")
    flow = cells[origin::5, origin::5] / 5.0
    if flow.shape[:2] != mask.shape:
        raise ValueError("Mismatched steering grid")
    t = levels[..., 1] * 15 + np.array(air.THERMAL, "f")
    d = t - np.maximum(0.0, levels[..., 2] * 12.0)
    vapor = air.pressure_hpa(d)
    sat = vapor / air.pressure_hpa(t)
    low = weight_blend(sat, use, (2, 2, 1, 0, 0))
    mid = weight_blend(sat, use, (0, 1, 2, 1, 0))
    high = weight_blend(sat, use, (0, 0, 1, 2, 1))
    all_rh = weight_blend(sat, use, (1, 2, 2, 1, 0.5))
    wv = weight_blend(vapor, use, (1, 2, 2, 1, 0.5))
    lapse = np.where(use[..., 1] & use[..., 3], t[..., 1] - t[..., 3] - 22.0, 0.0) / 9.0
    wind = levels[..., 3:5]
    delta = wind[..., 3, :] - wind[..., 1, :]
    shear = np.where(use[..., 1] & use[..., 3], np.hypot(*np.moveaxis(delta, -1, 0)), 0)
    speed = np.hypot(flow[..., 0], flow[..., 1])
    surface_speed = np.hypot(profile[..., 6], profile[..., 7])
    upstream = np.stack([all_rh, point[..., 7], mask], -1).astype("f")
    upstream[~mask] = 0.0

    def contrast(dx: np.ndarray) -> np.ndarray:
        pull = storm_motion.sample(upstream, dx)
        return np.where(
            pull[..., 2:3] > 0.99,
            pull[..., :2] / pull[..., 2:3].clip(0.1) - upstream[..., :2],
            0.0,
        )

    up = contrast(flow)
    down = contrast(-flow)
    fields = [point[..., i] for i in (0, 5, 6, 7, 8, 9)]
    fields.extend([profile[..., i] for i in (2, 3, 4, 5)])
    fields.extend(
        [
            surface_speed,
            (use.sum(-1) - 4.0).astype("f"),
            (low - 0.6) * 3,
            (mid - 0.55) * 3,
            (high - 0.45) * 3,
            np.log1p(wv) - 1.7,
            (low - high) * 3,
            lapse,
            speed * 0.4,
            shear,
            -down[..., 0] * 9,
            up[..., 0] * 9,
            up[..., 1] - down[..., 1],
            np.abs(up[..., 0] - down[..., 0]) * 6,
            speed * 0.4 - surface_speed,
        ]
    )
    values = np.stack(fields, -1).astype("f").clip(-4.0, 4.0)
    values[~mask] = 0.0
    if values.shape[-1] != len(COLUMNS) or not np.isfinite(values).all():
        raise ValueError("Invalid pressure features")
    return Inputs(values, cells, mask)


def patch(row: dict) -> Inputs:
    at = tuple(map(int, row["at"]))
    g = geometry(at)
    data = row["air"].astype("f")
    data[..., 0] += 925.0
    # Only instantaneous columns are read. The archived changes are
    # deliberately excluded for identical input availability at every lead.
    p, _ = air.fields(g, data, data, data)
    fine = np.zeros((*g.mask.shape, 14), "f")
    fine[..., :3] = row["wx"][SUBSET][..., :3].astype("f")
    fine[~g.mask] = np.nan
    loc = air.point(
        fine, spatial_tiles.longitude(at), int(row["valid"]), int(row["lead"]), g.mask
    )
    sample = Interpolation(row["coarse"], row["support"].shape, 4)
    return compute(p.astype("f2").astype("f"), loc.astype("f2").astype("f"), g, sample)
