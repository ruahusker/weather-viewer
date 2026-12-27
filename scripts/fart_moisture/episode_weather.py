"""Compute adjacent-hour 3 km fields from a single observation-only launch.

Use the last lead's saved station history. These are forecasts initialized
together. No measurement acquired during a sequence is an input. Cache only
the pressure levels shared by the requested lead hours and release them
after forming each small batch of forecast tiles.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains import moisture_echo as echo
from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import column_change, lift, spatial_air, spatial_tiles
from scripts.fart_moisture import environment as env
from scripts.fart_moisture.diagnostics import AREA, SUBSET
from scripts.fart_moisture.spatial_maps import Weather

OFFSETS = np.array([-6, -3, -1, 0])


def check_times(times: np.ndarray, end: int, count: int) -> list[int]:
    if (
        not 1 <= count <= 3
        or end - count + 1 < 13
        or end > 60
        or not np.array_equal(times, np.r_[0, np.arange(end - 11, end + 1)])
    ):
        raise ValueError("Invalid sequence of F13-60 forecasts")
    return list(range(-count, 0))


def fine(area: env.Grid, previous: np.ndarray, state: tuple) -> np.ndarray:
    s, u, (weather, rate, events) = state
    omega = area.geometry.pressure_motion(s, u, previous[:, 0])
    humidity = np.where(u[:, 2, 4] > s[:, 5], env.rh(u[:, 2, 0], u[:, 2, 1]), np.nan)
    shear = np.hypot(*(u[:, 3, 2:4] - u[:, 1, 2:4]).T)
    fields = np.column_stack(
        (
            weather[:, 10],
            rate,
            weather[:, 13],
            weather[:, :4],
            u[:, 1, 0],
            u[:, 3, 0],
            shear,
            humidity,
            omega,
            events,
        )
    )
    if (
        fields.shape != (area.n, len(env.FIELDS))
        or not np.isfinite(fields[:, :10]).all()
    ):
        raise ValueError("Invalid echo inputs")
    return area.scatter(fields)


def pressure(area: env.Grid, state: tuple) -> np.ndarray:
    s, u, _ = state
    ground = s.copy()
    ground[:, 0] -= 925.0
    return area.scatter(np.column_stack((ground, u[:, :5].reshape(area.n, -1))))


@dataclass
class Patch:
    """Same inputs as Weather.load and spatial_tiles.features, in memory."""

    weather: Weather
    inputs: tuple
    tendency: np.ndarray
    levels: np.ndarray

    @classmethod
    def compute(
        cls,
        at: tuple[int, int],
        init: int,
        times: np.ndarray,
        levels: np.ndarray,
        data: np.ndarray,
    ) -> Patch:
        h = int(times[-1])
        if not np.array_equal(times - h, OFFSETS) or h < 13 or h > 60:
            raise ValueError("Missing trajectory history")
        valid = init + h
        use = np.isfinite(data[..., 0])
        mask = use[SUBSET]
        g = lift.geometry_at(at)
        if not np.array_equal(mask, g.mask[AREA]):
            raise ValueError("Invalid grid support")
        fine = data.astype("f")
        air = levels[-3:].astype("f")
        air[..., 0] += 925
        raw = air[-1][AREA][mask]
        dummy = np.zeros((len(raw), len(echo.NAMES) + len(echo.HISTORY_NAMES)), "f")
        x = echo.inputs(
            fine[SUBSET][mask],
            dummy,
            raw[:, 5],
            raw[:, 0],
            valid,
            h,
            "soundings",
            lift.calculate(np.array(at), times, levels)[mask],
        )
        profiles = np.zeros((*mask.shape, x.shape[-1]), "f")
        profiles[mask] = x
        flow = levels[..., 18:20].astype("f")
        flow[levels[..., 20] <= levels[..., 5]] = np.nan
        profile, travel = spatial_air.fields(g, *air)
        covered = (
            spatial_air.state(air[-1], 2, g.mask)[1]
            & spatial_air.state(air[-2], 2, g.mask)[1]
        )
        local = spatial_air.point(
            fine[SUBSET], spatial_tiles.longitude(at), valid, h, covered[AREA]
        )
        change = column_change.moist(g, *air[-2:])[AREA]
        interpolate = echo.Interpolation(
            mask, (env.TILE, env.TILE), env.TILE // 2 % env.STRIDE
        )
        fine[~use] = np.array([0, 0, 0, 55, 45, 0, 0, 8, -14, 20, 60, 0, 0, 0])
        prior = gen.smooth_prior_from_env(fine[..., 0], fine[..., 1], fine[..., 2])
        weather = Weather(
            np.array(at), fine, use, valid, h, flow, profiles, prior, interpolate
        )
        return cls(
            weather, (profile, local, travel[AREA]), change, levels[-1][AREA].copy()
        )


def forecast(area: env.Area, root: Path, job: dict, count: int) -> list[Patch]:
    st, init, times, surface, raw, air = env.station_launch(root, job)
    if init != job["issue"] or init + job["lead"] != job["valid"]:
        raise ValueError("Issue and valid time differ")
    indices = check_times(times, job["lead"], count)
    c, f = area.air, area.image

    def setup(g: env.Grid) -> np.ndarray:
        return g.begin(st.surface[:, 0], init, times, surface, raw, air)

    c0 = setup(c)
    w0 = setup(f)
    rows = {i + int(off) for i in indices for off in OFFSETS}
    history = {
        i: pressure(
            c, c.prepare(c0, init, int(times[i]), surface[i], raw[i], air[i], False)
        )
        for i in sorted(rows)
    }
    j = indices[0] - 1
    prev = f.prepare(w0, init, int(times[j]), surface[j], raw[j], air[j], False)[0]
    parts = []
    for i in indices:
        state = f.prepare(w0, init, int(times[i]), surface[i], raw[i], air[i], True)
        offsets = OFFSETS + i
        levels = np.stack([history[k] for k in offsets])
        parts.append(
            Patch.compute(area.at, init, times[offsets], levels, fine(f, prev, state))
        )
        prev = state[0]
    return parts


def compare(root: Path, site: str, job: dict, new: Patch) -> None:
    """Require a bitwise match with the earlier independent replay implementation."""
    old = Weather.load(root, site, job)
    at, profile, travel, local = spatial_tiles.features(root, site, job)
    diff = column_change.extract(env.environment_file(root, site, job))
    for label in ("at", "fine", "support", "valid", "lead", "flow", "profile", "prior"):
        if not np.array_equal(
            getattr(old, label), getattr(new.weather, label), equal_nan=True
        ):
            raise ValueError(f"Forecast mismatch in {label}")
    for a, b in zip(
        (at, profile, local, travel, diff),
        (new.weather.at, *new.inputs, new.tendency),
        strict=True,
    ):
        np.testing.assert_array_equal(a, b)
