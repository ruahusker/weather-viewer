"""Transport one moisture budget and one radar pattern over the extended domain.

This is a four-hour precipitation experiment with prescribed winds. It does
not attempt to solve the primitive equations or forecast an 84-hour atmosphere.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from math import exp

import numpy as np

from scripts.fart_agent import continental as c
from scripts.fart_agent import environment as env
from scripts.fart_agent import files as f
from scripts.fart_agent import motion, transport, water

LOG = logging.getLogger(__name__)
FIELDS = (
    "reflectivity",
    "refl_1km",
    "precip_mm",
    "total_mm",
    "snow_water_mm",
    "snow10_mm",
    "kuchera_mm",
    "temp_c",
    "dew_c",
    "wet_c",
    "ratio",
    "coverage",
    "density",
)


@dataclass(frozen=True)
class Decision:
    name: str
    center: tuple[int, int]
    width_km: float
    hours: np.ndarray


def validate(document: dict, stamp: str, pin: str, data: dict) -> list[Decision]:
    if (
        set(document) != {"issue", "observations", "bands"}
        or document["issue"] != stamp
        or len(pin) != 64
        or document["observations"] != pin
        or not isinstance(document["bands"], list)
        or not 1 <= len(document["bands"]) <= 10
    ):
        raise ValueError("Incorrect observation key or number of actions")
    target = data["active"]
    h, w = target.shape
    radar = data["radar"][-1, 0]
    result = []
    for d in document["bands"]:
        if (
            set(d) != {"name", "center", "width_km", "hours", "evidence"}
            or not isinstance(d["name"], str)
            or not 1 <= len(d["name"]) <= 80
            or any(k.name == d["name"] for k in result)
            or not isinstance(d["evidence"], str)
            or not 20 <= len(d["evidence"]) <= 500
            or len(d["center"]) != 2
            or not all(type(a) is int for a in d["center"])
            or type(d["width_km"]) not in (float, int)
            or not 65 <= d["width_km"] <= 260
            or len(d["hours"]) != 4
            or any(
                len(row) != 3 or not all(type(v) in (int, float) for v in row)
                for row in d["hours"]
            )
        ):
            raise ValueError("Incorrect action or evidence")
        x, y = d["center"]
        if not (0 <= x < w and 0 <= y < h and target[y, x]):
            raise ValueError("Outside the active map")
        i, j = y + f.PAD, x + f.PAD
        if np.count_nonzero(radar[i - 12 : i + 13, j - 12 : j + 13] >= 20) < 12:
            raise ValueError("Missing measured support")
        hours = np.asarray(d["hours"], dtype="f")
        if (
            not np.isfinite(hours).all()
            or (np.hypot(*hours.T[:2]) > c.EXTRA_SPEED).any()
            or hours[:, 2].min() < 0.50
            or hours[:, 2].max() > 1.50
        ):
            raise ValueError("Out of range decision")
        result.append(Decision(d["name"], (x, y), d["width_km"], hours))
    return result


def changes(bands: list[Decision], shape: tuple[int, int], h: int) -> tuple:
    """Use the curl of a compact stream function to turn the echo pattern locally.

    For psi=(u*y-v*x) times a radial taper, (psi_y,-psi_x) is divergence
    free. The discrete derivative extends one cell beyond three widths.
    The finite support keeps a local choice from changing a distant storm.
    """
    if h not in f.HOURS:
        raise ValueError("Unknown lead")
    delta = np.zeros((2, *shape), dtype="f")
    source = np.zeros(shape, dtype="f")
    total = np.zeros_like(source)
    for band in bands:
        x, y = (a + f.PAD for a in band.center)
        span = 3 * band.width_km / f.RES
        r = int(np.ceil(span)) + 2
        i, j = max(0, y - r), max(0, x - r)
        box = np.s_[i : min(shape[0], y + r + 1), j : min(shape[1], x + r + 1)]
        xx, yy = c.axes(source[box].shape)
        xx += j - x
        yy += i - y
        a, b, k = band.hours[h - 1]
        t = np.maximum(0.0, 1 - (xx * xx + yy * yy) / span**2)
        gain = t**3
        # The same centered differences commute on this grid. The normalization
        # keeps the requested centered velocity at a single band's origin.
        psi = (a * yy - b * xx) * gain / (1 - 1 / span**2) ** 3
        dy, dx = np.gradient(psi)
        delta[0][box] += dy
        delta[1][box] -= dx
        total[box] += gain
        source[box] += (k - 1) * gain
    delta *= min(1.0, c.EXTRA_SPEED / max(1.0, float(np.hypot(*delta).max())))
    return delta, 1 + source / np.maximum(total, 1)


def setup(data: dict) -> tuple:
    air = c.analyze(data)
    echo = c.echoes(data["radar"], air)
    scale, n = c.conversion(data)
    return air, echo, scale, n


def validate_fields(fields: dict, count: int) -> None:
    if set(fields) != set(FIELDS) or any(
        v.shape != (4, count) or v.dtype != np.float32 or not np.isfinite(v).all()
        for v in fields.values()
    ):
        raise ValueError("Wrong forecast set")
    for a, b in (
        ("reflectivity", "refl_1km"),
        ("precip_mm", "snow_water_mm"),
        ("temp_c", "wet_c"),
        ("wet_c", "dew_c"),
    ):
        if np.any(fields[a] < fields[b] - 1e-5):
            raise ValueError("Inconsistent " + a)
    if (
        fields["density"].min() <= 0
        or fields["coverage"].max() > 1.00001
        or fields["coverage"].min() < 0
        or fields["snow_water_mm"].min() < 0
        or fields["ratio"].min() < 0
    ):
        raise ValueError("Invalid phase, coverage or particle density")
    snow = fields["snow_water_mm"]
    for name, inc in (
        ("total_mm", fields["precip_mm"]),
        ("snow10_mm", 10 * snow),
        ("kuchera_mm", snow * fields["ratio"]),
    ):
        if not np.allclose(
            fields[name], np.cumsum(inc, axis=0, dtype="d"), rtol=1e-6, atol=2e-5
        ):
            raise ValueError("Broken accumulation")


def advance(active: np.ndarray, inputs: tuple, bands: list[Decision]) -> tuple:
    air, echo, scale, n = inputs
    shape = air.t.shape
    core = c.CORE
    if active.shape != air.t[core].shape or active.dtype != bool or not active.any():
        raise ValueError("Target mask and analysis differ")
    if f.RES * f.PAD <= (c.BASE_SPEED + c.EXTRA_SPEED) * max(f.HOURS) + f.RES:
        raise ValueError("Insufficient upstream coverage")
    count = int(active.sum())

    def output(field: np.ndarray) -> np.ndarray:
        return field[core][active]

    state, initial, regional, ratio = water.forcing(air, echo, scale)
    original = state.total().sum()
    lift0 = water.available(air)
    x, y = c.axes(shape)
    phase = env.phase(air, 0.0)
    vapor0 = state.vapor
    transport_v = transport.Flux.create(air.low, vapor0, water.DT)
    drift = np.array([np.median(output(a)) for a in echo.flow], dtype="f")
    released = 0.0
    boundary = 0.0
    qpf = np.zeros(count, "d")
    ten = qpf.copy()
    kuchera = qpf.copy()
    history = []
    fields = {k: np.empty((4, count), dtype="f") for k in FIELDS}
    start = time.monotonic()
    for h in f.HOURS:
        velocity, multiplier = changes(bands, shape, h)
        mix = 0.06 + 0.22 * (1 - exp(-(h - 0.5) / 2.5))
        wind = c.project((1 - mix) * echo.flow + mix * air.steering) + velocity
        if np.hypot(*wind).max() > motion.SPEED + 0.001:
            raise ValueError("Exceeded travel limit")
        amount = np.zeros(shape, dtype="d")
        worst = 0.0
        for k in range(water.STEPS):
            t = h - 1 + (k + 0.5) * water.DT
            if k % 4 == 0:
                humidity = motion.at(air.humidity, x, y)
                lift = motion.at(lift0, x, y)
                drying = motion.at(air.t - air.dew, x, y)
                tendency = motion.at(air.pressure_change, x, y)
                efficiency = np.clip(1 - drying * 0.033, 0.44, 1.0)
                growth = np.exp(0.065 * echo.slope * exp(-t / 1.8))
                weather = np.clip(
                    0.72 + 1.8 * (humidity - 0.72) - 0.056 * tendency, 0.42, 1.25
                )
                local = exp(-t / 3.4)
                source = (
                    (initial * local + regional * (1 - local))
                    * growth
                    * weather
                    * exp(-t / 5.0)
                    + lift
                ) * multiplier
            xx, yy = transport.trajectory(
                wind, drift, x, y, t - 0.5 * water.DT, water.DT
            )
            exchange = transport.Exchange.make(0.5 * (xx + x), 0.5 * (yy + y))
            vapor, flux = transport_v.step(state.vapor)
            remain, taken = exchange.take(vapor, vapor0, source * water.DT)
            worst = max(worst, abs(float((vapor - remain).sum() - taken.sum())))
            updated, fall = water.advance(
                water.State(taken, state.high, state.low),
                taken / water.DT,
                efficiency,
                water.DT,
            )
            boundary += flux - float(updated.vapor[~exchange.active].sum())
            state = water.State(
                remain + exchange.scatter(updated.vapor), updated.high, updated.low
            )
            amount += exchange.scatter(fall)
            released += float(fall.sum())
            x, y = xx, yy
        residual = (
            abs(original + boundary - state.total().sum() - released) / state.high.size
        )
        if (
            not np.isfinite(residual)
            or residual > 1e-7
            or worst > 1e-6
            or any(a.min() < 0 for a in (amount, state.high, state.low, state.vapor))
        ):
            raise ValueError("Water budget failed")
        at = transport.Exchange.make(x, y)

        def place(a: np.ndarray, at: transport.Exchange = at) -> np.ndarray:
            return output(at.scatter(a))

        low = place(state.low / water.LOWER / scale)
        high = place(state.high / water.UPPER / ratio)
        density = place(np.ones(shape, "f"))
        coverage = place(echo.measured.astype("f")) / np.maximum(density, 1e-8)
        next_phase = env.phase(air, h)
        hourly = output(amount)
        ice = (
            hourly * 0.5 * output(next_phase["snow_fraction"] + phase["snow_fraction"])
        )
        qpf += hourly
        ten += 10 * ice
        kuchera += ice * output(next_phase["ratio"])
        phase = next_phase
        layer = {
            "reflectivity": motion.intensity(np.maximum(high, low)),
            "refl_1km": motion.intensity(low),
            "precip_mm": hourly,
            "total_mm": qpf,
            "snow_water_mm": ice,
            "snow10_mm": ten,
            "kuchera_mm": kuchera,
            "coverage": coverage,
            "density": density,
            **{
                key: output(phase[key]) for key in ("ratio", "temp_c", "dew_c", "wet_c")
            },
        }
        for key in FIELDS:
            fields[key][h - 1] = layer[key]
        record = {
            "lead": h,
            "residual": float(residual),
            "coupling": float(worst),
            "unsupported": int((coverage < 0.5).sum()),
            "holes": int((density <= 0).sum()),
            "min_density": float(density.min()),
            "max_density": float(density.max()),
            "initial": float(original),
            "boundary": float(boundary),
            "left": float(state.total().sum()),
            "released": released,
            "time": time.monotonic() - start,
        }
        history.append(record)
        LOG.info(
            "F%02d %.2f s, %d holes, water residual %.3g mm",
            h,
            record["time"],
            record["holes"],
            residual,
        )
    validate_fields(fields, count)
    return fields, {
        "steps": history,
        "matched_gauges": n,
        "vapor_steps": transport_v.steps,
        "scale_range": np.percentile(output(scale), [0, 50, 100]).tolist(),
        "drift": drift.tolist(),
        "cells": count,
    }
