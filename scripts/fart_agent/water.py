"""Short Lagrangian water budget and synthetic radar for a single regional trial.

Rain parcels carry two falling-water reservoirs over a moving vapor field.
Moisture follows the lower-level wind. Pattern motion follows radar and
balloon winds. This demonstration prescribes flow and estimates condensation.
It does not solve atmospheric momentum or a full heat budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp

import numpy as np

from scripts.fart_agent import choices, environment, motion, transport
from scripts.fart_agent import files as f

UPPER = 0.30
LOWER = 0.16
STEPS = 36
DT = 1 / STEPS
SHAPE = (f.SIZE, f.SIZE)


@dataclass
class State:
    vapor: np.ndarray
    high: np.ndarray
    low: np.ndarray

    def total(self) -> np.ndarray:
        return self.vapor + self.high + self.low


def conversion(
    gauges: np.ndarray, station: np.ndarray, radar: np.ndarray
) -> tuple[float, int]:
    """Use the two past ASOS accumulation intervals only, before forecasting."""
    x, y = station[:, :2].round().astype(int).T
    index = np.where(
        (x >= f.PAD) & (x < f.PAD + f.N) & (y >= f.PAD) & (y < f.PAD + f.N)
    )[0]
    r = motion.rain(radar[:, 1][:, y[index], x[index]])
    rate = 0.5 * (r[:-1] + r[1:])
    measured = gauges[1:, index]
    use = np.isfinite(rate) & np.isfinite(measured)
    if use.sum() < 20:
        return 1.0, int(use.sum())
    # Shrink the single regional multiplier toward one when little rain fell.
    return float(
        np.clip((25 + measured[use].sum()) / (25 + rate[use].sum()), 0.25, 2.0)
    ), int(use.sum())


def advance(
    state: State, source: np.ndarray, efficiency: np.ndarray, dt: float
) -> tuple[State, np.ndarray]:
    """Solve dC/dt=S-C/a, dL/dt=C/a-L/b. Evaporated fallout returns to vapor."""
    supply = np.minimum(np.maximum(source, 0.0), state.vapor / dt)
    a, b = exp(-dt / UPPER), exp(-dt / LOWER)
    c = state.high * a + supply * (UPPER * (1 - a))
    l = (
        state.low * b
        + supply * (LOWER * (1 - b))
        + (state.high / UPPER - supply) * ((a - b) / (1 / LOWER - 1 / UPPER))
    )
    delivered = (
        np.maximum(0.0, state.high + state.low + supply * dt - c - l) * efficiency
    )
    vapor = state.total() - c - l - delivered
    return State(
        np.maximum(vapor, 0.0), np.maximum(c, 0.0), np.maximum(l, 0.0)
    ), delivered


def deposit(x: np.ndarray, y: np.ndarray, water: np.ndarray) -> np.ndarray:
    """Distribute parcel mass to the four nearest centers on the verification grid."""
    x, y = x - f.PAD, y - f.PAD
    good = (x > -1) & (x < f.N) & (y > -1) & (y < f.N)
    x, y, values = x[good], y[good], water[good]
    j, i = np.floor(x).astype("i4"), np.floor(y).astype("i4")
    fx, fy = x - j, y - i
    width = f.N + 2
    k = (i + 1) * width + j + 1
    result = np.zeros(width * width, dtype="d")
    for index, weight in (
        (k, (1 - fx) * (1 - fy)),
        (k + 1, fx * (1 - fy)),
        (k + width, (1 - fx) * fy),
        (k + width + 1, fx * fy),
    ):
        result += np.bincount(index, weights=weight * values, minlength=result.size)
    return result.reshape(width, width)[1:-1, 1:-1]


def forcing(air: environment.Air, echo: motion.Echo, scale: float) -> tuple:
    """Initial source, column water and regional lift proxies in mm and hours."""
    ratio = np.clip(
        environment.blur(echo.lower, 5)
        / np.maximum(environment.blur(echo.rain, 5), 0.05),
        0.26,
        1.0,
    )
    Z = scale * ratio
    upper = Z * echo.rain
    lower = scale * echo.lower
    state = State(
        air.vapor.astype("d"), UPPER * upper.astype("d"), LOWER * lower.astype("d")
    )
    # Condensation is diagnosed from the observed supply and its broader envelope.
    local = environment.blur(upper, 1.4)
    broad = environment.blur(upper, 7.0)
    initial = 0.40 * upper + 0.40 * local + 0.20 * broad
    return state, initial, broad, Z


def available(air: environment.Air) -> np.ndarray:
    """Allow new development where wet columns meet lift or convergence."""
    sat = np.clip((air.humidity - 0.74) / 0.19, 0, 1)
    ascent = np.maximum(air.convergence - 0.04, 0) + np.maximum(air.rise - 80, 0) / 2900
    return air.vapor * sat**2 * ascent * 0.50


def drive(
    data: dict, air: environment.Air, echo: motion.Echo, bands: list[choices.Band]
) -> tuple[dict, dict]:
    """Advance four hourly maps without feeding the plotted dBZ back into the state."""
    if f.PAD * f.RES <= max(f.HOURS) * motion.SPEED + f.RES:
        raise ValueError("Insufficient upstream halo")
    scale, n = conversion(data["gauges"], data["station"], data["radar"])
    state, initial, regional, ratio = forcing(air, echo, scale)
    original = state.total()
    wet = available(air)
    origin = environment.coordinates()
    x, y = origin
    phase = environment.phase(air, 0.0)
    # Resolve the difference between observed precipitation motion and
    # the lower-level supply of fresh vapor. Boundary water is accounted for.
    vapor0 = state.vapor
    vapor_wind = transport.Flux.create(air.low, vapor0, DT)
    drift = np.array([np.median(a[f.CORE]) for a in echo.flow], dtype="f")
    boundary = 0.0
    coupling_error = 0.0
    released = np.zeros(SHAPE, dtype="d")
    above = np.zeros((f.N, f.N), dtype="d")
    ten = above.copy()
    kuchera = above.copy()
    maps = {}
    records = []
    fields = []
    for h in f.HOURS:
        delta = choices.apply(bands, h)
        mix = 0.06 + 0.22 * (1.0 - exp(-(h - 0.5) / 2.5))
        wind = transport.nondivergent(
            (1 - mix) * echo.flow + mix * air.steering + delta[:2]
        )
        amount = np.zeros_like(above)
        for k in range(STEPS):
            t = h - 1 + (k + 0.5) * DT
            if k % 4 == 0:
                humidity = motion.at(air.humidity, x, y)
                lift = motion.at(wet, x, y)
                drying = motion.at(air.t - air.dew, x, y)
                tendency = motion.at(air.pressure_change, x, y)
                efficiency = np.clip(1.0 - drying * 0.033, 0.44, 1.0)
                growth = np.exp(0.065 * echo.slope * np.exp(-t / 1.8))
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
                ) * delta[2]
            xx, yy = transport.trajectory(wind, drift, x, y, t - 0.5 * DT, DT)
            midx, midy = 0.5 * (xx + x), 0.5 * (yy + y)
            coupling = transport.Exchange.make(midx, midy)
            vapor, flux = vapor_wind.step(state.vapor)
            remain, taken = coupling.take(vapor, vapor0, source * DT)
            coupling_error = max(
                coupling_error, abs(float((vapor - remain).sum() - taken.sum()))
            )
            updated, fall = advance(
                State(taken, state.high, state.low), taken / DT, efficiency, DT
            )
            boundary += flux - float(updated.vapor[~coupling.active].sum())
            state = State(
                remain + coupling.scatter(updated.vapor), updated.high, updated.low
            )
            amount += deposit(midx, midy, fall)
            released += fall
            x, y = xx, yy
        mismatch = (
            np.abs(original.sum() + boundary - state.total().sum() - released.sum())
            / original.size
        )
        if (
            not np.isfinite(mismatch).all()
            or mismatch > 1.0e-7
            or coupling_error > 1.0e-6
            or any(
                cell.min() < 0 for cell in (state.vapor, state.high, state.low, amount)
            )
        ):
            raise ValueError("Water balance failed")
        low = deposit(x, y, state.low / LOWER / scale)
        high = deposit(x, y, state.high / UPPER / ratio)
        total = deposit(x, y, np.ones_like(state.low))
        measured = deposit(x, y, echo.measured.astype("f"))
        next_phase = environment.phase(air, h)
        ice = (
            amount
            * 0.5
            * (next_phase["snow_fraction"] + phase["snow_fraction"])[f.CORE]
        )
        above += amount
        ten += 10 * ice
        kuchera += ice * next_phase["ratio"][f.CORE]
        phase = next_phase
        fields.append(
            {
                "reflectivity": motion.intensity(np.maximum(high, low)),
                "refl_1km": motion.intensity(low),
                "precip_mm": amount,
                "total_mm": above.copy(),
                "snow_water_mm": ice,
                "snow10_mm": ten.copy(),
                "kuchera_mm": kuchera.copy(),
                "temp_c": phase["temp_c"][f.CORE],
                "dew_c": phase["dew_c"][f.CORE],
                "wet_c": phase["wet_c"][f.CORE],
                "ratio": phase["ratio"][f.CORE],
                "coverage": measured / np.maximum(total, 1.0e-8),
                "density": total,
            }
        )
        if not all(np.isfinite(value).all() for value in fields[-1].values()):
            raise ValueError("Missing computed value")
        records.append(
            {
                "lead": h,
                "residual_per_cell_mm": float(mismatch),
                "exchange_error_mm": coupling_error,
                "net_boundary_mm": boundary,
                "mean_mm": float(amount.mean()),
                "max_mm": float(amount.max()),
                "source_below_half": int((fields[-1]["coverage"] < 0.5).sum()),
                "low_density": int((total < 0.25).sum()),
                "max_density": float(total.max()),
                "median_density": float(np.median(total)),
                "volume_left_mm": float(state.total().sum()),
                "released_mm": float(released.sum()),
            }
        )
    for name in fields[0]:
        maps[name] = np.stack([field[name] for field in fields]).astype("f")
    return maps, {
        "gauge_count": n,
        "rain_scale": scale,
        "volume_initial_mm": float(original.sum()),
        "hours": records,
    }
