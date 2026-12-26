"""Additional maps calculated solely from the current FART run.

Only stateless meteorological formulas are shared with the other viewers.
The ordered step keeps adjacent hourly endpoints. Each render worker can
then compute its own spatial derivatives and atmospheric indices.
"""

from __future__ import annotations

import numpy as np

from ..weather_indices import compute_composites, heat_index, wind_chill
from .kinematics import KNOT, geometry
from .products import COMPARISONS, COMPOSITES, Hour, first_hour


class AdjacentHours:
    """Keep only the last surface, with the same ordering as the map publisher."""

    def __init__(self) -> None:
        self.next_hour = 0
        self.previous: tuple[np.ndarray, ...] | None = None
        self.wet_bulb: np.ndarray | None = None

    def attach(self, h: int, hour: Hour, ground: np.ndarray) -> None:
        if h != self.next_hour:
            raise ValueError("Forecast endpoints must be consecutive")
        fields = hour.fields
        temp = fields["temp_2m"]
        wind = fields["wind_speed"]
        angle = hour.directions["wind_speed"]
        if self.previous is not None:
            last_temp, last_wind, last_angle, last_pressure = self.previous
            hour.previous_pressure = last_pressure
            hour.previous_wet_bulb = self.wet_bulb
            fields["max_temp_1h"] = np.maximum(temp, last_temp)
            fields["min_temp_1h"] = np.minimum(temp, last_temp)
            fields["max_wind"] = np.maximum(wind, last_wind)
            hour.directions["max_wind"] = np.where(wind >= last_wind, angle, last_angle)
        self.previous = temp.copy(), wind.copy(), angle.copy(), ground[:, 0].copy()
        if "wet_bulb_2m" in fields:
            self.wet_bulb = fields["wet_bulb_2m"].copy()
        self.next_hour += 1
        hour.comparisons = True


def indices(fields: dict[str, np.ndarray], names: set[str]) -> dict[str, np.ndarray]:
    """Use exactly the viewer's index equations without importing its model readers."""
    if not names <= set(COMPOSITES):
        raise ValueError("Unknown atmospheric index")
    layers = {
        key: {"data": value, "lat": None, "lon": None, "valid_time": None}
        for key, value in fields.items()
    }
    compute_composites(layers, names)
    if missing := names.difference(layers):
        raise ValueError(f"Missing inputs for {sorted(missing)}")
    return {key: layers[key]["data"] for key in COMPOSITES if key in names}


def calculate(h: int, hour: Hour, ground: np.ndarray, upper: np.ndarray) -> None:
    """Diagnose one forecast hour after the calibrated column calculation."""
    f = hour.fields
    f["dewpoint_depression_2m"] = np.maximum(f["temp_2m"] - f["dewpoint_2m"], 0.0)
    f["wind_chill"] = wind_chill(f["temp_2m"], f["wind_speed"])
    f["heat_index"] = heat_index(f["temp_2m"], f["rh_2m"])
    above = upper[:, 1, 4] > ground[:, 5]
    f["dewpoint_850mb"] = np.where(
        above, np.minimum(upper[:, 1, 1], upper[:, 1, 0]) * 1.8 + 32, np.nan
    )
    geom = geometry()
    above = upper[:, 3, 4] > ground[:, 5]
    wind = np.where(above[:, None], upper[:, 3, 2:4] * KNOT, np.nan)
    f["vort_500mb"] = geom.absolute_vorticity(wind[:, 0], wind[:, 1])
    if h:
        if hour.previous_pressure is None:
            raise ValueError("Missing preceding forecast surface pressure")
        if "omega_700mb" not in f:
            f["omega_700mb"] = geom.pressure_motion(ground, upper, hour.previous_pressure)
    eligible = {key for key in COMPARISONS if h >= first_hour(key)}
    f.update(indices(f, eligible.intersection(COMPOSITES)))
    if eligible != f.keys() & set(COMPARISONS):
        raise ValueError("Incomplete FART comparison maps")
