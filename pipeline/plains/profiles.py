"""Compact numeric forecast soundings for the web viewer.

Store the original forecast anchors and the exact spatial weights used for
publication. A point request reconstructs just one column with NumPy. It
never opens model GRIB, invokes external analyses, or runs the forecast net.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse

from . import humidity500
from .columns import PRESSURES, Interpolator, limit_pressure, surface_anchor
from .coverage import HORIZON
from .grids import Reader
from .layer_calibration import LayerCalibration
from .parcels import extended
from .pointio import point_rows
from .products import ENERGY, LEVELS, MODEL, rh
from .thermo import diagnostics, wet_bulb

SURFACE = "anchors.f32"


class Columns:
    """Write the ingredients for the Skew-T and its mapped diagnostics."""

    def __init__(
        self,
        folder: Path,
        model: Interpolator,
        grid: sparse.csr_matrix,
        z: np.ndarray,
        aloft: np.ndarray,
        layers: LayerCalibration | None = None,
        horizon: int = HORIZON,
        profile_join: tuple[int, int] | None = None,
        moisture: humidity500.Correction | None = None,
    ) -> None:
        self.horizon = horizon
        self.folder = folder
        self.model = model
        self.z = z
        self.count = 0
        self.cells = len(z)
        self.layers = layers
        self.join = profile_join
        self._residual: np.ndarray | None = None
        self.moisture = moisture
        self._dew500: np.ndarray | None = None
        if moisture is not None:
            if (layers is None or grid.shape != (len(z), humidity500.STATIONS)
                    or grid.dtype != np.float32 or (profile_join and profile_join[0] < 17)):
                raise ValueError("Moisture requires the calibrated national pressure grid")
            self.grid = grid
            layers = replace(layers, info={**layers.info, humidity500.KEY: moisture.pack()})
        if layers is not None:
            if profile_join:
                layers = replace(layers, info={**layers.info, "profile_join": profile_join})
            layers.save(folder / "layers.npz")
        self.model.save(folder / "vertical.npz")
        if not np.all(np.diff(grid.indptr) == 13):
            raise ValueError("Unexpected sounding projection")
        weights = np.column_stack((grid.indices.reshape(len(z), 13), grid.data.reshape(len(z), 13)))
        np.save(folder / "projection.npy", weights.astype(np.float32))
        np.save(folder / "aloft.npy", aloft.astype(np.float32))

    def prepare(self, valid: int, surface: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """Save the common starting state, then update the pressure maps in place."""
        ground = surface_anchor(surface, self.z, upper)
        with (self.folder / SURFACE).open("ab") as f:
            ground.astype("<f4", copy=False).tofile(f)
        if self.layers is not None:
            start, end = self.join or (60, 61)
            if self.count <= start:
                if self.join and self.count == start:
                    self._residual = upper.copy()
                self.layers.reconcile(
                    ground, upper, np.full(len(ground), valid), np.full(len(ground), self.count)
                )
                if self._residual is not None:
                    np.subtract(upper, self._residual, out=self._residual)
            elif self.count < end:
                # The saved aloft arrays already interpolate the two raw profiles.
                # Ease the local correction by exactly the same fraction.
                if self._residual is None:
                    raise ValueError("Missing pressure correction at the forecast join")
                weight = (end - self.count) / (end - start)
                for i in range(0, len(upper), 8192):
                    upper[i : i + 8192] += self._residual[i : i + 8192] * weight
                limit_pressure(ground, upper)
                if self.count + 1 == end:
                    self._residual = None
        self._dew500 = None
        if self.moisture is not None:
            delta = self.moisture.station(self.count)
            if delta is not None:
                self._dew500 = upper[:, humidity500.K, 1].copy()
                humidity500.apply(ground, upper, self.grid @ delta)
        self.count += 1
        return ground

    def compute(
        self, valid: int, ground: np.ndarray, upper: np.ndarray, *,
        comparisons: bool = False, warmest: np.ndarray | None = None, inflow: bool = False,
        reflectivity: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        out = {}
        if comparisons:
            from .kinematics import boundary_height
        if warmest is not None:
            from .winter import warmest_k
        if inflow:
            from .inflow import effective
        if reflectivity is not None:
            from .echo_phase import classify
        original = getattr(self, "_dew500", None)
        for i in range(0, len(ground), 8192):
            a = slice(i, i + 8192)
            times = np.full(len(ground[a]), valid)
            if original is None:
                profile = self.model.profile(ground[a], upper[a], times)
            else:
                profile = self.model.profile(ground[a], upper[a], times, original_dew500=original[a])
            if warmest is not None:
                warmest[a] = warmest_k(ground[a], profile)
            values_by_name = diagnostics(ground[a], profile)
            values_by_name.update(extended(ground[a], profile))
            if inflow:
                values_by_name["efhl"] = effective(ground[a], profile, values_by_name)
            if comparisons:
                values_by_name["pbl_height"] = boundary_height(ground[a], profile)
            if reflectivity is not None:
                values_by_name["precip_type"] = classify(ground[a], profile, reflectivity[a])
            for key, values in values_by_name.items():
                if key not in out:
                    out[key] = np.empty(len(ground), dtype=np.float32)
                out[key][a] = values
        if not all(np.isfinite(v).all() for key, v in out.items() if key not in ("pbl_height", "precip_type")):
            raise ValueError("Non-finite column diagnostic")
        return out

    def finish(self) -> None:
        if (
            self.count != self.horizon + 1
            or (self.folder / SURFACE).stat().st_size != (self.horizon + 1) * self.cells * 6 * 4
        ):
            raise ValueError("Incomplete profile archive")


@lru_cache(maxsize=10)
def _model(folder: Path) -> Interpolator:
    return Interpolator.load(folder / "vertical.npz")


@lru_cache(maxsize=10)
def _calibration(folder: Path, horizon: int) -> LayerCalibration:
    # A single web process may read all generations of the model. The
    # national pressure correction was trained on the first 60 hours only.
    return LayerCalibration.load(folder / "layers.npz", horizon=min(60, horizon))


def _pressure_state(
    reader: Reader, idx: int, start: int, stop: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Rebuild the saved surface and pressure anchors before the sounding mask."""
    if not 0 <= start < stop <= getattr(reader, "ready", reader.horizon) + 1:
        raise ValueError("Profile hour has not been released")
    folder = reader.folder
    for name in ("layers.npz", "velocity.npy", "velocity_gain.npy"):
        file = folder / name
        actual = file.stat().st_size if file.is_file() else None
        if actual != reader.profile_components.get(name):
            raise ValueError("Missing or inconsistent pressure-level correction")
    calibration = (
        _calibration(folder, reader.horizon)
        if "layers.npz" in reader.profile_components else None
    )
    requested = start
    if calibration:
        left, right = calibration.info.get("profile_join", (60, 61))
        if left < start < right:
            # A request for one intermediate hour also needs the corrected
            # starting column. No future surface rows are required.
            start = left
    init = datetime.strptime(reader.run, "%Y%m%d%H").replace(tzinfo=UTC)
    valid = int(init.timestamp() // 3600) + np.arange(start, stop)
    ground = point_rows(folder / SURFACE, reader.cells, idx, range(start, stop), 6, "<f4")
    projection = np.load(folder / "projection.npy", allow_pickle=False, mmap_mode="r")[idx]
    raw = np.load(folder / "aloft.npy", allow_pickle=False, mmap_mode="r")[
        start:stop, projection[:13].astype(int)
    ]
    upper = (raw * projection[None, 13:, None, None]).sum(1)
    original = None
    if calibration:
        n = max(0, min(stop, left + 1) - start)
        bridge = range(left + 1, min(stop, right)) if start <= left else range(0)
        if bridge:
            raw_left = upper[left - start].copy()
        if n:
            calibration.reconcile(
                ground[:n], upper[:n], valid[:n], np.arange(start, start + n)
            )
        if bridge:
            residual = upper[left - start] - raw_left
            for h in bridge:
                upper[h - start] += residual * ((right - h) / (right - left))
        if n < len(ground):
            limit_pressure(ground[n:], upper[n:])
        if start < 17 and humidity500.KEY in calibration.info:
            original = upper[:, humidity500.K, 1].copy()
            correction = humidity500.Correction.unpack(
                calibration.info[humidity500.KEY], int(init.timestamp() // 3600)
            )
            humidity500.apply(ground, upper, correction.point(projection, start, stop))
    wind_file = folder / "velocity.npy"
    if "velocity.npy" in reader.profile_components:
        gains = np.load(folder / "velocity_gain.npy", allow_pickle=False)[start:stop]
        if len(gains):
            shift = np.load(wind_file, allow_pickle=False, mmap_mode="r")[idx]
            upper[: len(gains), :3, 2:4] += shift * gains[..., None]
    wanted = slice(requested - start, None)
    return ground[wanted], upper[wanted], valid[wanted], None if original is None else original[wanted]


def pressure_anchors(
    reader: Reader, idx: int, start: int, stop: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rebuild the pressure levels used by the public maps."""
    return _pressure_state(reader, idx, start, stop)[:3]


def column_range(reader: Reader, idx: int, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Rebuild a physical column, retaining the terrain boundary for soundings."""
    ground, upper, valid, original = _pressure_state(reader, idx, start, stop)
    model = _model(reader.folder)
    if original is None:
        return ground, model.profile(ground, upper, valid)
    return ground, model.profile(ground, upper, valid, original_dew500=original)


def section(reader: Reader, idx: int) -> dict:
    """Time by pressure, including the surface and preserving gaps below terrain."""
    ground, layers = column_range(reader, idx, 0, getattr(reader, "ready", reader.horizon) + 1)
    values = np.concatenate((ground[:, None, 1:], layers), axis=1)
    t, d, u, v, height = np.moveaxis(values, 2, 0)
    result = {
        "levels_hpa": PRESSURES.astype(int).tolist(),
        "surface_hpa": ground[:, 0].astype(float).round(2).tolist(),
        "elevation_m": round(float(ground[0, 5])),
    }
    for key, data in (
        ("temp_c", t),
        ("rh_pct", rh(t, d)),
        ("u_kt", u),
        ("v_kt", v),
        ("height_m", height - ground[:, 5:6]),
    ):
        fields = data.astype(float).round(2).astype(object)
        fields[~np.isfinite(data)] = None
        result[key] = fields.tolist()
    return result


def _row(p: float, x: np.ndarray, altitude: float, origin: str) -> dict:
    t, dew, u, v, z = map(float, x)
    speed = math.hypot(u, v)
    direction = round(270 - math.degrees(math.atan2(v, u))) % 360 if speed >= 1 else None
    return {
        "pressure_hpa": round(float(p), 2),
        "temp_c": round(t, 2),
        "dewpoint_c": round(dew, 2),
        "u_kt": round(u, 2),
        "v_kt": round(v, 2),
        "wind_speed_kt": round(speed, 1),
        "wind_dir_deg": direction,
        "rh_pct": round(float(rh(t, dew)), 1),
        "height_m": round(z - altitude, 1),
        "height_msl_m": round(z, 1),
        "origin": origin,
    }


def sounding(reader: Reader, h: int, lat: float, lon: float) -> dict | None:
    """Return a single, terrain-masked profile and surface parcel trace."""
    idx = reader.cell_index(lat, lon)
    if idx is None or not 0 <= h <= getattr(reader, "ready", reader.horizon) or "cape" not in reader.hours:
        return None
    ground, layers = column_range(reader, idx, h, h + 1)
    values = diagnostics(ground, layers, trace=True)
    if "mlcape" in reader.hours:
        values.update(extended(ground, layers))
    z = float(ground[0, 5])
    surface = _row(ground[0, 0], ground[0, 1:], z, "surface")
    rows = [surface]
    parcel = [{"pressure_hpa": surface["pressure_hpa"], "temp_c": surface["temp_c"]}]
    for i, p in enumerate(PRESSURES):
        if p >= ground[0, 0] - 0.05 or layers[0, i, 4] <= z:
            continue
        x = layers[0, i]
        if not np.isfinite(x).all():
            raise ValueError("Invalid profile anchor")
        rows.append(_row(p, x, z, "standard" if int(p) in LEVELS else "interpolated"))
        parcel.append({"pressure_hpa": int(p), "temp_c": round(float(values["parcel"][0, i + 1]), 2)})

    def number(name: str) -> float:
        return round(float(values[name][0]), 2)

    wet = wet_bulb(*(np.array([row[k] for row in rows]) for k in ("temp_c", "dewpoint_c", "pressure_hpa")))
    wet_trace = [
        {"pressure_hpa": row["pressure_hpa"], "temp_c": round(float(t), 2)}
        for row, t in zip(rows, wet, strict=True)
    ]
    diagnostics_out = {
        **{k + "_jkg": number(k) for k in ENERGY if k in reader.hours},
        "sbcape_jkg": number("cape"),
        "sbcin_jkg": number("cin"),
        "li5_c": number("lifted_index"),
        "sblcl_m": round(number("lcl") * 0.3048),
        "pwat_in": round(float(values["pwat"][0]), 3),
        "shear_01_kt": number("shear_01km"),
        "shear_03_kt": number("shear_03km"),
        "shear_06_kt": number("shear_06km"),
        "srh_1km_m2s2": number("srh_01km"),
        "srh_3km_m2s2": number("srh_03km"),
        "freezing_agl_ft": number("frzlvl"),
        "right_u_kt": number("right_u_kt"),
        "right_v_kt": number("right_v_kt"),
        "plot_data": {
            "surface_parcel": parcel,
            "surface_parcel_lcl_pressure_hpa": number("lcl_hpa"),
            "wetbulb_profile": wet_trace,
        },
    }
    surface_data = {
        "temp_c": surface["temp_c"],
        "dewpoint_c": surface["dewpoint_c"],
        "wet_bulb_c": wet_trace[0]["temp_c"],
        "pressure_hpa": surface["pressure_hpa"],
        "elevation_m": round(z),
        "mslp_mb": round(float(reader._row("mslp", h, idx)[0]), 2),
        "wind": {
            "dir_deg": surface["wind_dir_deg"],
            "speed_kt": surface["wind_speed_kt"],
            "u_kt": surface["u_kt"],
            "v_kt": surface["v_kt"],
        },
    }
    x, y = reader.centers()
    return {
        "model": MODEL,
        "run_id": reader.run,
        "fxx": h,
        "lat": round(float(y[idx]), 5),
        "lon": round(float(x[idx]), 5),
        "levels": rows,
        "surface": surface_data,
        "level_count": len(rows),
        "quality": "experimental",
        "note": "Balloon-based estimate · Interpolated levels · Top 200 mb",
        "source": MODEL,
        "diagnostics": diagnostics_out,
    }
