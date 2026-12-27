"""Fast numerical readouts for completed FART forecast cycles."""

from __future__ import annotations

import gzip
import json
import struct
from datetime import UTC, datetime, timedelta
from functools import lru_cache

import numpy as np
from fastapi import HTTPException
from fastapi.responses import Response

from pipeline.config import COLOR_SCALES, DATA_DIR, RENDERED_DIR
from pipeline.plains.grids import Reader, validate
from pipeline.plains.products import (
    COMPARISONS,
    ECHO_WINDOW,
    ENERGY,
    FLASH_ACTIVITY,
    GUSTS,
    LABELS,
    LEVELS,
    MODEL,
    RADAR_PRODUCTS,
    SNOW_6H,
    SNOW_TOTALS,
    WINDS,
    WINTER,
    palette,
)

TIMELINE = (
    "temp_2m",
    "dewpoint_2m",
    "temp_2m_p10",
    "temp_2m_p90",
    "dewpoint_2m_p10",
    "dewpoint_2m_p90",
    "wind_speed_p10",
    "wind_speed_p90",
    "apparent_temp",
    "wet_bulb_2m",
    "rh_2m",
    "wind_speed",
    "wind_gusts",
    *GUSTS,
    "mslp",
    "cloud_cover",
    "visibility",
    "prob_freeze",
    "pop_1h",
    "precip",
    "precip_total",
    "pop_6h",
    "pop_24h",
    "thunder_1h",
    "flash_40km",
    FLASH_ACTIVITY,
    "prob_snow",
    "prob_ice",
    "rain_ge010",
    "rain_ge050",
    "snow_depth",
    "weasd",
    *SNOW_6H,
    "new_snow_24h",
    "frzlvl",
    "echo_20dbz",
    "echo_35dbz",
    "echo_45dbz",
    *ECHO_WINDOW,
    "cape",
    "cin",
    *ENERGY,
    "shear_06km",
    "pwat",
    "lcl",
)


def legend(parameter: str, scale: dict) -> dict:
    """Return regional ranges without mutating another model's shared scale."""
    key = palette(parameter)
    diagnostic = (
        parameter in COMPARISONS or parameter in WINTER or parameter in RADAR_PRODUCTS
        or parameter in ("ceil", "efhl", "weasd", "base_echo")
    )
    if key == parameter and (not diagnostic or parameter not in LABELS):
        return scale
    return dict(COLOR_SCALES[key], label=LABELS[parameter])


def reader(run: str, parameter: str, h: int) -> Reader:
    try:
        validate(run, parameter, h, horizon=84)
        if not (RENDERED_DIR / MODEL / run / parameter / f"f{h:02d}.webp").is_file():
            raise HTTPException(404, "FART frame not available")
        source = Reader(DATA_DIR / MODEL / "grids", run)
        if h not in source.hours.get(parameter, ()):
            raise HTTPException(404, "FART field unavailable at this forecast hour")
        return source
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(404, "Unknown FART frame") from exc


def terrain_gap(source: Reader, h: int, parameter: str, lat: float, lon: float) -> dict | None:
    """Explain a masked pressure surface only after checking the actual height grid."""
    field, _, level = parameter.rpartition("_")
    if parameter == "lapse_rate_850_500":
        level = "850mb"
    elif field not in ("temp", "rh", "wind", "gh", "dewpoint", "omega"):
        return None
    if level not in ("925mb", "850mb", "700mb", "500mb"):
        return None
    pressure = int(level[:-2])
    idx = source.cell_index(lat, lon)
    if idx is None or h not in source.hours.get(f"gh_{level}", ()):
        return None
    if np.isfinite(source._row(f"gh_{level}", h, idx)[0]):
        return None
    # Both the suggested level and the terrain height belong to this run.
    above = next((
        p for p in LEVELS if p < pressure and h in source.hours.get(f"gh_{p}mb", ())
        and np.isfinite(source._row(f"gh_{p}mb", h, idx)[0])
    ), None)
    detail = {"reason": "below_ground", "level_mb": pressure, "above_mb": above}
    anchors = source.folder / "anchors.f32"
    if anchors.is_file():
        with anchors.open("rb") as file:
            file.seek((h * source.cells + idx) * 24)
            row = np.frombuffer(file.read(24), dtype="<f4")
        if len(row) == 6 and np.isfinite(row[[0, 5]]).all():
            detail.update(elevation_m=round(float(row[5])), pressure_mb=round(float(row[0]), 1))
    return detail


def point(
    run: str, h: int, parameter: str, lat: float, lon: float, *, terrain: bool = False
) -> dict:
    source = reader(run, parameter, h)
    try:
        value = source.point(parameter, h, lat, lon)
        if value is None and (reason := terrain_gap(source, h, parameter, lat, lon)):
            if terrain:
                from pipeline.plains.pressure_display import estimate

                idx = source.cell_index(lat, lon)
                if idx is not None:
                    try:
                        value = estimate(source, h, parameter, idx)
                    except (OSError, ValueError, IndexError):
                        value = None
            if value is None:
                raise HTTPException(404, reason)
            value["above_mb"] = reason.get("above_mb")
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(404, "FART grid unavailable") from exc
    if value is None:
        raise HTTPException(404, "No grid data at this location for this run")
    scale = COLOR_SCALES[palette(parameter)]
    valid = datetime.strptime(run, "%Y%m%d%H") + timedelta(hours=h)
    if parameter in WINDS:
        value["speed_kt"] = round(value["value"] / (1.150779448 if scale["unit"] == "mph" else 1), 1)
    if parameter == "observed_altimeter_change_3h":
        value.update(period_hours=3, observation=True)
    if parameter in WINTER:
        value.update(period_hours=h if parameter in SNOW_TOTALS else WINTER[parameter])
    if parameter == "ceil" and value["value"] >= 12000:
        value["text"] = "12,000 ft or higher, or no ceiling"
        value["censored"] = True
    if parameter in ("base_echo", "reflectivity", "refl_1km") and value["value"] < 5:
        value["text"] = "No detectable echo"
    if parameter in RADAR_PRODUCTS:
        value.update(radar_motion_hours=h)
    elif parameter.startswith("echo_"):
        value.update(radius_km=20, minimum_cells=3)
        if parameter == "echo_p90":
            value["percentile"] = 90
            if value["value"] < 5:
                value["text"] = "P90 below 5 dBZ"
    if parameter in ("flash_40km", FLASH_ACTIVITY):
        value.update(period_minutes=10, radius_km=40)
        if parameter == FLASH_ACTIVITY:
            value["statistic"] = "expected_log1p_flash_count"
    return dict(
        **value,
        model=MODEL,
        run_id=run,
        fxx=h,
        horizon=source.horizon,
        valid_time=valid.strftime("%Y-%m-%dT%H:%MZ"),
        unit=scale["unit"],
        label=LABELS.get(parameter, scale["label"]),
        lat=round(lat, 5),
        lon=round(lon, 5),
    )


def sounding(run: str, h: int, lat: float, lon: float) -> dict:
    """Reconstruct the selected column from the published run."""
    from pipeline.plains.profiles import sounding as profile

    try:
        result = profile(reader(run, "cape", h), h, lat, lon)
    except (ValueError, KeyError, IndexError, OSError) as exc:
        raise HTTPException(404, "FART sounding unavailable") from exc
    if result is None:
        raise HTTPException(404, "No sounding at this location for this run")
    return result


@lru_cache(maxsize=48)
def _hours(run: str, idx: int, published: int) -> bytes:
    """Cache a few completed point timelines by cell and publication stamp."""
    from pipeline.plains.profiles import section

    source = reader(run, "temp_2m", 0)
    x, y = source.centers()
    lon, lat = float(x[idx]), float(y[idx])
    raw = source.series(TIMELINE, lat, lon, wind_direction=True)
    series = {}
    for key, data in raw.items():
        values = [None] * (source.ready + 1)
        for h, value in data:
            values[h] = value
        series[key] = values
    if any(key not in series or None in series[key] for key in ("temp_2m", "wind_speed", "dewpoint_2m")):
        raise ValueError("Incomplete surface time series")
    units = {k: "deg" if k == "wind_from" else COLOR_SCALES[palette(k)]["unit"] for k in series}
    if "precip_phase" in source.hours:
        from pipeline.plains import phase

        end = len(source.hours["precip_phase"])
        values = phase.lookup(
            source.folder, source.cells, idx, horizon=end, updating=source.ready < source.horizon
        )
        for name, prob in zip(phase.NAMES, values.T, strict=True):
            series["phase_" + name] = [None, *prob.tolist(), *([None] * (source.ready - end))]
            units["phase_" + name] = "%"
    return json.dumps(
        {
            "model": MODEL,
            "run_id": run,
            "init_time": datetime.strptime(run, "%Y%m%d%H").replace(tzinfo=UTC).isoformat(),
            "grid_lat": round(lat, 5),
            "grid_lon": round(lon, 5),
            "time_zone": source.zone(idx),
            "horizon": source.ready,
            "forecast_horizon": source.horizon,
            "is_complete": source.ready == source.horizon,
            "series": series,
            "units": units,
            "section": section(source, idx) if "cape" in source.hours else None,
        },
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


def timeline(run: str, lat: float, lon: float) -> Response:
    """Serve one location within the forecast area, including its terrain mask."""
    try:
        validate(run)
        source = reader(run, "temp_2m", 0)
        idx = source.cell_index(lat, lon)
        if idx is None:
            raise HTTPException(404, "Choose a location inside the forecast area for this run")
        published = (RENDERED_DIR / MODEL / run / "run_meta.json").stat().st_mtime_ns
        return Response(
            _hours(run, idx, published),
            media_type="application/json",
            headers={"Cache-Control": "no-store" if source.ready < source.horizon else "public, max-age=300"},
        )
    except (ValueError, KeyError, IndexError, OSError) as exc:
        raise HTTPException(404, "FART point forecast unavailable") from exc


def binary(run: str, h: int, parameter: str) -> Response:
    """Standard 32-byte grid header with the display grid's Web Mercator geometry."""
    source = reader(run, parameter, h)
    try:
        data = source.raster(parameter, h)
    except (ValueError, KeyError, OSError) as exc:
        raise HTTPException(404, "FART grid unavailable") from exc
    unit = COLOR_SCALES[palette(parameter)]["unit"]
    if parameter.startswith("temp_") and parameter.endswith("mb") and unit == "°F":
        data = (data - 32.0) / 1.8
        unit = "°C"
    header = struct.pack(
        "<IIffffff",
        source.width,
        source.height,
        source.bounds["south"],
        source.bounds["north"],
        source.bounds["west"],
        source.bounds["east"],
        float(np.nanmin(data)),
        float(np.nanmax(data)),
    )
    payload = gzip.compress(header + data.astype("<f4", copy=False).tobytes(), compresslevel=3)
    return Response(
        payload,
        media_type="application/octet-stream",
        headers={
            "Content-Encoding": "gzip",
            "X-Model": MODEL,
            "X-Run": run,
            "X-Fxx": str(h),
            "X-Param": parameter,
            "X-Grid-Shape": f"{source.width},{source.height}",
            "X-Grid-Projection": "EPSG:3857",
            "X-Grid-Unit": unit.replace("°", "deg").replace("⁻⁵", "^-5").replace("⁻¹", "^-1"),
            "Cache-Control": "public, max-age=300",
        },
    )
