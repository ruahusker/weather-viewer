"""NWS National Blend of Models, 2.5 km CONUS Core and QMD guidance.

Match the complete wgrib2 descriptor, including level, statistic and time
window. A probability of an accumulation is already expressed in percent.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import re

CORE_HOURS = (*range(1, 49), *range(51, 193, 3), *range(198, 265, 6))
SURFACE = "surface"
TWO = "2 m above ground"
TEN = "10 m above ground"
COLUMN = "entire atmosphere (considered as a single layer)"


@dataclass(frozen=True)
class Product:
    variable: str
    level: str
    style: str
    label: str = ""
    hours: int = 0
    statistic: str = ""
    source: str = "core"
    operation: str = "acc"


PRODUCTS = {
    "temp_2m": Product("TMP", TWO, "temp_2m"),
    "dewpoint_2m": Product("DPT", TWO, "dewpoint_2m"),
    "rh_2m": Product("RH", TWO, "rh_2m"),
    "apparent_temp": Product("APTMP", TWO, "temp_2m", "Apparent Temperature"),
    "wind_speed": Product("WIND", TEN, "wind_speed"),
    "wind_gusts": Product("GUST", TEN, "wind_gusts"),
    "cloud_cover": Product("TCDC", SURFACE, "cloud_cover"),
    "visibility": Product("VIS", SURFACE, "visibility"),
    "ceil": Product("CEIL", "cloud ceiling", "ceil"),
    "pwat": Product("PWAT", COLUMN, "pwat"),
    "cape": Product("CAPE", SURFACE, "cape"),
    "echo_tops": Product("RETOP", "cloud top", "echo_tops"),
    "vil": Product("VIL", "entire atmosphere", "vil"),
    "max_refl_1km": Product("MAXREF", "1000 m above ground", "refl_1km",
                            "1h Maximum 1 km Reflectivity", 1, operation="max"),
    "precip": Product("APCP", SURFACE, "precip", hours=1),
    "precip_6h": Product("APCP", SURFACE, "precip_6h", hours=6),
    "precip_12h": Product("APCP", SURFACE, "precip_12h", hours=12, source="qmd"),
    "snow_depth": Product("SNOD", SURFACE, "snow_depth"),
    "snow_1h": Product("ASNOW", SURFACE, "kuchera_6hr", "1h Snowfall", 1),
    "snow_6h": Product("ASNOW", SURFACE, "kuchera_6hr", "6h Snowfall", 6),
    "snow_12h": Product("ASNOW", SURFACE, "kuchera_12hr", "12h Snowfall", 12, source="derived"),
    "snow_ratio": Product("SNOWLR", SURFACE, "snow_ratio"),
    "snow_level": Product("SNOWLVL", "0 m above mean sea level", "frzlvl", "Snow Level MSL"),
}


def _probability(variable: str, label: str, hours: int, stat: str,
                 level: str = SURFACE, source: str = "core") -> Product:
    return Product(variable, level, "precip_probability", label, hours, stat, source)


PRODUCTS.update({
    "pop_1h": _probability("APCP", "1h Precip > 0.01 in", 1, "prob >0.254"),
    "pop_6h": _probability("APCP", "6h Precip > 0.01 in", 6, "prob >0.254"),
    "pop_12h": _probability("APCP", "12h Precip > 0.01 in", 12, "prob >0.254"),
    "rain_6h_gt1": _probability("APCP", "6h Precip > 1 in", 6, "prob >25.4", source="qmd"),
    "thunder_1h": _probability("TSTM", "1h Thunderstorms", 1, "probability forecast"),
    "thunder_6h": _probability("TSTM", "6h Thunderstorms", 6, "probability forecast"),
    "snow_6h_gt1": _probability("ASNOW", "6h Snow > 1 in", 6, "prob >0.0254"),
    "snow_6h_gt4": _probability("ASNOW", "6h Snow > 4 in", 6, "prob >0.1016"),
    "ice_6h_gt025": _probability("FICEAC", "6h Ice > 0.25 in", 6, "prob >6.35"),
    "ceiling_lt1000": _probability("CEIL", "Ceiling < 1,000 ft", 0, "prob <304.8", "cloud ceiling"),
    "visibility_lt3": _probability("VIS", "Visibility < 3 mi", 0, "prob <4828.03"),
})
for _param, _name, _source in (
    ("temp_2m", "2 m Temperature", "qmd"), ("wind_gusts", "10 m Gust", "qmd"),
    ("precip_6h", "6h Precip", "qmd"), ("snow_6h", "6h Snow", "core"),
    ("cape", "SBCAPE", "core"),
):
    _base = PRODUCTS[_param]
    for _p in (10, 50, 90):
        PRODUCTS[f"{_param}_p{_p}"] = Product(
            _base.variable, _base.level, _base.style, f"{_name} · P{_p}",
            _base.hours, f"{_p}% level", _source,
        )

_DIRECTION = Product("WDIR", TEN, "")
_RECORDS = {(v.source, v.variable, v.level, v.hours, v.operation, v.statistic): k
            for k, v in {**PRODUCTS, "_direction": _DIRECTION}.items()}


def register_scales(scales: dict) -> None:
    """Keep legends identical to the base product without inheriting its title."""
    for key, spec in PRODUCTS.items():
        if key == spec.style:
            continue
        base = scales[spec.style]
        prefix = "Probability · " if spec.style == "precip_probability" else ""
        scales[key] = {**base, "style_param": spec.style, "label": f"{prefix}{spec.label} ({base['unit']})"}


def inventory(text: str, run: str, hour: int, source: str) -> dict[str, tuple[int, int | None]]:
    """Return exact inclusive byte ranges. Never select an ambiguous duplicate."""
    rows = [s.split(":") for s in text.splitlines() if s.strip()]
    offsets = [int(row[1]) for row in rows]
    result = {}
    for i, row in enumerate(rows):
        if len(row) < 7 or row[2] != f"d={run}" or (i and offsets[i] <= offsets[i-1]):
            raise ValueError("Unexpected NBM index")
        match = re.fullmatch(r"(?:(\d+)-)?(\d+) (hour|day) (?:([a-z]+) )?fcst", row[5])
        # Percentiles on NBM snow use the interval form "acc@(fcst,dt=...),missing=0".
        if not match:
            match = re.fullmatch(r"(\d+)-(\d+) (hour|day) (acc)@\(fcst,dt=\d+ hour\),missing=0", row[5])
        if not match:
            continue
        first, last, unit, operation = match.groups()
        factor = 24 if unit == "day" else 1
        if int(last)*factor != hour or bool(first) != bool(operation):
            continue
        duration = hour - int(first)*factor if first else 0
        param = _RECORDS.get((source, row[3], row[4], duration, operation or "acc", row[6]))
        if not param:
            continue
        if param in result:
            raise ValueError(f"Duplicate {param} at F{hour}")
        result[param] = offsets[i], offsets[i+1]-1 if i+1 < len(rows) else None
    return result


def cache_path(root: Path, run: str, hour: int, key: str) -> Path:
    # The derived 12 h amount uses the ending 6 h record and its predecessor.
    if key == "snow_12h":
        key = "snow_6h"
    return root / "nbm" / run / f"nbm_{run[:8]}_{run[8:]}_f{hour:03d}_{key}.grib2"


def decode(path: Path, param: str, hour: int) -> dict:
    """Decode the same single-message file for both native probes and overlays."""
    import eccodes
    import numpy as np
    from pipeline.processor import _extract_field

    if param == "snow_12h":
        if hour < 12 or hour % 6:
            raise ValueError("Expected a full 12 h interval ending on a 6 h boundary")
        previous = cache_path(path.parents[2], path.parent.name, hour - 6, "snow_6h")
        later = decode(path, "snow_6h", hour)
        earlier = decode(previous, "snow_6h", hour - 6)
        if not all(np.array_equal(later[k], earlier[k]) for k in ("lat", "lon")):
            raise ValueError("Mismatched NBM snowfall grids")
        return {**later, "data": earlier["data"] + later["data"], "start_step": hour - 12}
    spec = PRODUCTS[param] if param != "_direction" else _DIRECTION
    with path.open("rb") as stream:
        gid = eccodes.codes_grib_new_from_file(stream)
        if gid is None:
            raise ValueError("Empty NBM message")
        try:
            field = _extract_field(gid)
        finally:
            eccodes.codes_release(gid)
    if field.valid_time != datetime.strptime(path.parent.name, "%Y%m%d%H") + timedelta(hours=hour):
        raise ValueError("NBM valid time mismatch")
    data = field.values
    # Some local-use fields have numeric missing codes without a bitmap.
    if spec.variable in ("CEIL", "RETOP") and spec.style != "precip_probability":
        data[data >= 80000] = np.nan
    elif spec.variable not in ("CAPE", "VIS", "SNOWLVL"):
        data[data == 9999] = np.nan
    if spec.style == "precip_probability":
        data[(data < 0) | (data > 100)] = np.nan
    elif spec.variable == "CAPE":
        # Minor negative values occur at the low end of packed CAPE percentiles.
        np.maximum(data, 0, out=data)
    elif spec.variable in ("TMP", "DPT", "APTMP"):
        data -= 273.15
        data *= 1.8
        data += 32
    elif spec.variable in ("WIND", "GUST"):
        data *= 2.23693629
    elif spec.variable in ("APCP", "PWAT"):
        data /= 25.4
    elif spec.variable in ("SNOD", "ASNOW"):
        data /= .0254
    elif spec.variable in ("CEIL", "SNOWLVL", "RETOP"):
        data /= .3048
    elif spec.variable == "VIS":
        data /= 1609.344
    lon = field.lon
    result = {"data": data, "lat": field.lat, "lon": np.where(lon > 180, lon - 360, lon)}
    if spec.variable == "ASNOW" and spec.hours and field.start_step != hour - spec.hours:
        raise ValueError("NBM accumulation interval mismatch")
    if spec.hours:
        result["start_step"] = hour - spec.hours
    if param in ("wind_speed", "wind_gusts"):
        direction = decode(path.with_name(path.name.replace(param, "_direction")), "_direction", hour)
        angle = np.deg2rad(direction["data"])
        result.update(u=-data*np.sin(angle), v=-data*np.cos(angle), rotation=None)
    return result
