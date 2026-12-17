"""NOAA AIGFS six-hour forecasts and required pressure-level records."""
from pathlib import Path

import eccodes

RUN_HOURS = (0, 6, 12, 18)
SNOW_LEVELS = (500, 600, 700, 850, 925, 1000)
PRESSURE_LEVELS = {
    "gh": ("HGT", (300, *SNOW_LEVELS)),
    "temp": ("TMP", SNOW_LEVELS),
    "wind_u": ("UGRD", (300, 500, 850)),
    "wind_v": ("VGRD", (300, 500, 850)),
    "omega": ("VVEL", (700,)),
}
PARAM_SEARCH_STRINGS = {
    f"{param}_{level}mb": f":{name}:{level} mb:"
    for param, (name, levels) in PRESSURE_LEVELS.items() for level in levels
}


def get_run_fxx(run_hour: int) -> tuple[int, ...]:
    return tuple(range(0, 385, 6)) if run_hour in RUN_HOURS else ()


def snow_lookback(hour: int, length: int = 12) -> list[int]:
    """Include the initial profile of each six-hour interval."""
    return list(range(max(0, hour - length), hour, 6))


def terrain_path(directory: Path, run: str) -> Path:
    return directory / f"aigfs_{run[:8]}_{run[8:]}_f000.terrain.grib2"


def validate_terrain(gid: int, run: str) -> None:
    """Accept only a complete analysis surface height for this model cycle."""
    get = eccodes.codes_get
    if (get(gid, "shortName") != "orog" or get(gid, "units") != "m"
            or get(gid, "dataDate") != int(run[:8]) or get(gid, "dataTime") != int(run[8:]) * 100
            or get(gid, "endStep") != 0 or get(gid, "numberOfMissing")):
        raise ValueError("Invalid AIGFS terrain reference")
