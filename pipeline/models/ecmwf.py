"""ECMWF IFS model constants and interface contract."""

MODEL_NAME = "ecmwf"
HOURS = (*range(0, 145, 3), *range(150, 361, 6))
SNOW_LEVELS = (1000, 925, 850, 700, 600, 500)


def get_run_fxx(run_hour: int) -> tuple[int, ...]:
    """IFS 00/12Z control forecasts switch to six-hour steps after day six."""
    return HOURS if run_hour in (0, 12) else ()


def is_extended_run(run_hour: int) -> bool:
    return run_hour in (0, 12)


def snow_lookback(hour: int, length: int = 12) -> list[int]:
    """Include the left endpoint needed to difference cumulative snowfall."""
    return [h for h in HOURS if hour - length <= h < hour]


# Herbie .idx search strings for partial GRIB download
PARAM_SEARCH_STRINGS = {
    "temp_2m":      ":2t:sfc:",
    "dewpoint_2m":  ":2d:sfc:",
    "ugrd_10m":     ":10u:sfc:",
    "vgrd_10m":     ":10v:sfc:",
    "mslp":         ":msl:sfc:",
    "precip":       ":tp:sfc:",
    "wind_gusts":   ":10fg[36]?:sfc:",
    "mucape":       ":mucape:sfc:",
    "cloud_cover":  ":tcc:sfc:",
    "pwat":         ":tcwv:sfc:",
    "snowfall":     ":sf:sfc:",
    "snow_depth":   ":sd:sfc:",
    "temp_850mb":   ":t:850:pl:",
    "temp_700mb":   ":t:700:pl:",
    "omega_700mb":  ":w:700:pl:",
    "temp_500mb":   ":t:500:pl:",
    "gh_700mb":     ":gh:700:pl:",
    "gh_500mb":     ":gh:500:pl:",
    "gh_850mb":     ":gh:850:pl:",
    "gh_300mb":     ":gh:300:pl:",
    "rh_700mb":     ":r:700:pl:",
    "rh_850mb":     ":r:850:pl:",
    "ugrd_850mb":   ":u:850:pl:",
    "vgrd_850mb":   ":v:850:pl:",
    "ugrd_500mb":   ":u:500:pl:",
    "vgrd_500mb":   ":v:500:pl:",
    "ugrd_300mb":   ":u:300:pl:",
    "vgrd_300mb":   ":v:300:pl:",
    # Additional inputs for the above-ground Kuchera profile.
    "surface_pressure": ":sp:sfc:",
}
for level in SNOW_LEVELS:
    PARAM_SEARCH_STRINGS.setdefault(f"temp_{level}mb", f":t:{level}:pl:")

PRS_SEARCH_STRINGS = {}

# cfgrib shortNames
GRIB_SHORTNAMES = {
    "temp_2m":      "2t",
    "dewpoint_2m":  "2d",
    "ugrd_10m":     "10u",
    "vgrd_10m":     "10v",
    "mslp":         "msl",
    "precip":       "tp",
    "wind_gusts":   "10fg",
    "mucape":       "mucape",
    "cloud_cover":  "tcc",
    "pwat":         "tcwv",
    "snowfall":     "sf",
    "snow_depth":   "sd",
    "temp_850mb":   "t",
    "temp_700mb":   "t",
    "omega_700mb":  "w",
    "temp_500mb":   "t",
    "gh_700mb":     "gh",
    "gh_500mb":     "gh",
    "gh_850mb":     "gh",
    "gh_300mb":     "gh",
    "rh_700mb":     "r",
    "rh_850mb":     "r",
    "ugrd_850mb":   "u",
    "vgrd_850mb":   "v",
    "ugrd_500mb":   "u",
    "vgrd_500mb":   "v",
    "ugrd_300mb":   "u",
    "vgrd_300mb":   "v",
}

LEVEL_TYPES = {
    "temp_2m":      {"typeOfLevel": "heightAboveGround"},
    "dewpoint_2m":  {"typeOfLevel": "heightAboveGround"},
    "ugrd_10m":     {"typeOfLevel": "heightAboveGround"},
    "vgrd_10m":     {"typeOfLevel": "heightAboveGround"},
    "mslp":         {"typeOfLevel": "meanSea"},
    "precip":       {"typeOfLevel": "surface"},
    "wind_gusts":   {"typeOfLevel": "heightAboveGround"},
    "mucape":       {"typeOfLevel": "mostUnstableParcel"},
    "cloud_cover":  {"typeOfLevel": "entireAtmosphere"},
    "pwat":         {"typeOfLevel": "entireAtmosphere"},
    "snowfall":     {"typeOfLevel": "surface"},
    "snow_depth":   {"typeOfLevel": "surface"},
    "temp_850mb":   {"typeOfLevel": "isobaricInhPa", "level": 850},
    "temp_700mb":   {"typeOfLevel": "isobaricInhPa", "level": 700},
    "omega_700mb":  {"typeOfLevel": "isobaricInhPa", "level": 700},
    "temp_500mb":   {"typeOfLevel": "isobaricInhPa", "level": 500},
    "gh_700mb":     {"typeOfLevel": "isobaricInhPa", "level": 700},
    "gh_500mb":     {"typeOfLevel": "isobaricInhPa", "level": 500},
    "gh_850mb":     {"typeOfLevel": "isobaricInhPa", "level": 850},
    "gh_300mb":     {"typeOfLevel": "isobaricInhPa", "level": 300},
    "rh_700mb":     {"typeOfLevel": "isobaricInhPa", "level": 700},
    "rh_850mb":     {"typeOfLevel": "isobaricInhPa", "level": 850},
    "ugrd_850mb":   {"typeOfLevel": "isobaricInhPa", "level": 850},
    "vgrd_850mb":   {"typeOfLevel": "isobaricInhPa", "level": 850},
    "ugrd_500mb":   {"typeOfLevel": "isobaricInhPa", "level": 500},
    "vgrd_500mb":   {"typeOfLevel": "isobaricInhPa", "level": 500},
    "ugrd_300mb":   {"typeOfLevel": "isobaricInhPa", "level": 300},
    "vgrd_300mb":   {"typeOfLevel": "isobaricInhPa", "level": 300},
}

# ECMWF open-data mirrors. The AWS bucket has answered nearly every request
# with S3 "SlowDown" 503s since 2026-11-16; Google serves the same files.
SOURCES_PRIORITY = ["google", "aws", "ecmwf"]

# Derived (computed from u/v components)
DERIVED_PARAMS = {
    "wind_speed":   ("ugrd_10m", "vgrd_10m"),
    "wind_850mb":   ("ugrd_850mb", "vgrd_850mb"),
    "wind_500mb":   ("ugrd_500mb", "vgrd_500mb"),
    "wind_300mb":   ("ugrd_300mb", "vgrd_300mb"),
}

COMPOSITE_PARAMS = {}
