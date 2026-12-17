"""ECMWF AIFS Single, publicly available every six hours through day 15."""
from . import ecmwf

MODEL_NAME = "aifs"
RUN_HOURS = (0, 6, 12, 18)
HOURS = tuple(range(0, 361, 6))


def get_run_fxx(run_hour: int) -> tuple[int, ...]:
    return HOURS if run_hour in RUN_HOURS else ()


def is_extended_run(run_hour: int) -> bool:
    return run_hour in RUN_HOURS


def snow_lookback(hour: int, length: int = 12) -> list[int]:
    return [h for h in HOURS if hour - length <= h < hour]


PARAM_SEARCH_STRINGS = {
    key: pattern for key, pattern in ecmwf.PARAM_SEARCH_STRINGS.items()
    if key not in {"wind_gusts", "mucape", "pwat", "snow_depth", "rh_700mb", "rh_850mb"}
}
DERIVED_PARAMS = ecmwf.DERIVED_PARAMS
