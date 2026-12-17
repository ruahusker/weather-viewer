"""REFS (RRFS Ensemble Forecast System) CONUS ensemble products.

Replaced HREF on 2026-11-03 (NWS SCN 26-47/26-48). Same product families as
HREF (mean, prob, pmmn), so field definitions are shared with href.py.
Runs: 00Z, 06Z, 12Z, 18Z. Forecast hours 1-60.
Downloaded from NOMADS by refs_downloader.py (Herbie has no REFS template).
"""

from .href import (
    COMPOSITE_PARAMS,
    DERIVED_PARAMS,
    GRIB_SHORTNAMES,
    LEVEL_TYPES,
    PROBABILITY_PARAMS,
)
from .href import MEAN_PARAM_SEARCH_STRINGS as _HREF_MEAN
from .href import PMMN_PARAM_SEARCH_STRINGS as _HREF_PMMN
from .href import PROB_PARAM_SEARCH_STRINGS as _HREF_PROB

MODEL_NAME = "refs"
DISPLAY_NAME = "REFS Ensemble"

RUN_TIMES = [0, 6, 12, 18]
RESOLUTION_KM = 3


def get_run_fxx(run_hour: int) -> range:
    """REFS conus ensemble products run f001-f060 on synoptic cycles."""
    if run_hour in RUN_TIMES:
        return range(1, 61)
    return range(0)


# REFS mean has no 700 mb VVEL (HREF did). Precip windows are filtered to the
# 1-hour bucket by refs_downloader.
MEAN_PARAM_SEARCH_STRINGS = {k: v for k, v in _HREF_MEAN.items() if k != "omega_700mb"}
PROB_PARAM_SEARCH_STRINGS = dict(_HREF_PROB)
PMMN_PARAM_SEARCH_STRINGS = dict(_HREF_PMMN)

PARAM_SEARCH_STRINGS = {
    **MEAN_PARAM_SEARCH_STRINGS,
    **PROB_PARAM_SEARCH_STRINGS,
    **PMMN_PARAM_SEARCH_STRINGS,
}

SOURCES_PRIORITY = ["nomads"]

__all__ = [
    "COMPOSITE_PARAMS", "DERIVED_PARAMS", "GRIB_SHORTNAMES", "LEVEL_TYPES",
    "PROBABILITY_PARAMS", "MEAN_PARAM_SEARCH_STRINGS", "PROB_PARAM_SEARCH_STRINGS",
    "PMMN_PARAM_SEARCH_STRINGS", "PARAM_SEARCH_STRINGS", "SOURCES_PRIORITY",
    "get_run_fxx",
]
