"""Publication area and lead time for a Plains forecast process.

Web readers resolve the area from each run, including runs from before expansion.
"""

from __future__ import annotations

import os
from pathlib import Path

REGIONAL_STATES = ("NE", "IA", "KS", "MO")
LOWER_48 = (
    "AL",
    "AZ",
    "AR",
    "CA",
    "CO",
    "CT",
    "DE",
    "DC",
    "FL",
    "GA",
    "ID",
    "IL",
    "IN",
    "IA",
    "KS",
    "KY",
    "LA",
    "ME",
    "MD",
    "MA",
    "MI",
    "MN",
    "MS",
    "MO",
    "MT",
    "NE",
    "NV",
    "NH",
    "NJ",
    "NM",
    "NY",
    "NC",
    "ND",
    "OH",
    "OK",
    "OR",
    "PA",
    "RI",
    "SC",
    "SD",
    "TN",
    "TX",
    "UT",
    "VT",
    "VA",
    "WA",
    "WV",
    "WI",
    "WY",
)
BASE = Path(__file__).resolve().parents[2] / "data" / "plains"
MODE = os.environ.get("WX_PLAINS_DOMAIN", "regional")
if MODE not in {"regional", "conus"}:
    raise ValueError("Unrecognized forecast area")
NATIONAL = MODE == "conus"
# Publication can use a larger map without changing the frozen training
# stations or the grid version of older, still-selectable forecasts.
EXTENDED = NATIONAL and os.environ.get("WX_PLAINS_EXTENDED") == "1"
STATES = LOWER_48 if NATIONAL else REGIONAL_STATES
ROOT = BASE / "conus" if NATIONAL else BASE
# The longer model runs in its own process. Existing releases and the hourly
# specialist networks retain their original, independently verified time axes.
HORIZON = int(os.getenv("WX_PLAINS_CORE_HOURS", "60")) if NATIONAL else 48
if NATIONAL and HORIZON not in (60, 84):
    raise ValueError("Unsupported national network forecast length")

# Small states share verification regions with neighboring states.
REGIONS = (
    "WA OR CA NV",
    "ID MT WY CO UT",
    "AZ NM TX OK",
    "ND SD NE KS IA MO",
    "MN WI MI IL IN OH",
    "AR LA MS AL TN KY",
    "GA FL SC NC",
    "VA WV MD DE DC NJ PA",
    "NY VT ME NH CT MA RI",
)
