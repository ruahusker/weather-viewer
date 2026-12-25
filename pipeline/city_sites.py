"""Static locations for the map labels shared by forecast viewers."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

# Start with the regional reference cities used by the WX Viewer labels.
# More densely spaced locations are shown as the map allows.
CITIES = (
    ("Lincoln", 40.81, -96.70),
    ("Omaha", 41.26, -95.93),
    ("Kansas City", 39.10, -94.58),
    ("Des Moines", 41.59, -93.62),
    ("Wichita", 37.69, -97.34),
    ("North Platte", 41.14, -100.76),
    ("St. Louis", 38.6270, -90.1994),
    ("Springfield", 37.2089, -93.2923),
    ("Cedar Rapids", 41.9779, -91.6656),
    ("Grand Island", 40.9264, -98.3420),
    ("Scottsbluff", 41.8666, -103.6672),
    ("Dodge City", 37.7528, -100.0171),
    ("Mason City", 43.1536, -93.2010),
    ("Sioux City", 42.4997, -96.4003),
    ("Topeka", 39.0473, -95.6752),
    ("Salina", 38.8403, -97.6114),
    ("Columbia", 38.9517, -92.3341),
    ("Kearney", 40.6995, -99.0815),
    ("Norfolk", 41.9570, -97.4351),
    ("Kirksville", 40.1948, -92.5833),
    ("Hays", 38.8792, -99.3268),
    ("Colby", 39.3958, -101.0524),
    ("Garden City", 37.9717, -100.8727),
    ("Davenport", 41.5236, -90.5776),
    ("Jefferson City", 38.5767, -92.1735),
    ("Columbus", 41.4303, -97.3684),
    ("Council Bluffs", 41.2619, -95.8608),
)


@lru_cache(maxsize=1)
def national_cities() -> tuple[tuple[str, float, float], ...]:
    """Keep the original map order for zoom-dependent label placement."""
    path = Path(__file__).parent / "plains" / "reference-cities.json"
    reference = json.loads(path.read_text())
    return tuple(dict.fromkeys([*(tuple(site) for site in reference), *CITIES]))
