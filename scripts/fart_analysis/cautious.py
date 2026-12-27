"""A smaller rain expansion to test tolerance to changes in weather mix.

Do not choose the largest score. Compare both with and without the column
term under a stricter rain requirement and a weaker amplitude. Keep the
original approach in the comparison archive for an honest transfer check.
"""

from __future__ import annotations

from scripts.fart_analysis import growth

weather = growth.weather


def candidates() -> dict[str, growth.Rule]:
    return {
        "rain_margin": growth.Rule("rain", 0.14, 0.15, 0.04, 2.5),
        "water_margin": growth.Rule("columns", 0.14, 0.15, 0.04, 2.5),
        "rain_soft": growth.Rule("rain", 0.135, 0.15, 0.04, 2.0, 0.90),
        "water_soft": growth.Rule("columns", 0.135, 0.15, 0.04, 2.0, 0.90),
    }
