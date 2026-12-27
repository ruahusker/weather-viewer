"""Require humid air to feed growth, and let unsupported rain decay.

Use two continuous tests. The first changes the additional rain supplied
by FART. The second weakens the least supported existing moderate echoes.
Both can be disabled for an ablation. No verifying radar enters either test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.fart_analysis import growth
from scripts.fart_analysis.growth import Evidence, smooth
from scripts.fart_lifetime.render import check, ramp

weather = growth.weather


@dataclass(frozen=True)
class Rule:
    threshold: float
    dry: float
    supply: float
    surrounding: float
    convection: float = 2.5
    light: float = 0.58

    def apply(self, e: Evidence) -> np.ndarray:
        x = e.original
        gain = ramp(e.lead)
        if gain == 0:
            return x.copy()
        # Combine evidence across networks. Support is limited where both
        # the probability of a broad echo and the gauge forecast are small.
        amount = e.opportunity("columns")
        necessary = smooth((0.153 - amount) / 0.095)
        low = smooth((0.235 - e.area) / 0.123)
        dry = necessary * (0.25 + 0.75 * low)
        storm = smooth((e.thunder - 0.012) / 0.055) * smooth((0.20 - e.gauge) / 0.17)
        loss = np.maximum(self.dry * dry, self.convection * storm)
        echo = np.maximum(x, 0)
        old = echo - loss * smooth((35.0 - x) / 10.0) * smooth(x / 12.0)
        # Suppress unsupported growth in dry columns and isolated pixels.
        water = np.tanh(17.0 * (e.humid - 0.118))
        near = np.tanh(22.0 * (e.used - 0.026))
        signal = (
            amount
            + 0.04 * np.tanh(8.0 * e.trend)
            + self.supply * water
            + self.surrounding * near
        )
        demand = 0.15 * smooth((e.used - 0.02) / 0.30)
        gate = smooth((signal - self.threshold + 0.065 - demand) / 0.115)
        seed = np.maximum(0, e.potential)
        seed = np.minimum(seed, 28.0) + 6.8 * np.tanh(np.maximum(seed - 28.0, 0) / 6.8)
        extra = gate * seed
        # Taper the faint fringe continuously, preserving all >=20 decisions.
        extra = extra * (1 - self.light * smooth((20 - extra) / 14))
        adjusted = np.maximum(old, extra)
        out = echo + gain * (adjusted - echo)
        result = np.where(
            e.mask & (out >= growth.gen.MIN_DBZ), out, growth.gen.CLEAR_DBZ
        ).astype("f")
        result[x >= 34.98] = x[x >= 34.98]
        check(x, result, e.mask)
        return result


def candidates() -> dict[str, Rule]:
    return {
        "fringe": Rule(0.125, 0, 0, 0),
        "decay": Rule(0.125, 4, 0, 0),
        "vapor": Rule(0.125, 4, 0.045, 0),
        "near": Rule(0.125, 4, 0, 0.039),
        "both": Rule(0.125, 4, 0.045, 0.039),
        "moderate": Rule(0.135, 2.5, 0.035, 0.025),
        "more": Rule(0.117, 5.5, 0.06, 0.04),
    }
