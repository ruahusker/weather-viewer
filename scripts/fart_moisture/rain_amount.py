"""Private tests for consistent FART rain amounts and hourly probabilities.

Work in inches with probabilities on [0,1]. The amount is the expected rain,
not a deterministic yes/no flag. An expectation cannot be below the sum of
disjoint exceedance bins times each bin's minimum depth.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def bounds(
    p: np.ndarray, t: np.ndarray, f: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Bounds given probabilities for 0.01, 0.10 and 0.50 inches. Cap at 8 inches."""
    return 0.01 * p + 0.09 * t + 0.40 * f, 0.01 * (1 - p) + 0.10 * (p - t) + 0.50 * (
        t - f
    ) + 8.0 * f


@dataclass(frozen=True)
class Choice:
    tail: float = 0.0
    half: float = 0.0
    expected: float = 0.0
    late: float = 0.0
    ungated: float = 0.0
    late_scale: float = 1.0
    scale: float = 1.0
    relax: float = 0.0
    potential: float = 0.0
    recovery: float = 0.0
    correction: float = 0.0
    focus: float = 0.0
    heavy: float = 0.0
    attenuate: float = 0.0
    likelihood: float = 0.0
    late_tenth: float = 0.0
    release: bool = False

    def __post_init__(self) -> None:
        if (
            not all(
                0 <= v <= 1
                for v in (
                    self.tail,
                    self.half,
                    self.expected,
                    self.late,
                    self.ungated,
                    self.relax,
                    self.potential,
                    self.recovery,
                    self.correction,
                    self.focus,
                    self.heavy,
                    self.attenuate,
                    self.likelihood,
                    self.late_tenth,
                )
            )
            or max(self.late, self.expected) + self.ungated > 1
            or not (0.5 <= self.scale <= 1.5 and 0.5 <= self.late_scale <= 1.5)
        ):
            raise ValueError("Invalid rain blend")

    def predict(
        self,
        h: np.ndarray,
        p: np.ndarray,
        tenth: np.ndarray,
        half: np.ndarray,
        amount: np.ndarray,
        q_tenth: np.ndarray,
        q_half: np.ndarray,
        expected: np.ndarray,
        lower_sum: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.release:
            return amount, tenth, half
        # Keep the public pop and phase. Shrink the two higher thresholds
        # separately and project onto the physically ordered probabilities.
        t = np.minimum(p, tenth + self.tail * (q_tenth - tenth))
        f = np.minimum(t, half + self.half * (q_half - half))
        r = np.clip((np.asarray(h, dtype="f") - 6) / 48, 0, 1)
        blend = self.expected + r * (self.late - self.expected)
        q = amount + blend * (expected - amount) + self.ungated * (lower_sum - amount)
        q = q * (self.scale + r * (self.late_scale - self.scale))
        if self.correction:
            # Compare with a distribution mean that does not erase the dry
            # probability mass. Dampen unsupported traces progressively.
            mass = lower_sum * 1.375
            support = (p / (p + 0.056)).clip(0.0, 1.0)
            evidence = (t / (p + 0.002)).clip(0.0, 0.4)
            support += self.likelihood * (np.clip(4.0 * evidence, 0.0, 1.0) - support)
            mean = mass * (1.0 + self.heavy * (support - 0.59))
            if self.focus:
                mean *= 1.0 - self.focus * (1.0 - support) ** 2
            if self.attenuate:
                mean *= 1.0 - self.attenuate * (1.0 - np.minimum(p / 0.15, 1.0)) ** 2
            q += self.correction * (mean - q)
        if self.late_tenth:
            # The two FART estimates differ most for
            # weak events late in the run. Keep the P(0.01) boundary.
            t = np.minimum(p, t * (1.0 + self.late_tenth * (0.04 + 0.12 * r)))
            f = np.minimum(t, f * (1.0 + self.late_tenth * 0.06))
        if self.potential or self.recovery:
            # Give more support to hours with independent evidence for
            # accumulating precipitation, without a discontinuous switch.
            wet = p / (p + 0.09)
            q += self.potential * wet * (1.36 * lower_sum - q)
            q += self.recovery * r * wet * np.maximum(0, expected - q)
        if self.relax:
            # Move both tails toward the bound for this expected amount.
            # The limit is common to avoid inverting the event hierarchy.
            scale = np.clip(
                (q - 0.01 * p) / np.maximum(1.0e-8, 0.09 * t + 0.40 * f), 0, 1
            )
            factor = 1 - self.relax * (1 - scale)
            t = t * factor
            f = f * factor
        lo, hi = bounds(p, t, f)
        return np.clip(q, lo, hi), t, f


DEV = {
    "r28a": Choice(release=True),
    "bounds": Choice(),
    "dist": Choice(tail=0.8, half=0.5),
    "constrain": Choice(tail=0.75, half=0.4, relax=1.0),
    "mid": Choice(tail=0.75, half=0.4, relax=0.4, potential=0.24),
    "cautious": Choice(
        tail=0.75,
        half=0.4,
        relax=0.7,
        expected=0.16,
        late=0.17,
        scale=0.96,
        late_scale=1.03,
    ),
    "selective": Choice(
        tail=0.75,
        half=0.4,
        relax=0.23,
        expected=0.12,
        late=0.16,
        scale=1.0,
        late_scale=1.1,
        potential=0.32,
    ),
    "damped": Choice(
        tail=0.75, half=0.4, relax=0.15, late_scale=1.22, scale=0.95, potential=0.69
    ),
    "recover": Choice(tail=0.75, half=0.4, relax=0.2, potential=0.6, recovery=0.8),
    "physical": Choice(tail=0.75, half=0.4, late=0.20, potential=0.80),
    "full": Choice(tail=0.75, half=0.4, expected=1.0, late=1.0),
    "ungated": Choice(tail=0.8, half=0.5, ungated=1, scale=1.36, late_scale=1.42),
}

ALTERNATIVES = {
    "r28a": DEV["r28a"],
    "floor": Choice(),
    "blend": Choice(tail=0.8, half=0.5, late_tenth=1.0),
    "mean": Choice(tail=0.8, half=0.5, late_tenth=1.0, correction=1.0),
    "mixed": Choice(tail=0.8, half=0.5, late_tenth=1.0, correction=0.54),
    "peak": Choice(
        tail=0.8, half=0.5, late_tenth=1.0, correction=1.0, heavy=0.32, focus=0.62
    ),
    "moderate": Choice(tail=0.8, half=0.5, late_tenth=1.0, correction=1.0, focus=0.45),
    "traces": Choice(
        tail=0.8, half=0.5, late_tenth=1.0, correction=1.0, heavy=0.22, attenuate=0.8
    ),
    "deep": Choice(
        tail=0.8,
        half=0.5,
        late_tenth=1.0,
        correction=1.0,
        focus=0.28,
        heavy=0.28,
        likelihood=0.38,
    ),
    "ridge": Choice(
        tail=0.8,
        half=0.5,
        late_tenth=1.0,
        correction=0.45,
        heavy=0.24,
        focus=0.84,
        attenuate=0.5,
        relax=0.5,
    ),
    "cap": Choice(
        tail=0.8,
        half=0.5,
        late_tenth=1.0,
        correction=0.95,
        focus=0.88,
        attenuate=0.9,
        relax=0.7,
    ),
}
