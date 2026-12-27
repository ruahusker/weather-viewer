"""Develop or fade simulated echoes using the current FART issue only.

All texture is tied to the advected field already used in the r29 replay.
A conditional chance is a weather discriminator, not an observed state.
Changes do not feed either the next hour or the next cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from pipeline.plains import refl_gen
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_lifetime import predict
from scripts.fart_moisture import distribution, echo_tables
from scripts.fart_moisture.dry_wake import ease


def ramp(h: int) -> float:
    if not 13 <= h <= 60:
        raise ValueError("Outside F13–F60")
    u = min(1.0, max(0.0, (h - 15) / 9))
    return u * u * (3.0 - 2.0 * u)


def check(base: np.ndarray, result: np.ndarray, domain: np.ndarray) -> None:
    core = base >= 35.0
    if (
        result.shape != domain.shape
        or base.shape != domain.shape
        or domain.dtype != bool
        or not np.isfinite(result).all()
        or np.any((result < 5) & (result != refl_gen.CLEAR_DBZ))
        or np.any(result[~domain] != refl_gen.CLEAR_DBZ)
        or not np.array_equal(core, result >= 35)
        or not np.array_equal(base[core], result[core])
        # Keep the rounding margin on edits. An untouched control value
        # just below 35 is valid and must be preserved at F13–15.
        or np.any((result != base) & (~core) & (result >= 34.995))
    ):
        raise ValueError("Invalid echo map, domain or intense core")


def cap(x: np.ndarray, upper: np.ndarray, curve: float = 2.5) -> np.ndarray:
    return upper - np.logaddexp(0.0, curve * (upper - x)) / curve


@dataclass
class Frame:
    base: np.ndarray
    support: np.ndarray
    height: np.ndarray
    texture: np.ndarray
    probability: np.ndarray
    occurrence: np.ndarray
    intensity: np.ndarray
    formation: np.ndarray
    longevity: np.ndarray
    shade: np.ndarray

    @classmethod
    def make(
        cls,
        base: np.ndarray,
        support: np.ndarray,
        noise: np.ndarray,
        wx: np.ndarray,
        area: np.ndarray,
        conditional: np.ndarray,
    ) -> Frame:
        if (
            area.shape != (*support.shape, 8)
            or conditional.shape != area.shape
            or not np.isfinite(conditional).all()
            or not np.isfinite(area).all()
            or np.any(conditional < 0)
            or np.any(conditional > 1)
        ):
            raise ValueError("Invalid forecast likelihoods")
        values = distribution.Structure.prepare(support, noise, base, wx)
        p5, p20, _, _, q5, q20, _, _ = np.moveaxis(area, -1, 0)
        c5, c20, birth, grow, stay, arrival, deepen, survive = np.moveaxis(
            conditional, -1, 0
        )
        # The probabilities on the current 15 km grid describe area. The
        # separate conditional tasks decide how receptive the column is to
        # activity entering it, or to a weak echo intensifying.
        area20 = 0.75 * p20 + 0.25 * c20
        occ = (q20 - 0.15) / 1.17
        risk = 0.80 * area20 + 0.20 * occ
        new = 0.63 * np.tanh((0.55 * grow + 0.45 * deepen - 0.19) / 0.065)
        new += 0.37 * np.tanh((0.55 * birth + 0.45 * arrival - 0.041) / 0.022)
        life = np.tanh((0.32 * stay + 0.68 * survive - 0.605) / 0.093)
        weak = (
            0.50 * (0.85 * p5 + 0.15 * c5 - 0.407) / 0.064 + 0.50 * (q5 - 0.675) / 0.077
        )
        # A small-scale component retains filaments. Use wind-driven noise
        # and local weather contrasts, no independent noise for new rain.
        texture = (
            0.48 * values.band
            + 0.28 * values.small
            + 0.18 * values.medium
            + 0.06 * values.broad
        )
        detail = 0.18 * values.forcing + 0.09 * values.anomaly
        # Limit new cloud development where neither rain, high humidity
        # nor existing echoes offer much support.
        moisture = ease((np.nan_to_num(wx[..., 3], nan=60.0) - 40.0) / 42.0)
        supply = ease((values.rain - 0.045) / 0.17)
        cover = cv2.GaussianBlur(ease((values.sharp - 2.0) / 16.0), (0, 0), 4.0)
        shade = 1.0 - np.maximum(supply, np.maximum(0.66 * moisture, cover))
        return cls(
            base,
            support,
            values.sharp,
            texture + detail,
            risk,
            weak,
            area20,
            new,
            life,
            shade,
        )

    @classmethod
    def patch(
        cls,
        row: dict,
        net: predict.Model,
        development: bool,
        condition: np.ndarray | None = None,
    ) -> Frame:
        sample = Interpolation(row["coarse"], row["support"].shape, 4)
        if condition is None:
            condition = net.grid(
                echo_tables.diagnostic(row),
                sample,
                int(row["valid"]),
                predict.key(row, development),
            )
        return cls.make(
            row["reference"][0],
            row["support"],
            row["noise"].astype("f"),
            row["wx"].astype("f"),
            predict.expand(row["forecast"][1].astype("f"), sample),
            condition,
        )


@dataclass(frozen=True)
class Rule:
    # Threshold, maximum fractional development and dBZ erosion scale.
    threshold: float = 0.234
    ceiling: float = -0.48
    erosion: float = 8.0
    support: float = 0.192
    timing: float = 1.0
    fade: float = 1.0
    height: float = 1.0

    def __post_init__(self) -> None:
        if not (
            0.12 <= self.threshold <= 0.38
            and -1.8 <= self.ceiling <= 0.2
            and 0 <= self.erosion <= 17
            and 0.09 <= self.support <= 0.30
            and 0 <= self.timing <= 2
            and 0 <= self.fade <= 2
            and 0 <= self.height <= 2
        ):
            raise ValueError("Unphysical echo adjustment")

    def apply(self, f: Frame, h: int) -> np.ndarray:
        gain = ramp(h)
        if gain == 0.0:
            return f.base.copy()
        # Existing moderate echoes weaken in unsupported, short-lived
        # environments. A predicted survivor attenuates this loss.
        keep = (
            0.5
            + (f.intensity - self.support) / 0.142
            + 0.42 * self.timing * f.longevity
        )
        keep = ease(keep - 0.15 * f.shade)
        loss = self.erosion * (1.0 - keep)
        rise = self.height * keep * (0.5 + 0.5 * self.timing * f.formation)
        body = 1.0 - ease((f.height - 19.0) / 15.5)
        old = f.height + body * (rise - self.fade * loss)
        # Split the onset of moderate precipitation from its final extent.
        # Strong evidence allows a wider band, while uncertain air requires
        # a peak in the 3 km texture to develop an echo.
        low = 0.62 * f.formation + 0.38 * f.longevity
        threshold = (
            (f.probability - self.threshold) / 0.046
            + 0.53 * self.timing * low
            - 0.36 * f.shade
        )
        upper = self.ceiling + 0.17 * self.timing * low - 0.21 * f.shade
        moderate = cap(threshold, upper) + f.texture
        # Smoothly connect 5 and 20 dBZ. Avoid concentrations right on
        # the scoring threshold and allow isolated peaks to strengthen.
        fringe = (
            cap(f.occurrence + 0.30 * self.timing * low, 0.66 - 0.52 * f.shade)
            + f.texture
        )
        lower = np.maximum(fringe, moderate + 0.93)
        weak = 5.0 + 15.0 * lower / (lower - moderate)
        seed = np.where(moderate >= 0, 20.0 + 13.0 * np.tanh(0.62 * moderate), weak)
        reflectivity = np.maximum(old, seed)
        changed = f.height + gain * (reflectivity - f.height)
        output = np.where(
            f.support & (changed >= 5.0), np.minimum(changed, 34.94), refl_gen.CLEAR_DBZ
        ).astype("f")
        clean = refl_gen.despeckle_output_dbz(output)
        result = np.where(f.base >= 35, f.base, clean)
        check(f.base, result, f.support)
        return result


def options() -> dict[str, Rule]:
    current = Rule()
    return {
        "timed": current,
        "area": replace(current, timing=0.0),
        "protected": replace(
            current, threshold=0.246, erosion=6.0, support=0.169, ceiling=-0.59
        ),
        "selective": replace(
            current, erosion=10.0, support=0.214, timing=1.35, ceiling=-0.42
        ),
    }
