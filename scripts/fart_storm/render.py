"""Translate storm probabilities into a new, localized prior *before* sampling.

Nothing in this module can see radar measurements. The original generator stays
frozen. The safety blend never creates an echo that neither realization drew.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import replay
from scripts.fart_storm import network, reference, targets, weather


@dataclass(frozen=True)
class Recipe:
    rise: float = 0.16
    span: float = 0.14
    lift: float = 0.90
    cut: float = 0.075
    fade: float = 0.42
    trend: float = 0.55
    margin: float = 0.10
    start: int = 16
    ramp: int = 6
    power: float = 0.0
    weak_weight: float = 0.0
    inhibit_supported: float = 0.0

    def validate(self) -> None:
        if not all(np.isfinite(v) for v in asdict(self).values()) or not (
            0.05 <= self.rise <= 0.60
            and 0.035 <= self.span <= 0.40
            and 0 <= self.lift <= 1
            and 0.005 <= self.cut < self.rise
            and 0 <= self.fade <= 1
            and -1 <= self.trend <= 2
            and 0 <= self.margin <= 0.5
            and 16 <= self.start <= 60
            and 1 <= self.ramp <= 12
            and 0 <= self.power <= 4
            and 0 <= self.weak_weight <= 0.5
            and 0 <= self.inhibit_supported <= 1
        ):
            raise ValueError("Invalid conditioning recipe")


def smooth(x: np.ndarray | float) -> np.ndarray | float:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def expand(p: np.ndarray, mask: np.ndarray, at: tuple[int, int]) -> np.ndarray:
    """Bilinear interpolation in true grid coordinates, with no off-domain dilution."""
    if (
        p.shape != (64, 64, len(network.NAMES))
        or mask.shape != (128, 128)
        or mask.dtype != bool
        or not np.isfinite(p).all()
    ):
        raise ValueError("Invalid probabilities or support")
    ok = mask[weather.lattice(at)].astype("f")
    pos = targets.coarse_positions(at)

    def sample(a: np.ndarray) -> np.ndarray:
        return cv2.remap(
            a, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    w = sample(ok)
    x = sample(p.astype("f") * ok[..., None]) / np.maximum(w[..., None], 0.01)
    x[~mask | (w < 0.25)] = 0
    return x


def forcing(a: np.ndarray, valid: np.ndarray, h: int, recipe: Recipe) -> tuple:
    """Only open new support at high forecast confidence. Do not use a PoP veto."""
    if a.shape[-1] != len(network.NAMES) or not 13 <= h <= 60:
        raise ValueError("Wrong storm guidance")
    recipe.validate()
    (
        weak,
        wet,
        core,
        intensity,
        enter,
        strengthen,
        _,
        leave,
        formation,
        growth,
        _,
        exit_,
    ) = np.moveaxis(a[..., :12], -1, 0)
    # Net change over land and change following the wind separate new
    # development from simple movement of an existing echo.
    local = enter + strengthen - leave
    upstream = formation + growth - exit_
    tendency = np.clip(0.55 * local + 0.45 * upstream, -0.15, 0.15)
    # A relative local peak can preserve a narrow band within a broad wet area.
    surrounding = cv2.GaussianBlur(wet, (0, 0), 6.0)
    if recipe.power:
        # Avoid treating holes in support near the coast as adjacent dry air.
        area = cv2.GaussianBlur((valid & (intensity >= 19.9)).astype("f"), (0, 0), 6.0)
        surrounding /= np.maximum(area, 0.01)
    score = wet + recipe.trend * tendency + recipe.margin * (wet - surrounding)
    score += recipe.weak_weight * (weak - wet)
    amount = float(smooth((h + 1 - recipe.start) / recipe.ramp))
    domain = valid & (intensity >= 19.9)
    up = domain * (amount * recipe.lift) * smooth((score - recipe.rise) / recipe.span)
    down = (
        domain
        * (amount * recipe.fade)
        * smooth((recipe.cut - score) / (0.80 * recipe.cut))
    )
    # The intensity estimate is conditional on a 20 dBZ echo. Convert
    # using Z = 200 R^1.6 as in the original weather prior. The result
    # exists only inside this experiment's reflectivity conditioning.
    peak = np.clip(intensity, 20, 40)
    mm = (10.0 ** (peak / 10.0) / 200.0) ** (1 / 1.6)
    chance = np.clip(0.8 * weak + 0.25 * wet + 0.15 * core, 0.0, 0.9)
    rate = np.clip((wet * mm + 0.12 * np.maximum(weak - wet, 0.0)) / 25.4, 0.0, 0.3)
    intensity_prior = peak * np.clip(0.40 + 0.96 * wet + 0.2 * core, 0.40, 0.93)
    if recipe.power:
        # Sample a locally wetter realization, conditional on development,
        # then limit how much linear reflectivity it can contribute. A low
        # marginal P20 alone is weak evidence that an existing echo will end.
        # The last two inputs here are inferred conditional probabilities.
        keep = np.maximum(a[..., 14], a[..., 17])
        down *= smooth((0.50 - keep) / 0.30) * smooth((0.35 - weak) / 0.23)
        chance = np.clip(0.28 + 0.72 * wet + 0.06 * core, 0.28, 0.85)
        rate = np.minimum(chance * mm / 25.4, 0.30)
        intensity_prior = peak * (0.65 + 0.35 * wet)
    return tuple(
        np.asarray(x, dtype="f") for x in (up, down, chance, rate, intensity_prior)
    )


def temper(guide: tuple, support: np.ndarray, weight: float) -> tuple:
    """Reduce double counting of wet history in already supported air.

    The unmodified r29a support is a continuous, weather-only field. Use it
    before drawing either member. The gate has no access to an echo map or
    observations. Do not impede decay when the two forecasts disagree.
    """
    up = guide[0]
    if (
        not 0 <= weight <= 1
        or up.shape != support.shape
        or not np.isfinite(support).all()
        or (support < 0).any()
        or (support > 1).any()
    ):
        raise ValueError("Invalid r29a support")
    return (up * (1 - weight * support), *guide[1:])


def condition(x: np.ndarray, prior: np.ndarray, h: int, guide: tuple) -> tuple:
    """Modify occurrence, conditional intensity, local prior and echo support together."""
    up, down, chance, rate, dbz = guide
    altered = x.copy()
    for k, target in enumerate((chance, rate)):
        before = x[..., k]
        altered[..., k] = before * (1 - down) + up * np.maximum(target - before, 0.0)
    background = np.maximum(prior, 0.0)
    seed = background * (1 - down) + up * np.maximum(dbz - background, 0.0)
    seed = np.where(seed >= gen.MIN_DBZ, seed, gen.CLEAR_DBZ)
    channels, support = replay.channel(altered, h, seed)
    # Let confident initiation pass the ramp even in nominally dry forecasts.
    # This extra weight is zero everywhere else.
    return channels, np.maximum(support, up[None])


def protect(
    base: np.ndarray,
    drawn: np.ndarray,
    valid: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    h: int,
    power: np.ndarray | None = None,
) -> np.ndarray:
    """Restore untouched cells and protect membership and intensity of the old cores."""
    if h <= 15:
        return base.copy()
    w = smooth((up + down) / 0.27)
    # Do not extrapolate a weak return from the -32 dBZ missing echo sentinel.
    a = np.maximum(base, 0.0)
    b = np.maximum(drawn, 0.0)
    proposal = a + (b - a) * w
    if power is not None:
        if (
            power.shape != a.shape
            or not np.isfinite(power).all()
            or (power < 0).any()
            or (power > 1).any()
        ):
            raise ValueError("Invalid member weight")
        # With no echo, Z is zero. Only allow additions under positive forcing
        # and withdrawals under negative forcing. Even a completely dry draw
        # can take away at most 43% of Z (2.44 dBZ before the display floor).
        old = np.where(a >= gen.MIN_DBZ, 10.0 ** (a * 0.1), 0.0)
        new = np.where(b >= gen.MIN_DBZ, 10.0 ** (b * 0.1), 0.0)
        w = np.where(new > old, power, np.minimum(down, 0.43))
        w = np.where(new == old, 0.0, w)
        proposal = 10.0 * np.log10(np.maximum(1.0, old + w * (new - old)))
        proposal = np.clip(proposal, np.minimum(a, b), np.maximum(a, b))
    # Saturate an emerging core smoothly before it would cross the protected threshold.
    top = 30.0 + 4.0 * np.tanh(np.maximum(proposal - 30.0, 0.0) / 4.0)
    proposal = np.where((proposal > 30) & (proposal > a), np.maximum(a, top), proposal)
    proposal = np.where(proposal >= gen.MIN_DBZ, proposal, gen.CLEAR_DBZ)
    use = (w > 0) & valid & (base < 35.0)
    result = np.where(use, proposal, base).astype("f")
    if (
        not np.isfinite(result).all()
        or not np.array_equal(result >= 35, base >= 35)
        or not np.array_equal(result[base >= 35], base[base >= 35])
    ):
        raise ValueError("Unprotected forecast")
    return result


def sample(
    model: replay.Generator,
    recipe: Recipe,
    p: np.ndarray,
    site_at: np.ndarray,
    t: int,
    leads: np.ndarray,
    weather_fields: np.ndarray,
    noise: np.ndarray,
    valid: np.ndarray,
    base: np.ndarray,
) -> tuple:
    """Use exactly the same advection noise as the r29a control on each map."""
    n = len(leads)
    if p.shape != (n, 3, 64, 64, len(network.NAMES)) or base.shape != (n, 3, 128, 128):
        raise ValueError("Missing forecasts")
    recipe.validate()
    output = base.copy()
    changed = np.zeros((n, 3, 2), dtype="i4")
    for start in range(0, n * 3, reference.BATCH):
        calls = []
        for r in range(start, min(start + reference.BATCH, n * 3)):
            i, k = divmod(r, 3)
            h = int(leads[i]) + k
            if h < recipe.start:
                continue
            a = expand(p[i, k], valid[i], tuple(site_at[i]))
            guide = forcing(a, valid[i], h, recipe)
            up, down = guide[:2]
            if not up.any() and not down.any():
                continue
            x = weather_fields[i, k].astype("f")
            dt = reference.instant(t + h)
            aux = gen.make_scalar_cond(h, 0.0, dt.hour, dt.timetuple().tm_yday)
            prior = gen.smooth_prior_from_env(*np.moveaxis(x[..., :3], -1, 0))
            if recipe.inhibit_supported and up.any():
                _, support = replay.channel(x, h, prior)
                guide = temper(guide, support[0], recipe.inhibit_supported)
                up = guide[0]
                if not up.any() and not down.any():
                    continue
            inputs = condition(x, prior, h, guide)
            power = None
            if recipe.power:
                power = up * np.clip(recipe.power * a[..., 1], 0, 1)
            calls.append((inputs, aux, noise[i, k], i, k, h, up, down, power))
            changed[i, k] = np.count_nonzero(up), np.count_nonzero(down)
        if not calls:
            continue
        raw = model.apply(*([c[j] for c in calls] for j in range(3)))
        for (_, _, _, i, k, h, up, down, power), new in zip(calls, raw, strict=True):
            output[i, k] = protect(base[i, k], new, valid[i], up, down, h, power)
    return output, changed
