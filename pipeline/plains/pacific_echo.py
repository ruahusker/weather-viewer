"""Decode r38 probabilities and conditional intensity for a private Pacific run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from . import pacific_bands as bands
from . import pacific_decoder as decoder
from . import pacific_lift as lift
from . import pacific_moisture as moisture
from . import pacific_refl as pac
from . import pacific_transport as tr
from .refl_gen import despeckle_output_dbz


@dataclass(frozen=True)
class Settings:
    """Development-year calibration at forecast-hour knots, interpolated in time."""

    hours: tuple
    levels: tuple
    response: str = "v1"
    structure: float = 0.0
    background: str = "r37"
    handover: bool = False
    moisture: float = 0.0
    rank: bool = False

    def __post_init__(self) -> None:
        table = np.asarray(self.levels)
        if (
            self.response not in ("v1", "ordinal", "distribution")
            or (self.response == "distribution" and self.moisture)
            or self.background not in ("r37", "r36c")
            or not isinstance(self.handover, bool)
            or not isinstance(self.rank, bool)
            or (self.rank and self.response != "distribution")
            or not 0 <= self.moisture <= 1
            or not 0 <= self.structure <= 3
            or not len(self.hours)
            or table.shape
            != (len(self.hours), 4 if self.response == "distribution" else 3)
            or not np.isfinite(table).all()
            or not np.isfinite(self.hours).all()
            or table.min() <= 0
            or table.max() >= 1
            or (np.diff(self.hours) <= 0).any()
        ):
            raise ValueError("Invalid Pacific thresholds")

    @classmethod
    def read(cls, path: Path) -> Settings:
        cfg = json.loads(path.read_text())
        return cls(
            tuple(cfg["hours"]),
            tuple(map(tuple, cfg["levels"])),
            cfg.get("response", "v1"),
            float(cfg.get("structure", 0)),
            cfg.get("background", "r37"),
            cfg.get("handover", False),
            float(cfg.get("moisture", 0)),
            cfg.get("rank", False),
        )

    def at(self, h: int) -> tuple[float, ...]:
        return tuple(
            float(np.interp(h, self.hours, a)) for a in np.asarray(self.levels).T
        )

    def region(self, h: int, water: np.ndarray) -> np.ndarray:
        """Optionally ease back to the continuing national decoder for F19."""
        if not 1 <= h <= 18:
            return np.zeros_like(water)
        if self.handover and h > 16:
            return water * ((19 - h) / 3.0)
        return water


def moisture_support(
    scores: np.ndarray, wet: np.ndarray, h: int, gain: float
) -> np.ndarray:
    """Pool independent event heads from FART's own atmospheric and rain networks.

    The column wet head is normalized to [0,1]. It contains no precipitation
    amount. An intense echo requires support both from the moderate-echo
    branch and the local column. Pool log odds, with less reliance on this
    coarse information where the near-term radar forecast is strongest.
    """
    if not 0 <= gain <= 1 or not 1 <= h <= 18 or not np.isfinite(wet).all():
        raise ValueError("Invalid atmospheric support")
    ht, wd = scores.shape[-2:]
    if wet.shape != (*scores.shape[:-3], ht // 4, wd // 4) or scores.shape[-3] != 4:
        raise ValueError("Mismatched moisture and rain lattices")
    if not gain:
        return scores
    w = np.stack(
        [
            cv2.resize(z, (wd, ht), interpolation=cv2.INTER_LINEAR)
            for z in wet.reshape(-1, ht // 4, wd // 4)
        ]
    ).reshape(*wet.shape[:-2], ht, wd)

    def logit(p: np.ndarray) -> np.ndarray:
        q = p.clip(0.002, 0.998)
        return np.log(q / (1 - q))

    a, b, c = np.moveaxis(logit(scores[..., :3, :, :]), -3, 0)
    u = logit(w)
    t = gain * min(1.0, (h - 0.5) / 3.0)
    # Offsets keep the much rarer tail on the log-odds scale at which the
    # development thresholds are fit. All coefficients are spatially uniform.
    light = a + t * 0.15 * (u + 1.1 - a)
    rain = b + t * (0.18 * (u - b) + 0.12 * (a - 1.1 - b))
    heavy = c + t * (0.45 * (u - 2.6 - c) + 0.32 * (b - 2.4 - c))
    z = np.stack(
        [light, np.minimum(light, rain), np.minimum(np.minimum(light, rain), heavy)], -3
    )
    out = scores.copy()
    out[..., :3, :, :] = 1 / (1 + np.exp(-z))
    return out


def intensity(scores: np.ndarray, levels: tuple[float, ...]) -> np.ndarray:
    """Map nested event probabilities to dBZ using the learned wet intensity.

    No target area is imposed. A low score is allowed to yield clear air even
    when the coarse-scale forecast of expected rainfall is positive.
    """
    if scores.shape[-3] != 4 or not np.isfinite(scores).all():
        raise ValueError("Invalid band probabilities")
    p5, p20, p35, mean = np.moveaxis(scores, -3, 0)
    a, b, c = levels
    light = p5 >= a
    moderate = p20 >= b
    strong = (p35 >= c) & moderate
    weak = 5 + 14.85 * np.clip(
        0.38 * (mean - 5) / 15 + 0.43 * (p20 / b) + 0.19 * (p5 - a) / (1 - a), 0, 1
    )
    mid = 20 + 14.85 * np.clip(
        0.32 * (mean - 20) / 15 + 0.35 * (p35 / c) + 0.33 * (p20 - b) / (1 - b), 0, 1
    )
    bright = 35 + np.clip(0.6 * (mean - 35) + 16 * (p35 - c) / (1 - c), 0, 30)
    value = np.where(
        strong, bright, np.where(moderate, mid, np.where(light, weak, -32.0))
    )
    return value.astype("f")


def ordinal(scores: np.ndarray, levels: tuple[float, ...]) -> np.ndarray:
    """Continuous interpolation of the ordered 5, 20, 35 dBZ decision levels."""
    if scores.shape[-3] != 4 or not np.isfinite(scores).all():
        raise ValueError("Invalid band probabilities")

    def logit(x):
        return np.log(x.clip(1.0e-6, 1.0) / (1.0 - x).clip(1.0e-6, 1.0))

    # Preserve nesting even if a rare event warrants a lower threshold.
    cutoff = np.asarray(levels, dtype="f")[:, None, None]
    d = logit(scores[..., :3, :, :]) - logit(cutoff)
    a, b, c = np.moveaxis(d, -3, 0)
    b = np.minimum(b, a)
    c = np.minimum(c, b)
    mean = scores[..., 3, :, :]

    def span(lo, hi, start):
        s = lo.clip(0) / (lo.clip(0) + (-hi).clip(0)).clip(1.0e-6)
        # Bring in the learned conditional magnitude away from the cutoffs.
        amt = s + 0.7 * s * (1 - s) * (((mean - start) / 15).clip(0, 1) - s)
        return start + 14.90 * amt

    # A positive 35 dBZ margin may support higher intensity. Keep the tail bounded.
    strong = 35 + np.clip(6 * c + 0.30 * np.maximum(mean - 35, 0), 0, 25)
    return np.where(
        c >= 0,
        strong,
        np.where(b >= 0, span(b, c, 20), np.where(a >= 0, span(a, b, 5), -32.0)),
    ).astype("f")


def distribution(scores: np.ndarray, levels: tuple[float, ...]) -> np.ndarray:
    """Interpolate log-odds margins between nested 5, 20, 35 and 45 dBZ events.

    Each echo must first clear every lower threshold. The final open interval
    uses the strongest two margins for its slope and is capped at 60 dBZ.
    """
    if (
        scores.shape[-3] != 4
        or len(levels) != 4
        or not np.isfinite(scores).all()
        or scores.min() < 0
        or scores.max() > 1
        or (np.diff(scores, axis=-3) > 1e-6).any()
    ):
        raise ValueError("Invalid exceedance probabilities")

    def logit(x: np.ndarray) -> np.ndarray:
        return np.log(x.clip(1e-8) / (1 - x).clip(1e-8))

    threshold = np.asarray(levels, "f")[:, None, None]
    raw = logit(scores.astype("f", copy=False)) - logit(threshold)
    a, b, c, d = np.moveaxis(np.minimum.accumulate(raw, axis=-3), -3, 0)

    def span(lo: np.ndarray, hi: np.ndarray, start: float, width: float) -> np.ndarray:
        fraction = (lo / (lo - hi).clip(1e-7)).clip(0, 1)
        return start + (width - 0.10) * fraction

    # Equal margins can occur at coarse probability resolution. Do not
    # extrapolate steeply from an unresolved pair of endpoints.
    tail = 45 + (10 * d / (c - d).clip(1)).clip(0, 15)
    z = np.where(d >= 0, tail, span(c, d, 35, 10))
    z = np.where(c >= 0, z, span(b, c, 20, 15))
    z = np.where(b >= 0, z, span(a, b, 5, 15))
    return np.where(a >= 0, z, -32.0).astype("f")


def native(h: int, scores: np.ndarray, settings: Settings) -> np.ndarray:
    """Decode and remove tiny echoes before compositing with the background."""
    if not 1 <= h <= 18:
        raise ValueError("Outside Pacific forecast")
    decode = {"ordinal": ordinal, "v1": intensity, "distribution": distribution}
    dbz = decode[settings.response](scores, settings.at(h))
    maps = dbz.reshape(-1, *dbz.shape[-2:])
    for grid in maps:
        grid[:] = despeckle_output_dbz(grid, min_area=8, keep_peak_dbz=23.0)
    return dbz


def compose(
    h: int, base: np.ndarray, water: np.ndarray, scores: np.ndarray, settings: Settings
) -> np.ndarray:
    """Strict region and time lock. Preserve all non-Pacific and missing data."""
    if not 1 <= h <= 18:
        return base.copy()
    if base.shape != water.shape or scores.shape != (
        *base.shape[:-2],
        4,
        *base.shape[-2:],
    ):
        raise ValueError("Incompatible band lattice")
    return pac.combine(base, native(h, scores, settings), settings.region(h, water))


class Forecast:
    """Apply to the full active grid, sharing one column and one set of paths."""

    def __init__(
        self,
        scene: bands.Scene,
        nets: list[decoder.BandNet],
        settings: Settings,
        water: np.ndarray,
    ) -> None:
        if (
            not nets
            or any(
                getattr(n, "hydro", None) != getattr(scene, "hydro", None) for n in nets
            )
            or len({net.parcels for net in nets}) != 1
            or len({net.water for net in nets}) != 1
            or any(
                net.distribution != (settings.response == "distribution")
                for net in nets
            )
            or not np.isfinite(water).all()
            or water.min() < 0
            or water.max() > 1
            or not water.any()
        ):
            raise ValueError("Missing model or invalid Pacific geometry")
        self.scene, self.nets, self.settings = scene, nets, settings
        self.water = water
        rows, cols = np.nonzero(water > 0)
        h, w = 8 * ((int(rows.max()) + 39) // 8), 8 * ((int(cols.max()) + 39) // 8)
        if h > water.shape[0] or w > water.shape[1]:
            raise ValueError("Pacific window exceeds map")
        self.target = bands.Target.make(*np.indices((h, w)))
        self.region = np.s_[:h, :w]
        self.budget = None
        if nets[0].water:
            if getattr(scene, "wave", None) is None:
                raise ValueError("Water budget requires the cloud circulation")
            self.budget = np.stack(
                [
                    bands.encode(tr.sample(q, self.target.x, self.target.y))
                    for q in moisture.forecast(scene.scene.state, scene.wave[1])
                ]
            )

    @torch.inference_mode()
    def scores(self, h: int, *, apply_structure: bool = True) -> np.ndarray:
        xs = self.scene.features(h, self.target)
        if self.nets[0].parcels:
            source = getattr(self.scene, "scene", self.scene)
            extra = lift.sample(source.state, h, self.target.x, self.target.y)
            xs = xs[0], np.concatenate([xs[1], bands.encode(extra)])
        if self.budget is not None:
            xs = xs[0], np.concatenate([xs[1], self.budget[h - 1]])
        batch = [torch.from_numpy(a[None]).float() / bands.SCALE for a in xs]
        out = []
        for net in self.nets:
            device = next(net.parameters()).device
            out.append(net.forecast(*(x.to(device) for x in batch))[0].cpu().numpy())
        result = np.mean(out, axis=0)
        if self.settings.moisture:
            result = moisture_support(
                result,
                xs[1][14].astype("f") / (bands.SCALE * 2),
                h,
                self.settings.moisture,
            )
        if apply_structure and (self.settings.structure or self.settings.rank):
            from .pacific_structure import localize

            result = localize(
                result,
                self.scene.support(h, self.target),
                self.settings.structure,
                distribution=self.settings.response == "distribution",
                rank=self.settings.rank,
            )
        return result

    def apply(self, h: int, base: np.ndarray) -> np.ndarray:
        if not 1 <= h <= 18:
            return base.copy()
        if base.shape != self.water.shape:
            raise ValueError("Unexpected grid")
        part = self.region
        out = base.copy()
        out[part] = compose(
            h, base[part], self.water[part], self.scores(h), self.settings
        )
        return out
