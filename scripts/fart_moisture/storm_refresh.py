"""Start with FART's original echoes and adjust the rain margin.

For unresolved echoes, quantify support from previous pressure columns,
the projected moisture gradient and local precipitation. Let unfavorable
air erode the weak edge of an existing storm. Ambient probability alone
need not turn the entire region into a single moderate rain echo.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import storm_synthesis
from scripts.fart_moisture.dry_wake import ease


@dataclass(frozen=True)
class Margin:
    onset: float = 0.194
    spread: float = 0.50
    max_add: float = -0.48
    transport: float = 0.54
    loss: float = 4.0
    growth: float = 1.6
    confidence: float = 0.42
    convective: float = 0.52
    band: float = 0.44
    width: float = 0.48
    restraint: float = 0.38
    boost: float = 0.25
    vertical: float = 0.28
    # All options keep the issued 35+ dBZ echoes.
    anchor: int = 0
    edge: bool = False

    def __post_init__(self) -> None:
        if (
            self.anchor != 0
            or self.edge
            or not 0.1 < self.onset < 0.32
            or not 0.18 < self.width < 1.21
            or not -1.5 < self.max_add < 0.5
            or not 0 <= self.loss <= 12
            or not 0 <= self.growth <= 8
            or not all(
                0 <= v <= 1
                for v in (
                    self.spread,
                    self.transport,
                    self.confidence,
                    self.convective,
                    self.band,
                    self.restraint,
                    self.boost,
                    self.vertical,
                )
            )
        ):
            raise ValueError("Invalid echo margin")

    def predict(
        self,
        w: storm_synthesis.State,
        lead: int,
        reference: np.ndarray,
        previous: np.ndarray,
    ) -> np.ndarray:
        if reference.shape != (3, *w.support.shape):
            raise ValueError("Require complete FART reference")
        return self.apply(w, lead, reference[0])

    def apply(
        self, w: storm_synthesis.State, lead: int, baseline: np.ndarray
    ) -> np.ndarray:
        if (
            not 13 <= lead <= 60
            or baseline.shape != w.support.shape
            or not np.isfinite(baseline).all()
        ):
            raise ValueError("Require complete FART reference")
        base = baseline.astype("f", copy=False)
        p5, p20, p35, _, q5, q20, _, _ = np.moveaxis(w.cover, -1, 0)
        s = w.structure
        # Smoothly change the relative weight of profile evidence and
        # upstream supply. Both are evaluated at this forecast hour.
        air = 0.53 * w.forcing + 0.30 * w.air[..., 0] + 0.17 * w.air[..., 3]
        feed = self.transport * w.flow + (1 - self.transport) * air
        wet = ease(0.51 + 0.52 * feed)
        dry = ease(0.52 - 0.61 * feed)
        k = self.boost * np.float32(np.clip((lead - 36.0) / 24, -0.75, 1))
        expected = (p20 - self.onset + k * 0.042) / 0.044
        active = (q20 - (0.155 + 1.145 * self.onset) + k * 0.063) / 0.058
        rank = 0.54 * expected + 0.46 * active
        agree = ease(0.58 + 0.32 * rank)
        # A live version should require only the unmodified SharpNet run.
        # Ignore reference[1:], previous and all texture derived from them.
        echo = np.maximum(0, base)
        anomaly = np.clip((echo - cv2.GaussianBlur(echo, (0, 0), 5.0)) / 13.0, -2, 2)
        local = 0.54 * s.forcing + 0.46 * anomaly
        # Constrain changes below storm cores, including under a rapid
        # change in humidity or weak attention from the coarse network.
        soft = 1 - ease((base - 19.0) / 16.0)
        lost = self.confidence * (1 - agree) + (1 - self.confidence) * dry
        gain = (1 - self.confidence) * wet + self.confidence * agree
        bias = soft * (self.growth * gain - self.loss * lost + 0.62 * local)
        old = base + bias
        # A highly intermittent rain signal supports fewer active cells.
        cellular = ease((p35 - 0.12 * p20 - 0.011) / 0.055)
        texture = 0.68 * s.small + 0.26 * s.medium + 0.06 * s.broad
        texture += self.band * (s.band - texture)
        anomaly = texture + 0.16 * local
        amount = rank / self.width + self.vertical * feed
        cap = (
            self.max_add
            + self.spread * (wet - dry)
            - self.convective * (cellular - 0.4)
        )
        score = cap - np.logaddexp(0.0, 2.6 * (cap - amount)) / 2.6 + anomaly
        # A modest wet rim is fed from the same atmosphere as the cells.
        # Independent of how far the moderate score falls below its onset,
        # preserve a range of intensities for truly weak echoes.
        fringe = self.restraint
        weak = 0.62 * (p5 - 0.336) / 0.077 + 0.38 * (q5 - 0.585) / 0.090 + 0.18 * feed
        limit = 1.54 - fringe * (0.85 + dry - 0.5 * wet)
        rim = limit - np.logaddexp(0.0, limit - weak) + anomaly
        delta = 2.55 * np.tanh(score / 2.55)
        cloud = np.maximum(delta + 0.82, rim)
        faint = 5.0 + 15.0 * cloud / (cloud - delta)
        plume = 20.0 + 11.0 * np.tanh((0.39 + 0.15 * cellular) * score)
        dbz = np.maximum(old, np.where(score >= 0, plume, faint))
        dbz = np.where(base >= 35.0, base, np.minimum(dbz, 34.94))
        active = w.support & (dbz >= 5.0)
        out = gen.despeckle_output_dbz(np.where(active, dbz, gen.CLEAR_DBZ))
        return np.where(w.support & (base >= 35), base, out).astype("f", copy=False)


def designs() -> dict[str, Margin]:
    m = Margin()
    tight = replace(m, onset=0.215, loss=5.5, growth=1.7, width=0.37, confidence=0.76)
    early = replace(
        m,
        onset=0.19,
        loss=6.5,
        growth=1.3,
        spread=0.24,
        max_add=-0.55,
        transport=0.34,
        confidence=0.62,
    )
    front = replace(early, onset=0.205, confidence=0.73, band=0.7, convective=0.08)
    return {
        "margin": m,
        "shelter": replace(
            m, loss=2.0, growth=2.0, max_add=-0.86, width=0.74, convective=0.22
        ),
        "tight": tight,
        "shallow": replace(tight, max_add=-0.15, transport=0.3, confidence=0.9),
        "patch": replace(
            tight, loss=8.0, growth=1.0, max_add=-0.21, spread=0.2, transport=0.22
        ),
        "early": early,
        "front": front,
        "renew": replace(
            front,
            onset=0.192,
            band=0.27,
            max_add=-0.27,
            spread=0.48,
            loss=9.5,
            restraint=0.7,
        ),
        "roll": replace(
            front,
            onset=0.214,
            loss=9.5,
            growth=0.25,
            max_add=-0.27,
            spread=0.1,
            band=0.91,
        ),
        "fade": replace(
            m,
            confidence=0.78,
            loss=10.0,
            growth=1.0,
            max_add=-0.18,
            transport=0.76,
            spread=0.25,
            convective=0.10,
        ),
    }
