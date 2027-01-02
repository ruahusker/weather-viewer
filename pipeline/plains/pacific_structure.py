"""A measured, flow-following source of sub-grid contrast for r38.

A broad cloud shield is weak evidence for which parts contain rain. This
module estimates relative support inside the cloud from spatially varying
GOES emission, using the same evidence on either side of radar coverage.
A spatially constant scan carries no localizing information. No noise,
prescribed band shape, precipitation amount or fixed rain quota is used.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from . import pacific_bands as bands
from . import pacific_front as pf
from . import pacific_rain_motion as rain
from . import pacific_spectrum as ps
from . import pacific_steering as steer
from . import pacific_transport as tr

VERSION = "r38-evidence-1"


def anomaly(a: np.ndarray, valid: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Local response on 6, 24 and 75 km scales with a floor on reliability."""
    if a.shape != valid.shape or not np.isfinite(a).all():
        raise ValueError("Invalid relative support")
    v = valid.astype("f")

    def contrast(sigma: float, floor: float) -> np.ndarray:
        support = tr.smooth(v, sigma)
        m = tr.smooth(a * v, sigma) / support.clip(0.01)
        d = (a - m) * v
        rms = np.sqrt(tr.smooth(d * d, sigma).clip(0) + floor * floor)
        return np.where(support > 0.90, d / rms, 0.0)

    z = (
        0.22 * contrast(2, 0.12 * scale)
        + 0.42 * contrast(8, 0.23 * scale)
        + 0.36 * contrast(25, 0.40 * scale)
    )
    return np.clip(z, -2.7, 2.7).astype("f")


@torch.inference_mode()
def measure(scene: bands.Scene, model: ps.Spectral) -> np.ndarray:
    """Build an upstream contrast field once. Stripe halos exceed the receptive field."""
    thermal = scene.thermal
    x = torch.from_numpy(thermal[: model.channels][None])
    y = np.empty_like(thermal[0])
    device = next(model.parameters()).device
    # Keep peak memory bounded on CPU. Use true network context at stripe joins.
    for i in range(0, x.shape[2], 160):
        lo = max(0, i - 32)
        hi = min(x.shape[2], i + 192)
        a = x[:, :, lo:hi].to(device, memory_format=torch.channels_last)
        z = model(a)[0].cpu().numpy()
        norm = 0.25 * z[0] + 0.55 * z[1] + 0.20 * z[2] + 1.25 * np.tanh(z[3])
        y[i : i + 160] = norm[i - lo : i - lo + 160]
    return anomaly(y, thermal[7] > 0.5)


class Structure:
    """Private frontal motion, growth and native-grid evidence."""

    def __init__(
        self,
        scene: bands.Scene,
        goes: dict,
        history: dict | None,
        front: pf.FrontNet | None,
        spectral: ps.Spectral | None,
        *,
        use_growth: bool = True,
        coherent: bool = False,
        wave: bool = False,
        steering: steer.Velocity | None = None,
        balanced: bool = False,
        rain_motion: rain.Motion | None = None,
        gradient: bool = False,
        coupled: bool = False,
        renewal: str | None = None,
    ) -> None:
        self.scene = scene
        self.coherent = coherent
        self.evidence = measure(scene, spectral) if spectral is not None else None
        self.growth = None
        if front is not None:
            if history is None:
                raise ValueError("Missing IR history")
            f = pf.Forcing.build(scene, history, goes)
            path, growth = f.predict(front)
            if not np.isfinite(path).all() or not np.isfinite(growth).all():
                raise ValueError("Invalid cloud adjustment")
            # Replace the cloud transport only. Independently advected radar
            # and alternate slower and faster motion hypotheses stay intact.
            scene.paths[:, 0] = path
            if use_growth:
                self.growth = growth
        if coherent:
            for j in range(scene.paths.shape[1]):
                scene.paths[:, j] = tr.coherent_paths(
                    scene.paths[:, j], scene.velocity[:, j], radar=j == 3
                )

        self.wave = None
        self.rain_path = None
        self.rain_wind = None
        self.memory = None
        self.phase = None
        self.source = None
        if renewal is not None:
            from . import pacific_renewal as patterns

            if renewal not in patterns.OPTIONS or rain_motion is None:
                raise ValueError(
                    "Pattern experiment needs a known mode and rain motion"
                )
        self.pv = None
        if coupled and (not wave or balanced):
            raise ValueError("Use a single circulation forecast")
        if gradient and rain_motion is None:
            raise ValueError("Gradient wind needs rain transport")
        if rain_motion is not None and (steering is None or spectral is None):
            raise ValueError("Rain motion requires steering and thermal evidence")
        if balanced and not wave:
            raise ValueError("Full wind inversion requires circulation")
        if steering is not None and (not wave or history is None):
            raise ValueError("Steering needs launch history and circulation")
        if wave:
            from . import pacific_spin as spin
            from .pacific_balance import Balanced

            solver = Balanced if balanced else spin.Wave
            if coupled:
                from .pacific_pv import Coupled

                solver = Coupled
            circulation = solver(scene.state, goes, scene.issue)
            if coupled:
                self.pv = circulation
            self.wave = circulation.integrate()
            velocity = self.wave[0]
            if steering is None:
                path = spin.transport(velocity)
            else:
                from . import pacific_airmass as air

                forecast = air.Analysis(
                    scene.issue,
                    scene.state,
                    scene.raw_mw,
                    goes,
                    history,
                    wave=self.wave,
                )
                ctx = np.stack([x for _, _, x in forecast.evolve() if x is not None])
                if rain_motion is not None:
                    self.rain_wind = rain.velocity(
                        rain_motion,
                        ctx,
                        scene.state,
                        velocity,
                        gradient=gradient,
                    )
                    if coupled:
                        self.rain_wind += self.pv.increment
                    if renewal in ("flow", "both"):
                        self.rain_wind = patterns.resolve(self.rain_wind)
                    self.rain_path = rain.displacement(
                        self.rain_wind, scene.current_age
                    )
                    if renewal in ("fade", "both"):
                        self.memory = {
                            h: patterns.memory(self.rain_path[h], h)
                            for h in range(1, 19)
                        }
                velocity, path, change = steer.apply(steering, ctx, velocity)
                if renewal in ("flow", "both"):
                    velocity = patterns.resolve(velocity)
                    path = spin.transport(velocity)
                # A paired motion-only test may keep the original growth head.
                if use_growth and front is None:
                    self.growth = change
            scene.paths[:, 0] = tr.STRIDE * path
            scene.velocity[:, 0] = tr.STRIDE * velocity
        if renewal in ("phase", "source"):
            if renewal == "source":
                if self.growth is None:
                    raise ValueError("New source needs a growth forecast")
                self.source = patterns.SOURCE_VERSION
            self.phase = patterns.Phase(self, source=self.source is not None)

    def features(self, h: int, target: bands.Target) -> tuple[np.ndarray, np.ndarray]:
        if not 1 <= h <= 18:
            raise ValueError("Forecast hour outside r38")
        if self.source is not None:
            return self.phase.features(self, h, target)
        if self.growth is None:
            return self.scene.features(h, target)
        fine = self.scene.high(h, target)
        shift = tr.sample(self.growth[h], (target.xx - 1.5) / 4, (target.yy - 1.5) / 4)
        fine[:2] += shift * fine[7]
        return bands.encode(fine), bands.encode(self.scene.low(h, target))

    def support(self, h: int, target: bands.Target) -> np.ndarray:
        if self.evidence is None:
            raise ValueError("Missing observed spectral support")
        if self.phase is not None:
            q = self.phase.support(h, target)
            return np.rint(q * 40).clip(-127, 127).astype("int8")
        # A single coordinate lookup of the original evidence avoids repeated
        # interpolation. Dry-air and stronger-echo thresholds use the same phase.
        s = self.scene
        mix = 0.0 if self.coherent else 0.20
        flow = (1 - mix) * s.paths[h, 0] + mix * s.paths[h, 1]
        flow = flow - s.current_age * s.velocity[0, 0]
        if self.rain_path is not None:
            flow = self.rain_path[h]
        q = tr.sample(self.evidence, *target.coords(flow), edge=False)
        if self.memory is not None:
            q *= tr.sample(
                self.memory[h],
                (target.xx - tr.OFFSET) / tr.STRIDE,
                (target.yy - tr.OFFSET) / tr.STRIDE,
            )
        return np.rint(q * 40).clip(-127, 127).astype("int8")


def localize(
    raw: np.ndarray,
    evidence: np.ndarray,
    strength: float,
    *,
    distribution: bool = False,
    rank: bool = False,
    bandwise: bool = False,
) -> np.ndarray:
    """Offset all ordered log-odds by measured relative support, preserving order."""
    if not np.isfinite(strength) or not 0 <= strength <= 3:
        raise ValueError("Unsafe contrast")
    if raw.shape[-3] != 4 or raw.shape[:-3] + raw.shape[-2:] != evidence.shape:
        raise ValueError("Support mismatch")
    if bandwise and (rank or not distribution):
        raise ValueError(
            "Band location requires a four-level forecast without pooled ranks"
        )
    if rank and not distribution:
        raise ValueError("Local rank needs four exceedances")
    if not strength and not rank and not bandwise:
        return raw
    result = raw.copy()
    n = 4 if distribution else 3
    p = raw[..., :n, :, :].clip(0, 1)
    factor = np.exp(-strength * evidence.astype("f") / 40.0)
    result[..., :n, :, :] = p / (p + (1 - p) * np.expand_dims(factor, -3))
    if bandwise:
        return locate_levels(raw, result)
    return partition(raw, result) if rank else result


def locate_levels(area: np.ndarray, supported: np.ndarray) -> np.ndarray:
    """Localize each event within its own field of potential intensity.

    A weak cloud edge is not automatically where the strongest core occurs.
    Compare supported log odds at each level with the surrounding 99 km,
    separately for each event. A quarter log-odds floor limits the effect of
    tiny differences on a homogeneous scene. Anchor the location adjustment
    to the issued neural estimate and retain the ordered event hierarchy.
    """
    from scipy.special import ndtr

    if (
        area.shape != supported.shape
        or area.shape[-3] != 4
        or any(
            not np.isfinite(x).all() or x.min() < 0 or x.max() > 1
            for x in (area, supported)
        )
    ):
        raise ValueError("Invalid rain probabilities")
    h, w = area.shape[-2:]
    stage = np.empty_like(area, dtype="f")
    for p, out in zip(
        supported.reshape(-1, h, w), stage.reshape(-1, h, w), strict=True
    ):
        z = p.astype("f", copy=False)
        z = np.log(z.clip(1e-7) / (1 - z).clip(1e-7))
        mean = cv2.blur(z, (33, 33), borderType=cv2.BORDER_REPLICATE)
        moment = cv2.blur(z * z, (33, 33), borderType=cv2.BORDER_REPLICATE)
        sigma = np.sqrt((moment - mean * mean).clip(0) + 0.25**2)
        out[:] = ndtr((z - mean) / sigma)
    stage.clip(1e-5, 1 - 1e-5, out=stage)
    wet = area * stage
    placed = wet / (wet + (1 - area) * (1 - stage))
    return np.minimum.accumulate(placed, axis=-3)


def partition(area: np.ndarray, supported: np.ndarray) -> np.ndarray:
    """Separate the likelihood of rain from its location within a front.

    Use the relative position of a pixel in its local distribution of
    expected echo strength. The score is the odds of the original event
    times the odds of that relative position. No ranking against future
    observations. A flat scene has no preferred location and is unchanged.
    """
    from scipy.special import ndtr

    if (
        area.shape != supported.shape
        or area.shape[-3] != 4
        or not np.isfinite(supported).all()
        or not np.isfinite(area).all()
        or area.min() < 0
        or area.max() > 1
    ):
        raise ValueError("Invalid local rain support")
    p5, p20, p35, p45 = np.moveaxis(supported, -3, 0)
    signal = (5 * p5 + 15 * p20 + 15 * p35 + 10 * p45).astype("f")
    rank = np.empty_like(signal)
    height, width = signal.shape[-2:]
    for a, r in zip(
        signal.reshape(-1, height, width), rank.reshape(-1, height, width), strict=True
    ):
        # 99 km neighborhood fits within the radar windows' verification halo.
        mean = cv2.blur(a, (33, 33), borderType=cv2.BORDER_REPLICATE)
        var = cv2.blur(a * a, (33, 33), borderType=cv2.BORDER_REPLICATE) - mean * mean
        # Keep numerical noise in uniform regions below 1 dBZ insignificant.
        r[:] = ndtr((a - mean) / np.sqrt(var.clip(0) + 1))
    q = np.expand_dims(rank.clip(1.0e-5, 1 - 1.0e-5), -3)
    hit = area * q
    return hit / (hit + (1 - area) * (1 - q))
