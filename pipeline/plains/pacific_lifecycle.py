"""A private, transported five-category radar life cycle for r38.

At each hour first move the fractions with the issued circulation. A local
transition matrix then predicts formation, intensification, weakening and
clearance. The five fractions sum to one, even in prolonged dry weather.
The model receives launch thermal measurements and FART's air-mass fields.
It cannot read subsequent radar, public precipitation or another model.

The 24 km fractions describe what fraction of an area could support each
strength of echo. They cannot specify the location of a particular 3 km cell.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from . import pacific_airmass as air
from . import pacific_front as front
from . import pacific_radar_state as observations
from . import pacific_spin as spin
from . import pacific_steering as steer

VERSION = "r38-life-1"
LEVELS = (5, 20, 35, 45)
CLASSES = len(LEVELS) + 1


def coordinates() -> Tensor:
    y, x = np.indices((steer.NY, steer.NX), dtype="f")
    return torch.from_numpy(np.stack([x, y], -1))


def normalize(xy: Tensor) -> Tensor:
    return (2 * xy + 1) / xy.new_tensor([steer.NX, steer.NY]) - 1


def departure(wind: Tensor, xy: Tensor) -> Tensor:
    """One hour with midpoint velocity. Wind units are 12 km cells per hour."""
    if wind.ndim != 5 or tuple(wind.shape[1:]) != (19, 2, steer.NY, steer.NX):
        raise ValueError("Expected 19 issued winds")
    v = 0.25 * (wind[:, 1:] + wind[:, :-1]).flatten(0, 1)
    mid = normalize(xy - 0.5 * v.permute(0, 2, 3, 1))
    back = transport(v, mid)
    return normalize(xy - back.permute(0, 2, 3, 1)).unflatten(0, (len(wind), 18))


def gather(x: Tensor, loc: Tensor) -> Tensor:
    """Bilinear sampling with native MPS input gradients and constant edges."""
    b, c, h, w = x.shape
    xx, yy = loc.unbind(-1)
    xx = ((xx + 1) * (w * 0.5) - 0.5).clamp(0, w - 1)
    yy = ((yy + 1) * (h * 0.5) - 0.5).clamp(0, h - 1)
    i = xx.floor().clamp_max(w - 2)
    j = yy.floor().clamp_max(h - 2)
    base = (j * w + i).long().reshape(b, 1, -1)
    col = xx[:, None] - i[:, None]
    row = yy[:, None] - j[:, None]
    flat = x.flatten(2)

    def get(n: int) -> Tensor:
        return torch.gather(flat, 2, (base + n).expand(-1, c, -1)).reshape(
            b, c, *loc.shape[1:3]
        )

    return torch.lerp(
        torch.lerp(get(0), get(1), col), torch.lerp(get(w), get(w + 1), col), row
    )


def transport(x: Tensor, loc: Tensor) -> Tensor:
    if x.device.type == "mps" and (x.requires_grad or loc.requires_grad):
        return gather(x, loc)
    return F.grid_sample(
        x, loc, mode="bilinear", padding_mode="border", align_corners=False
    )


def transfer(state: Tensor, fractions: Tensor) -> Tensor:
    """Conditional fractions have axes [batch, old, new, y, x]."""
    if (
        fractions.shape != (len(state), CLASSES, CLASSES, *state.shape[2:])
        or state.shape[1] != CLASSES
    ):
        raise ValueError("Radar classes do not agree")
    return torch.sum(state.unsqueeze(2) * fractions, dim=1)


def exceedance(p: Tensor) -> Tensor:
    """Survival probabilities in increasing order of the dBZ thresholds."""
    return p[..., 1:, :, :].flip(-3).cumsum(-3).flip(-3)


def basis() -> Tensor:
    # F03 bounds early transition rates. All contexts are predicted from launch.
    return torch.from_numpy(
        np.stack(
            [np.interp(np.arange(1, 19), front.LEADS, row) for row in np.eye(6)], 1
        ).astype("f")
    )


def update(prior: Tensor, obs: Tensor) -> Tensor:
    """Assimilate one measured scan without setting unobserved water to clear.

    A saturated low-ceiling scan cannot exclude a strong core. Use measured
    35/45 fractions as lower bounds and retain the prior's conditional tail
    when it is larger. This applies only to the coarse launch distribution.
    """
    if prior.shape != obs.shape or prior.shape[1] != CLASSES:
        raise ValueError("Invalid radar state")
    c, a, b, d, e = obs.unbind(1)
    _, _, p, q, r = prior.unbind(1)
    d = torch.maximum(d, b * ((q + r) / (p + q + r).clamp_min(1e-7)))
    e = torch.maximum(e, d * (r / (q + r).clamp_min(1e-7)))
    measured = torch.stack([1 - a, a - b, b - d, d - e, e], 1)
    return torch.lerp(prior, measured, c[:, None])


class Lifecycle(nn.Module):
    def __init__(
        self,
        width: int = 16,
        *,
        seeded: bool = False,
        drift: bool = False,
        tendency: bool = False,
    ) -> None:
        super().__init__()
        if tendency and not seeded:
            raise ValueError("Measured growth requires both radar frames")
        self.width = width
        self.seeded = seeded
        self.drift = drift
        self.tendency = tendency
        self.init = nn.Sequential(
            front.block(4, width),
            front.block(width, width),
            nn.Conv2d(width, CLASSES, 1),
        )
        self.encoder = nn.Sequential(
            front.block(air.CHANNELS, width), front.block(width, width)
        )
        self.wide = nn.Sequential(
            front.block(width, 2 * width, 2),
            front.block(2 * width, 2 * width),
            front.block(2 * width, 2 * width),
        )
        self.rates = nn.Sequential(
            front.block(3 * width, 2 * width),
            front.block(2 * width, width),
            nn.Conv2d(width, CLASSES**2, 1),
        )
        self.register_buffer("xy", coordinates())
        self.register_buffer("hour", basis())
        if drift:
            # Allow a smooth, bounded rain-bearing wind correction to the
            # initial physical motion. Only the fraction field moves with it.
            self.offset = nn.Sequential(
                front.block(3 * width, width), nn.Conv2d(width, 2, 1)
            )
            nn.init.zeros_(self.offset[-1].weight)
            nn.init.zeros_(self.offset[-1].bias)
        if tendency:
            self.change = nn.Sequential(
                nn.Conv2d(13, width, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(width, CLASSES, 1),
            )
            nn.init.zeros_(self.change[-1].weight)
            nn.init.zeros_(self.change[-1].bias)
        # A quiet start, with both dissipation and isolated fast formation possible.
        with torch.no_grad():
            self.init[-1].bias.copy_(torch.tensor([1.0, -0.7, -1.5, -3.0, -5.0]))
            d = torch.arange(CLASSES)
            jump = d[None] - d[:, None]
            prior = -(1.1 * jump.abs() + 0.75 * jump.clamp_min(0))
            self.rates[-1].bias.copy_(prior.flatten())

    def forward(
        self, x: Tensor, wind: Tensor, thermal: Tensor, *, static: bool = False
    ) -> Tensor:
        b = len(x)
        if (
            x.shape != (b, 6, air.CHANNELS, steer.CY, steer.CX)
            or thermal.shape
            != (b, 4 + (2 * observations.N if self.seeded else 0), steer.NY, steer.NX)
            or len(wind) != b
        ):
            raise ValueError("Invalid life cycle scene")
        start = self.init(thermal[:, :4]).softmax(1)
        if not static:
            a = self.encoder(x.flatten(0, 1))
            large = F.interpolate(
                self.wide(a), scale_factor=2, mode="bilinear", align_corners=False
            )
            context = torch.cat([a, large], 1)
            logits = self.rates(context)
            if self.drift:
                delta = F.avg_pool2d(self.offset(context).tanh(), 5, 1, 2)
                delta = F.pad(delta, steer.PAD).reshape(b, 6, -1)
                steps = (self.hour @ delta).reshape(b, 18, 2, steer.NY, steer.NX)
                wind = wind + 1.8 * torch.cat([steps[:, :1], steps], 1)
            logits = F.pad(logits, steer.PAD, mode="replicate").reshape(b, 6, -1)
            steps = (self.hour @ logits).reshape(
                b, 18, CLASSES, CLASSES, steer.NY, steer.NX
            )
            transitions = steps.softmax(3)
        loc = departure(wind, self.xy)
        memory = None
        if self.seeded:
            # Move the previous measured distribution to the initialization
            # time with the initial wind. Forecast changes have not begun.
            current, earlier = thermal[:, 4:].chunk(2, 1)
            xy = normalize(self.xy - 0.5 * wind[:, 0].permute(0, 2, 3, 1))
            past = transport(earlier[:, :1] * earlier, xy)
            support = transport(earlier[:, :1], xy)
            aligned = torch.cat(
                [0.5 * support, past[:, 1:] / support.clamp_min(1e-7)], 1
            )
            start = update(update(start, aligned), current)
            if self.tendency and not static:
                # Compare the current scan with a Lagrangian estimate of the
                # previous one. Missing returns contribute no growth signal.
                available = current[:, :1] * support
                evidence = torch.cat(
                    [
                        thermal[:, :4],
                        available,
                        available * current[:, 1:],
                        available * (current[:, 1:] - aligned[:, 1:]),
                    ],
                    dim=1,
                )
                memory = 2 * available * self.change(evidence).tanh()
        out = [start]
        for hour in range(18):
            if memory is not None:
                both = transport(torch.cat([out[-1], memory], 1), loc[:, hour])
                moved, memory = both.chunk(2, dim=1)
                # Adjust relative destination frequencies. Normalize every
                # transition row so no water-area category is lost or duplicated.
                rates = (steps[:, hour] + memory.unsqueeze(1)).softmax(2)
                out.append(transfer(moved, rates))
                memory = memory * 0.72
            else:
                moved = transport(out[-1], loc[:, hour])
                out.append(moved if static else transfer(moved, transitions[:, hour]))
        return torch.stack(out, 1)


def sensor(src: np.ndarray) -> np.ndarray:
    """Mean the two thermal observations over each 24 km square, retaining masks."""
    if src.shape != (2, steer.NY * 2, steer.NX * 2) or src.dtype != np.uint8:
        raise ValueError("Unexpected launch temperature mesh")
    valid = front.reduce((src > 0).astype("f"), 2)
    return np.concatenate(
        [front.reduce(front.normalized(src), 2) / valid.clip(0.01), valid]
    )


def launch(src: np.ndarray, radar: np.ndarray) -> np.ndarray:
    if (
        radar.shape != (2 * observations.N, *observations.SHAPE)
        or radar.dtype != np.uint8
    ):
        raise ValueError("Missing launch radar")
    return np.concatenate([sensor(src), radar.astype("f") / 255])


def measured(file: Path, tick: int) -> np.ndarray:
    with np.load(file) as f:
        if int(f["issue"]) != tick or str(f["version"]) != observations.VERSION:
            raise ValueError("Mismatched issue-time radar")
        return f["observed"]


def load(file: Path, device: str = "cpu") -> Lifecycle:
    m = torch.load(file, map_location="cpu", weights_only=True)
    if m["version"] != VERSION or m["air"] != air.VERSION or m["wind"] != spin.VERSION:
        raise ValueError("Different inputs or transition model")
    if m.get("seeded") and m.get("radar") != observations.VERSION:
        raise ValueError("Unrecognized radar analysis")
    model = Lifecycle(
        m["width"],
        seeded=m.get("seeded", False),
        drift=m.get("drift", False),
        tendency=m.get("tendency", False),
    )
    model.load_state_dict(m["model"])
    if not all(torch.isfinite(k).all() for k in model.state_dict().values()):
        raise ValueError("Nonfinite transition model")
    return model.eval().to(device)


@torch.inference_mode()
def estimate(
    net: Lifecycle,
    ctx: np.ndarray,
    wind: np.ndarray,
    src: np.ndarray,
    *,
    static: bool = False,
    radar: np.ndarray | None = None,
) -> np.ndarray:
    device = next(net.parameters()).device
    if ctx.dtype != np.int8 or not np.isfinite(wind).all():
        raise ValueError("Invalid issued field")
    if net.seeded != (radar is not None):
        raise ValueError("Selected lifecycle needs matching launch data")
    initial = sensor(src) if radar is None else launch(src, radar)
    fields = (ctx.astype("f") / 30, front.reduce(wind, 2), initial)
    state = net(*(torch.from_numpy(f[None]).to(device) for f in fields), static=static)
    if (state < 0).any() or not (abs(state.sum(2) - 1) < 1e-4).all():
        raise ValueError("Invalid propagated fractions")
    return exceedance(state[0]).clamp(0, 1).cpu().numpy()


def temper(
    fine: np.ndarray,
    resolved: np.ndarray,
    h: int,
    weight: float,
    *,
    no_radar: np.ndarray | None = None,
    core_only: bool = False,
) -> np.ndarray:
    """Adjust broad support, keeping spatial variation from the fine forecast.

    At every cell compare an independent transported fraction to a local
    average of 3 km exceedance. Apply a bounded adjustment in odds space
    while preserving exact zeros and ones. At short range prefer the
    initial radar. No fixed wet area, probability of precipitation, or
    user-specified center enters this correction.
    """
    import cv2

    if (
        not 1 <= h <= 18
        or not 0 <= weight <= 1
        or fine.shape != resolved.shape
        or fine.shape[-3] != 4
    ):
        raise ValueError("Incompatible event probabilities")
    for a in (fine, resolved):
        if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise ValueError("Invalid event forecast")
    if core_only and no_radar is None:
        raise ValueError("Core-only increments require a radar-free control")
    if not weight:
        return fine
    if core_only:
        # Resolve rain coverage at 24 km. For cores much smaller than a
        # coarse cell use only the radar contribution to its conditional
        # odds. Uniform cloud cover alone cannot drive a stronger core.
        cover = temper(fine, resolved, h, weight)
        cores = temper(fine, resolved, h, weight, no_radar=no_radar)
        cover[..., 2:, :, :] = cores[..., 2:, :, :]
        return np.minimum.accumulate(cover, axis=-3)
    if no_radar is None:
        local = np.empty_like(fine, dtype="f")
        n, m = fine.shape[-2:]
        for p, b in zip(fine.reshape(-1, n, m), local.reshape(-1, n, m), strict=True):
            b[:] = cv2.blur(
                p.astype("f", copy=False), (9, 9), borderType=cv2.BORDER_REPLICATE
            )
    else:
        # Two passes with exactly the same atmosphere and trajectory. Apply only
        # the information added by radar observations, avoiding a second vote
        # for the broad satellite cloud shield outside the radar domain.
        if (
            no_radar.shape != resolved.shape
            or not np.isfinite(no_radar).all()
            or no_radar.min() < 0
            or no_radar.max() > 1
        ):
            raise ValueError("Incompatible radar-free forecast")
        local = no_radar

    def odds(q: np.ndarray) -> np.ndarray:
        return (q + 1.0e-5) / (1.00001 - q)

    delta = np.log(odds(resolved) / odds(local))
    scale = weight if no_radar is not None else weight * min(1.0, h / 4.0)
    factor = np.exp(-scale * 2 * np.tanh(delta / 2))
    p = fine / (fine + (1 - fine) * factor)
    return np.minimum.accumulate(p, axis=-3).astype("f")


class Guidance:
    """Issue-locked coarse field for 3 km regional forecasts."""

    def __init__(
        self,
        net: Lifecycle,
        scene,
        goes: dict,
        history: dict,
        weight: float,
        *,
        innovation: bool = False,
    ) -> None:
        if not 0 <= weight <= 1:
            raise ValueError("Unsafe contribution")
        model = air.Analysis(scene.issue, scene.state, scene.raw_mw, goes, history)
        data = np.stack([a for _, _, a in model.evolve() if a is not None])
        temp = front.down(goes["data"][:2], 4)
        radar = None
        if net.seeded:
            s = observations.state(scene.launch_radar, scene.issue)
            radar = np.rint(255 * s).astype("u1")
        self.resolved = estimate(net, data, model.wave[0], temp, radar=radar)
        self.no_radar = None
        if innovation:
            if radar is None:
                raise ValueError("A radar increment requires a seeded model")
            self.no_radar = estimate(
                net, data, model.wave[0], temp, radar=np.zeros_like(radar)
            )
        self.weight = weight

    def apply(
        self, h: int, target, fine: np.ndarray, *, core_only: bool = False
    ) -> np.ndarray:
        from . import pacific_transport as tr

        pos = (target.xx - 3.5) / 8, (target.yy - 3.5) / 8
        p = tr.sample(self.resolved[h], *pos)
        prior = None if self.no_radar is None else tr.sample(self.no_radar[h], *pos)
        return temper(fine, p, h, self.weight, no_radar=prior, core_only=core_only)
