"""Forecast balloon profiles with a network that moves information between launches.

Inputs are the three latest eligible soundings and local and regional
temperature, moisture, pressure, wind and sky reports. The learned transport
weights are specific to each weather situation. No forecast grid enters here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from .archive import catalog
from .coverage import HORIZON
from .network import A_OFFSET, A_SCALE, S_OFFSET, S_SCALE, difference, station_features
from .records import LAGS, N_COEF, UPPER_LAGS, UPPER_STEPS, Window, basis, coordinates

VERSION = 1
HOURS = [0, 6, 12, 24]
NEARBY = [int(np.flatnonzero(LAGS == lag)[0]) for lag in HOURS]
SURFACE = [0, 1, 2, 3, 6, 9]
SUMMARY = len(SURFACE) * 2 + 2
WITH_GRADIENTS = SUMMARY + len(SURFACE) * 2
LEVELS = len(A_OFFSET)
WIDTH = len(A_OFFSET[0])
NODES = LEVELS * WIDTH
HEADS = 4
STEERING = (1, 2, 3, 5)  # 850, 700, 500, 300 hPa


def upstream_shift(profile: Tensor) -> Tensor:
    """Estimate 12 h source offsets in units of 600 km from the previous winds.

    The network can correct both components of the displacement. Taper very
    fast flow to keep some weight on nearer stations, including at the edges.
    """
    velocity = profile[:, :, STEERING, 2:4].transpose(1, 2)
    return -3.2 * torch.tanh(velocity * (1.852 * 12 / (600 * 3.2)))


@lru_cache(maxsize=1)
def weights() -> tuple[np.ndarray, np.ndarray]:
    """Two smoothing lengths with an explicit coverage measure for each scale."""
    sites = catalog()
    delta = difference(coordinates(sites["surface"]), coordinates(sites["balloons"]))
    d2 = (delta**2).sum(-1)
    radii = np.array([165.0, 425.0], np.float32)
    ker = np.exp(-0.5 * d2[None] / radii[:, None, None] ** 2)
    ker /= np.maximum(ker.sum(-1, keepdims=True), 1)
    return ker.reshape(-1, len(sites["surface"])), radii


@lru_cache(maxsize=1)
def contrasts() -> np.ndarray:
    """East and north moments in units of the narrower smoothing radius."""
    sites = catalog()
    edges = difference(coordinates(sites["surface"]), coordinates(sites["balloons"]))
    kernel, radius = weights()
    slopes = kernel[: len(edges), :, None] * (edges / radius[0])
    return slopes.transpose(2, 0, 1).reshape(-1, kernel.shape[1]).astype(np.float32)


def summarize(data: np.ndarray, gradients: bool = False) -> np.ndarray:
    """Same station summaries for past training observations and the latest run."""
    values = data[..., SURFACE].astype(np.float32)
    ok = np.isfinite(values)
    y = (values - np.array(S_OFFSET, np.float32)[SURFACE]) / np.array(S_SCALE, np.float32)[SURFACE]
    ker, _ = weights()
    view = (len(data), 2, -1, len(SURFACE))
    values = np.where(ok, y.clip(-6, 6), 0)
    support = ok.astype(np.float32)
    sums = (ker @ values).reshape(view)
    mass = (ker @ support).reshape(view)
    result = sums / np.maximum(0.14, mass)
    fields = [result[:, 0], result[:, 1] - result[:, 0], mass[..., 0].transpose(0, 2, 1)]
    if gradients:
        # Center independently for every variable and observation pattern.
        # Missing sites on one side must not create a front in a uniform field.
        kernel = contrasts()
        center = sums[:, :1] / np.maximum(1e-7, mass[:, :1])
        moment = (kernel @ values).reshape(view) - center * (kernel @ support).reshape(view)
        slope = np.clip(3 * moment / np.maximum(0.25, mass[:, :1]), -4, 4)
        fields.extend([slope[:, 0], slope[:, 1]])
    return np.concatenate(fields, axis=-1).astype(np.float16)


def inputs(window: Window, gradients: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Process an irregular operational cycle, matching the compact training store."""
    surface = window.surface[:, NEARBY]
    pooled = summarize(surface.reshape(-1, *surface.shape[-2:]), gradients)
    return tensors(
        window.hours,
        window.age,
        window.upper,
        pooled.reshape(len(surface), len(HOURS), -1, pooled.shape[-1]),
    )


def tensors(
    hours: np.ndarray, age: np.ndarray, sounding: np.ndarray, surface: np.ndarray
) -> tuple[Tensor, ...]:
    time = basis(hours)
    times = basis(hours[:, None] - age[:, None] + UPPER_STEPS * 12)
    clock = np.column_stack((time, age / 12)).astype(np.float32)
    return (
        torch.from_numpy(sounding.astype(np.float32, copy=False)),
        torch.from_numpy(surface.astype(np.float32)),
        torch.from_numpy(clock),
        torch.from_numpy(times),
    )


class Transport(nn.Module):
    """Mix upwind information using learned displacements and directional spread."""

    def __init__(self, xyz: np.ndarray, width: int) -> None:
        super().__init__()
        d = difference(xyz, xyz).astype(np.float32) / 600.0
        # Distances are signed, from a destination to each potential source.
        dx, dy = torch.from_numpy(d).unbind(-1)
        self.register_buffer("east", dx, persistent=False)
        self.register_buffer("north", dy, persistent=False)
        self.register_buffer("radius", dx.square() + dy.square(), persistent=False)
        self.register_buffer(
            "upstream", torch.tensor([-0.15, -0.75, -1.35, -2.2])[None, :, None, None], persistent=False
        )
        self.register_buffer(
            "scale", torch.tensor([0.55, 0.72, 0.96, 1.25])[None, :, None, None], persistent=False
        )
        self.attention = nn.Linear(width, HEADS * 3)
        nn.init.zeros_(self.attention.weight)
        nn.init.zeros_(self.attention.bias)
        self.content = nn.Linear(width, width, bias=False)

    def forward(self, x: Tensor, wind: Tensor | None = None) -> Tensor:
        n, stations, width = x.shape
        v = self.content(x).view(n, stations, HEADS, -1).transpose(1, 2)
        shift = self.attention(x).view(n, stations, HEADS, 3).transpose(1, 2)
        q = self.upstream
        r = 1.8 * torch.tanh(shift[..., 1:2])
        if wind is not None:
            offset = upstream_shift(wind)
            q = 0.25 * q + 0.75 * offset[..., :1]
            r = r + 0.75 * offset[..., 1:2]
        q = q + 1.7 * torch.tanh(shift[..., 0:1])
        scale = self.scale * torch.exp(0.74 * torch.tanh(shift[..., 2:3]))
        energy = (self.east * q + self.north * r - 0.5 * self.radius) / scale.square()
        advected = energy.softmax(-1) @ v
        return advected.transpose(1, 2).reshape(n, stations, width)


class AirNet(nn.Module):
    """Recurrent graph updates on the twice-daily radiosonde clock."""

    def __init__(
        self, width: int = 72, dropout: float = 0.075, gradients: bool = False, steering: bool = False
    ) -> None:
        super().__init__()
        self.width = width
        self.gradients = gradients
        self.steering = steering
        self.lower_width = WITH_GRADIENTS if gradients else SUMMARY
        points = coordinates(catalog()["balloons"])
        self.register_buffer("sites", station_features(points), persistent=False)
        self.register_buffer("center", torch.tensor(A_OFFSET, dtype=torch.float32), persistent=False)
        self.register_buffer("scale", torch.tensor(A_SCALE, dtype=torch.float32), persistent=False)
        self.transport = Transport(points, width)
        count = 2 * len(UPPER_LAGS) * NODES + len(HOURS) * self.lower_width + 3 + N_COEF + 1
        self.encoder = nn.Sequential(
            nn.Linear(count, 128), nn.SiLU(), nn.Dropout(dropout), nn.Linear(128, width)
        )
        self.norm = nn.LayerNorm(width)
        self.step = nn.Sequential(
            nn.Linear(width * 2 + N_COEF + 4, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )
        self.read = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, NODES)
        )

    def forward(self, observed: Tensor, lower: Tensor, init: Tensor, valid: Tensor) -> Tensor:
        b, _, n = observed.shape[:3]
        sites = self.sites.expand(b, -1, -1)
        normalized = ((observed - self.center) / self.scale).clamp(-5, 5)
        ua = torch.cat((normalized.nan_to_num(), torch.isfinite(observed).float()), dim=-1)
        initial = torch.cat(
            (
                ua.transpose(1, 2).flatten(2),
                lower[..., : self.lower_width].transpose(1, 2).flatten(2),
                sites,
                init[:, None].expand(-1, n, -1),
            ),
            dim=-1,
        )
        state = self.encoder(initial)
        last = normalized[:, 0].nan_to_num()
        output = []
        for i in range(len(UPPER_STEPS)):
            x = self.norm(state)
            previous = output[-1] if i else last
            wind = self.center + self.scale * previous if self.steering else None
            info = self.transport(x, wind)
            pos = torch.cat(
                [
                    sites,
                    valid[:, i, None].expand(-1, n, -1),
                    sites.new_full((b, n, 1), i / (len(UPPER_STEPS) - 1)),
                ],
                dim=-1,
            )
            increment = self.step(torch.cat((x, info, pos), dim=-1))
            state = state + increment
            output.append(self.read(state).view(b, n, LEVELS, WIDTH) + last * (0.58 ** (i + 1)))
        return self.center + self.scale * torch.stack(output, dim=1)


def speed_adjust(profile: np.ndarray, age: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Modest paired wind scaling. Preserve direction and avoid changing calm vectors."""
    result = profile.copy()
    lead = (12 * UPPER_STEPS[None, :] - age[:, None]).clip(0, HORIZON).astype(np.float32)
    # Large vectors already capture the strong flow. Dampen their correction.
    scale = (0.83 + lead / 138)[:, :, None, None]
    vectors = result[..., 2:4]
    amplitude = np.linalg.norm(vectors, axis=-1)
    vectors *= (1 + gains * scale * 24 / (24 + amplitude))[..., None]
    return result


def combine(
    original: np.ndarray,
    alternative: np.ndarray,
    age: np.ndarray,
    coef: np.ndarray,
    gains: np.ndarray,
    thermal: np.ndarray,
) -> np.ndarray:
    """Combine only forecast anchors. Interpolation still starts at the observed launch."""
    blended = original + (alternative - original) * coef
    blended = speed_adjust(blended, age, gains)
    blended[..., :2] += thermal
    blended[..., 1] = np.minimum(blended[..., 0], blended[..., 1])
    if not np.isfinite(blended).all() or np.any(np.diff(blended[..., 4], axis=-1) < 120.0):
        raise ValueError("Invalid predicted pressure levels")
    return blended


class AirBlend:
    """A calibrated companion forecast used exclusively by the upper-air maps and columns."""

    def __init__(self, models: list[AirNet], info: dict) -> None:
        self.models = [m.eval() for m in models]
        self.info = info
        self.coef = np.array(info["weights"], np.float32)
        self.gains = np.array(info["wind"], np.float32)
        self.thermal = np.array(info["thermal"], np.float32)
        if (
            self.coef.shape != (LEVELS, WIDTH)
            or self.gains.shape != (LEVELS,)
            or self.thermal.shape != (LEVELS, 2)
            or not np.array_equal(self.coef[:, 2], self.coef[:, 3])
            or not np.all((self.coef >= 0) & (self.coef <= 1))
            or not np.all((self.gains >= 0) & (self.gains <= 0.36))
            or not np.all(np.abs(self.thermal) <= 1.25)
        ):
            raise ValueError("Invalid upper-air blend")
        self.enabled = bool(np.any(self.coef) or np.any(self.gains) or np.any(self.thermal))

    @classmethod
    def load(cls, path: Path) -> AirBlend:
        from .training import site_signature

        state = torch.load(path, map_location="cpu", weights_only=True)
        members = []
        for m in state["members"]:
            info = m["info"]
            if info["inventory"] != site_signature() or info["version"] != VERSION:
                raise ValueError("Incompatible air network")
            model = AirNet(
                info["width"], info["dropout"], info.get("gradients", False), info.get("steering", False)
            )
            model.load_state_dict(m["weights"])
            members.append(model)
        if not members or [item["info"] for item in state["members"]] != state["info"]["models"]:
            raise ValueError("Missing or mismatched balloon networks")
        return cls(members, state["info"])

    @torch.inference_mode()
    def predict(self, window: Window, original: np.ndarray) -> np.ndarray:
        values = inputs(window, gradients=any(model.gradients for model in self.models))
        alternate = np.mean([model(*values).numpy() for model in self.models], axis=0)
        return combine(original, alternate, window.age, self.coef, self.gains, self.thermal)
