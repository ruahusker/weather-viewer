"""Precipitation specialist using only observations and PlainsNet's own predictions.

A local plane through forecast cells estimates wind convergence, pressure and
moisture gradients. Match its reference cells exactly between retrospective
station samples and operational maps. The network also sees initial present
weather and the vertical temperature and moisture structure above each point.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, vstack
from scipy.spatial import cKDTree
from torch import Tensor, nn

from . import freezing
from .archive import catalog
from .coverage import HORIZON, NATIONAL
from .forecast import constrain
from .interpolation import xy
from .local_bias import locations
from .products import INTENSITY
from .records import basis, coordinates
from .training import site_signature

VERSION = 1
NAMES = ("pop", "pop6", "snow", "thunder", "wet_inches", "ice", "tenth", "half")
DIRECT = INTENSITY
PRIOR = (10, 17, 12, 13, 11)
GROUPS = ((1, 3), (4, 12), (13, 24), (25, 48)) + (((49, 60),) if NATIONAL else ())


def gradients(source: np.ndarray, points: np.ndarray) -> tuple[csr_matrix, ...]:
    """Regularized regional mean and east/north slopes per 100 km."""
    p = xy(source) / 100
    tree = cKDTree(p)
    k = min(len(source), 32)
    if k < 3:
        raise ValueError("Missing neighborhood")
    blocks = []
    for section in np.array_split(xy(points) / 100, (len(points) + 4095) // 4096):
        dist, indices = tree.query(section, k=k)
        weight = np.exp(-0.72 * dist**2) * (1 - (dist / dist[:, -1:].clip(0.1)) ** 2) ** 2
        weight /= weight.sum(1, keepdims=True)
        delta = p[indices] - section[:, None]
        delta -= np.einsum("ij,ijd->id", weight, delta)[:, None, :]
        weighted = weight[:, :, None] * delta
        cov = delta.transpose(0, 2, 1) @ weighted
        slope = np.linalg.solve(cov + 0.065 * np.eye(2), weighted.transpose(0, 2, 1))
        ptr = np.arange(0, indices.size + 1, k, dtype=np.int32)
        blocks.append(
            tuple(
                csr_matrix(
                    (channel.ravel().astype(np.float32), indices.ravel(), ptr), shape=(len(indices), len(p))
                )
                for channel in (weight, slope[:, 0], slope[:, 1])
            )
        )
    return tuple(vstack(parts, format="csr") for parts in zip(*blocks))


def project(operator: csr_matrix, data: np.ndarray) -> np.ndarray:
    """Data shape is (batch, source location, channel)."""
    n, count, width = data.shape
    packed = data.transpose(1, 0, 2).reshape(count, -1)
    return (operator @ packed).reshape(-1, n, width).transpose(1, 0, 2)


class Environment:
    """Geometry reused for the complete forecast or retrospective archive."""

    def __init__(
        self, points: np.ndarray, reference: np.ndarray | None = None, *, selection: slice = slice(None)
    ) -> None:
        _, sites = locations()
        self.ref = np.arange(len(sites)) if reference is None else reference
        if not np.array_equal(points[self.ref], sites):
            raise ValueError("Forecast layout does not contain the reference cells in station order")
        # A publication block still reads the full national set of station
        # anchors. Splitting the output cannot create seams at block edges.
        self.selection = selection
        points = self.points = points[selection]
        self.smooth, self.east, self.north = gradients(sites, points)
        # These three channels always use the exact same neighbor indices.
        for component in (self.east, self.north):
            component.indices = self.smooth.indices
            component.indptr = self.smooth.indptr
        raw = coordinates(catalog()["surface"])
        dist, index = cKDTree(xy(raw)).query(xy(points), k=12)
        w = np.exp(-0.5 * (dist / 52.0) ** 2)
        w *= (1 - (dist / dist[:, -1:].clip(0.1)) ** 2) ** 2
        self.local = csr_matrix(
            (w.ravel().astype(np.float32), index.ravel(), np.arange(0, index.size + 1, 12)),
            shape=(len(points), len(raw)),
        )

    def initial(self, observed: np.ndarray) -> np.ndarray:
        """Weighted fractions of nearby stations reporting precipitation at launch."""
        flags = observed[..., 12:16]
        known = np.isfinite(flags).astype(np.float32)
        return project(self.local, np.nan_to_num(flags)) / (0.12 + project(self.local, known))

    def flow(self, f: np.ndarray) -> np.ndarray:
        """Estimate broad weather gradients on a common grid, including at the border."""
        src = f[:, self.ref]
        f = f[:, self.selection]
        means = project(self.smooth, src[..., [0, 1, 6, 7, 10, 12, 13]])
        values = src[..., [0, 1, 2, 3, 6]]
        dx, dy = project(self.east, values), project(self.north, values)
        divergence = dx[..., 2] + dy[..., 3]
        vorticity = dx[..., 3] - dy[..., 2]
        # Temperature and dew point gradients relative to the wind.
        advection = -f[..., 2:3] * dx[..., :2] - f[..., 3:4] * dy[..., :2]
        contrasts = np.hypot(dx[..., :2], dy[..., :2])
        return np.concatenate(
            (means, dx, dy, divergence[..., None], vorticity[..., None], advection, contrasts), axis=-1
        )

    def features(
        self, valid: np.ndarray, lead: np.ndarray, f: np.ndarray, upper: np.ndarray, initial: np.ndarray
    ) -> np.ndarray:
        """Produce features for (forecast instances, locations, channels)."""
        flow = self.flow(f)
        f, upper = f[:, self.selection], upper[:, self.selection]
        n, count = f.shape[:2]
        weather = f.copy()
        probs = [10, 12, 13, 14, 15, 16, 17]
        p = weather[..., probs].clip(1e-5, 1 - 1e-5)
        weather[..., probs] = np.log(p / (1 - p))
        weather[..., 11] = np.log(f[..., 11].clip(0.01, 4))
        ts = (f[..., 0] - 32) / 1.8
        dew = (f[..., 1] - 32) / 1.8
        spread = f[..., 9] / 1.8
        surface = np.stack((ts - dew, ts.clip(-5, 5), (ts / spread).clip(-4, 4)), -1)
        clock = np.column_stack((basis(valid)[:, [1, 2, 5, 6]], lead, np.log1p(lead))).astype(np.float32)
        # Ignore pressure levels below the local terrain. Keep explicit flags
        # for the low levels that are sometimes absent in western Kansas/NE.
        z = self.points[:, 2]
        t, td, u, v, height = upper[..., :6, :].transpose(3, 0, 1, 2)
        above = height > z[:, None]
        vertical = np.stack((t, t - td, u, v), -1)
        vertical = np.where(above[..., None], vertical, 0).reshape(n, count, -1)
        warm = np.maximum(np.where(above[..., :3], t[..., :3], 0), 0).max(-1)
        aloft = np.stack(
            (
                warm,
                warm - ts,
                t[..., 2] - t[..., 3],
                ts - t[..., 2],
                u[..., 3] - f[..., 2] / 1.15078,
                v[..., 3] - f[..., 3] / 1.15078,
            ),
            -1,
        )
        return np.concatenate(
            (
                weather,
                surface,
                np.broadcast_to(clock[:, None], (n, count, len(clock[0]))),
                np.broadcast_to(z[None, :, None], (n, count, 1)),
                initial,
                flow,
                vertical,
                above[..., :2],
                aloft,
            ),
            axis=-1,
        ).astype(np.float32, copy=False)


class PrecipNet(nn.Module):
    """Bounded adjustments plus nested exceedance and winter-event probabilities."""

    def __init__(self, width: int, hidden: int = 72) -> None:
        super().__init__()
        self.hidden = hidden
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.layers = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(hidden, len(NAMES)),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x: Tensor, prior: Tensor) -> Tensor:
        z = self.layers(((x - self.center) / self.scale).clamp(-7, 7))
        logits = torch.logit(prior[:, :4], eps=1e-5)
        adjusted = torch.sigmoid(logits + z[:, :4].clamp(-4, 4))
        amount = 0.01 + (prior[:, 4] - 0.01).clamp_min(0.002) * z[:, 4].clamp(-1.4, 1.4).exp()
        ice = torch.sigmoid(0.4 * logits[:, 0] + 0.45 * logits[:, 2] - 2.9 + z[:, 5])
        # Conditional on a wet hour, then conditional on the lower threshold.
        tenth = torch.sigmoid(z[:, 6] - 1.2)
        half = torch.sigmoid(z[:, 7] - 1.8)
        return torch.cat((adjusted, torch.stack((amount.clamp(0.01, 4), ice, tenth, half), 1)), 1)


@dataclass
class Precipitation:
    network: PrecipNet
    weights: np.ndarray
    info: dict

    def save(self, path: Path) -> None:
        temp = path.with_suffix(".tmp")
        torch.save(
            {
                "version": VERSION,
                "inventory": site_signature(),
                "info": self.info,
                "state": self.network.state_dict(),
                "hidden": self.network.hidden,
                "weights": torch.from_numpy(self.weights),
            },
            temp,
        )
        temp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Precipitation:
        obj = torch.load(path, weights_only=True, map_location="cpu")
        if obj["inventory"] != site_signature() or obj["version"] != VERSION:
            raise ValueError("Incompatible precipitation parameters")
        net = PrecipNet(len(obj["state"]["center"]), obj["hidden"])
        net.load_state_dict(obj["state"])
        weights = obj["weights"].numpy()
        if (
            weights.shape != (HORIZON + 1, 5)
            or not np.all((weights >= 0) & (weights <= 1))
            or weights[0].any()
        ):
            raise ValueError("Invalid precipitation response")
        return cls(net.eval(), weights, obj["info"])

    @torch.inference_mode()
    def predict(self, inputs: np.ndarray, prior: np.ndarray) -> np.ndarray:
        chunks = []
        for i in range(0, len(inputs), 16384):
            part = slice(i, i + 16384)
            chunks.append(
                self.network(torch.from_numpy(inputs[part]), torch.from_numpy(prior[part])).numpy()
            )
        out = np.concatenate(chunks)
        if "freezing" in self.info:
            out[:, 5] = freezing.predict(inputs, self.info["freezing"])
        if not np.isfinite(out).all():
            raise ValueError("Non-finite precipitation prediction")
        return out

    def update(
        self, lead: np.ndarray | int, forecast: np.ndarray, predicted: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Blend only supported fields. Exceedances must be nested within the final PoP."""
        fields = forecast.copy()
        base = fields[:, PRIOR]
        fields[:, PRIOR] = base + self.weights[lead] * (predicted[:, :5] - base)
        fields = constrain(fields)
        return fields, self.probabilities(fields[:, 10], fields[:, 11], predicted)

    @staticmethod
    def probabilities(wet: np.ndarray, conditional: np.ndarray, predicted: np.ndarray) -> np.ndarray:
        # The expected depth must be sufficient for both exceedance forecasts.
        floor = predicted[:, 6] * (0.09 + 0.40 * predicted[:, 7])
        fraction = np.clip((conditional - 0.01) / floor.clip(1e-8), 0, 1)
        tenth = wet * predicted[:, 6] * fraction
        return np.column_stack((predicted[:, 5], tenth, tenth * predicted[:, 7]))
