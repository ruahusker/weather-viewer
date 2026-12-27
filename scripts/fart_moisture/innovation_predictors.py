"""Observation-minus-forecast and successive-run predictors, without labels.

The forecast may be behind a strengthening pressure system. Distinguish
the error that has already arrived, its movement across the observing
network, and the correction the newer FART run has already made. Inputs
end at launch. Station fields use mph and pressure in hPa minus 1000.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from scripts.fart_moisture import innovation_input as source
from scripts.fart_moisture import pressure_dynamics as dyn

# Robust limits on report minus forecast. Preserve real synoptic events.
LIMIT = np.array([24.0, 24.0, 36.0, 36.0, 14.0], "f")
HISTORY = (6, 12, 24)
L, T, W, D, S, F, A, H = (
    "launch",
    "trend",
    "wide",
    "domain",
    "shift",
    "forecast",
    "air",
    "hour",
)


def smooth(op: dyn.Operator, fields: np.ndarray) -> np.ndarray:
    """Normalize over valid observations. Fade poorly supported regions."""
    valid = np.isfinite(fields)
    m = fields.shape[-1]
    joined = np.concatenate((np.where(valid, fields, 0), valid), axis=-1)
    block = op.apply(joined, gradients=False)[0]
    return block[..., :m] / np.maximum(block[..., m:], 0.24)


@dataclass
class Upwind:
    indices: np.ndarray
    weights: np.ndarray

    def gather(self, fields: np.ndarray) -> np.ndarray:
        if fields.ndim != 3 or fields.shape[:2] != self.weights.shape[:2]:
            raise ValueError("Expected batch, station and variable")
        # Join only a few fields at once. Keep measurements missing.
        out = []
        batch = np.arange(len(fields))[:, None, None]
        for field in fields.transpose(2, 0, 1):
            a = field[batch, self.indices]
            ok = np.isfinite(a)
            den = (ok * self.weights).sum(-1)
            num = (np.where(ok, a, 0) * self.weights).sum(-1)
            out.append(num / den.clip(0.24))
        return np.stack(out, -1)


class Context:
    """Forecast pressure gradients provide a rough steering direction.

    The trajectory is deliberately shorter than the full forecast and
    limited to the station network. It moves only a spatial error estimate.
    The pressure forecast itself remains at its valid location and time.
    """

    def __init__(self, locations: np.ndarray):
        self.local = dyn.Operator.create(locations, 150.0, min(52, len(locations)))
        self.wide = dyn.Operator.create(locations, 490.0, min(245, len(locations)))
        self.position, self.east, self.north = dyn.unit(locations)
        self.tree = cKDTree(self.position)
        # 1 hPa per 100 km is 0.001 Pa/m. Avoid singularity near the equator.
        self.rate = (
            0.001 / (1.20 * 1.4584e-4 * np.maximum(self.position[:, 2], 0.30))
        ).astype("f")

    def upwind(self, initial: np.ndarray, lead: np.ndarray) -> Upwind:
        if (
            initial.ndim != 3
            or initial.shape[1:] != (len(self.position), 5)
            or not np.isfinite(initial).all()
            or lead.shape != (len(initial),)
        ):
            raise ValueError("Invalid projected pressure")
        _, gx, gy = self.local.apply(initial[..., 4:5])
        # Blend forecast gradient wind and surface flow, m/s.
        u = 0.72 * (-gy[..., 0]) * self.rate + 0.28 * 0.44704 * initial[..., 2]
        v = 0.72 * gx[..., 0] * self.rate + 0.28 * 0.44704 * initial[..., 3]
        direction = self.east * u[..., None] + self.north * v[..., None]
        duration = (18.0 * (1.0 - np.exp(-lead.astype("f") / 22.0)))[:, None] * 3.6
        length = np.minimum(duration, 750.0 / np.maximum(np.hypot(u, v), 0.01))
        loc = self.position - direction * (length / dyn.RADIUS)[..., None]
        loc /= np.linalg.norm(loc, axis=-1, keepdims=True)
        d, i = self.tree.query(loc, k=min(58, len(self.position)))
        d = (d * dyn.RADIUS / 235.0).astype("f")
        # Fade if the nearest station itself is far outside useful range.
        w = np.exp(-0.50 * d * d)
        w /= w.sum(-1, keepdims=True).clip(1e-4)
        return Upwind(i, w * np.exp(-0.5 * np.maximum(d[..., :1] - 0.5, 0.0) ** 2))

    def matrix(self, h: source.History, field: int = 4) -> tuple[np.ndarray, list[str]]:
        h.validate(len(self.position))
        if not 0 <= field < 5:
            raise ValueError("Unknown station variable")
        arrays = []
        keys = []

        def put(group: str, key: str, data: np.ndarray) -> None:
            keys.append(group + "_" + key)
            arrays.append(data.astype("f", copy=False))

        now = h.current[:, 0]
        # F00 already copies available reports. Error at F00 measures only
        # quality control. The shortest independent forecast is six hours.
        for_hist = (h.reports[:, None] - h.earlier[:, :, :2]).clip(-LIMIT, LIMIT)
        older = for_hist[:, :, -1]
        trends = older - for_hist[:, :, 0]
        change = h.current[:, -1, None] - h.earlier[:, :, 2]
        shift = self.upwind(now, h.lead)
        for j, k in enumerate(("temp", "dew", "u", "v", "slp")):
            if j == field:
                continue
            m = np.stack([older[:, 0, :, j], older[:, 1, :, j], trends[:, 2, :, j]], -1)
            local = smooth(self.local, m)
            for i, name in enumerate(("six", "twelve", "rise")):
                put(A, k + "_" + name, local[..., i])
        instant = older[:, 0, :, field]
        stack = np.concatenate(
            [
                older[..., field].transpose(0, 2, 1),
                trends[:, 1:, :, field].transpose(0, 2, 1),
            ],
            axis=-1,
        )
        labels = [
            *(f"miss{i}" for i in HISTORY),
            *(f"delta{i}" for i in HISTORY[1:]),
        ]
        is_good = np.isfinite(stack)
        local = smooth(self.local, stack)
        wide = smooth(self.wide, stack)
        domain = np.nansum(stack, axis=1, keepdims=True, dtype=float) / is_good.sum(
            axis=1, keepdims=True
        ).clip(0.24 * stack.shape[1])
        upstream = shift.gather(stack)
        put(L, "point", np.where(np.isfinite(instant), instant, 0))
        for i, name in enumerate(labels):
            put(L if i == 0 else T, name, local[..., i])
            put(W, name, wide[..., i])
            put(S, name, upstream[..., i])
            put(D, name, np.broadcast_to(domain[..., i], instant.shape))
        # Every old run was computed with reports no newer than its own
        # launch. At long leads some of these old forecasts end too early.
        # Never substitute an earlier valid time for one of those hours.
        for i, lag in enumerate(HISTORY):
            delta = change[:, i, :, field]
            finite = np.isfinite(delta)
            put(F, f"revision{lag}", np.where(finite, delta, 0))
            put(F, f"wide{lag}", smooth(self.wide, delta[..., None])[..., 0])
        horizon = (h.lead - 36.0)[:, None] / 24.0
        for k, m in zip(keys.copy(), arrays.copy(), strict=True):
            if k.split("_")[0] in (L, T, W, S, D):
                put(H, k, m * horizon)
        out = np.stack(arrays, axis=-1)
        if len(set(keys)) != len(keys) or not np.isfinite(out).all():
            raise ValueError("Missing error predictor")
        return out, keys
