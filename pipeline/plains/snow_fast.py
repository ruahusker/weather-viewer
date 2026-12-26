"""CPU inference for the observation-trained snow depth and cover companion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -40.0, 40.0)
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x_c))


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_np(x)


def _softplus_np(x: np.ndarray) -> np.ndarray:
    # Numerically stable float32 softplus
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, np.float32(0.0))


def predict_numpy(arrays: dict[str, np.ndarray], x: np.ndarray, chunk: int = 32768) -> np.ndarray:
    """Exact pure-NumPy float32 forward pass matching SnowStudentMLP."""
    center = arrays["center"]
    scale = arrays["scale"]
    w1, b1 = arrays["w1"], arrays["b1"]
    w2, b2 = arrays["w2"], arrays["b2"]
    w3, b3 = arrays["w3"], arrays["b3"]
    out = np.empty((len(x), 2), dtype=np.float32)
    for i in range(0, len(x), chunk):
        xb = x[i : i + chunk].astype(np.float32, copy=False)
        xn = np.clip((xb - center) / scale, np.float32(-8.0), np.float32(8.0))
        h = _silu_np(xn @ w1 + b1)
        h = _silu_np(h @ w2 + b2)
        z = h @ w3 + b3
        remaining = xb[:, 0] * _sigmoid_np(z[:, 0] + np.float32(1.6))
        new = _softplus_np(z[:, 1] - np.float32(3.0))
        mean = np.clip(remaining + new, np.float32(0.0), np.float32(60.0))
        chance = np.minimum(_sigmoid_np(z[:, 2] - np.float32(2.2)), mean)
        out[i : i + chunk, 0] = mean
        out[i : i + chunk, 1] = chance
    return out


class SnowFast:
    """Use the same 76 launch and forecast features as the verified snow network."""

    def __init__(self, folder: Path) -> None:
        from . import ground
        from .training import site_signature

        meta = json.loads((folder / "metadata.json").read_bytes())
        if (
            meta["version"] != 1
            or meta["student"] != "snow_fast_silu_mlp"
            or meta["inventory"] != site_signature()
            or meta["ground"] != ground.VERSION
            or meta["sites"] != ground.inventory()[2]
            or (meta["in_dim"], meta["h1"], meta["h2"]) != (76, 96, 64)
        ):
            raise ValueError("Incompatible fast snow features")
        shapes = {
            "center": (76,), "scale": (76,), "w1": (76, 96), "b1": (96,),
            "w2": (96, 64), "b2": (64,), "w3": (64, 3), "b3": (3,),
        }
        with np.load(folder / "snow_student.npz", allow_pickle=False) as model:
            self.arrays = dict(model)
        if (
            set(self.arrays) != set(shapes)
            or any(
                a.dtype != np.float32 or a.shape != shapes[k] or not np.isfinite(a).all()
                for k, a in self.arrays.items()
            )
            or (self.arrays["scale"] <= 0).any()
        ):
            raise ValueError("Invalid fast snow parameters")

    def predict(self, data: np.ndarray) -> np.ndarray:
        result = predict_numpy(self.arrays, data)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite fast snow prediction")
        return result
