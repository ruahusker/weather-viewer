"""Use out-of-sample radar transition fits without consulting any radar images.

Only pressure, surface wind and moisture forecasts, the trained fractional
coverage estimates and the local forecast tendency at this hour enter.
The paired radar outcomes used to estimate the weights are never predictors.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_moisture import (
    column_change,
    echo_fit,
    echo_joint,
    echo_joint_fit,
    echo_training,
    storm_fit,
    storm_labels,
    storm_motion,
)
from scripts.fart_moisture.diagnostics import SUBSET
from scripts.fart_moisture.environment import STRIDE, TILE
from scripts.fart_moisture.forecasts import sha


@dataclass
class Tables:
    tag: str
    group: str
    nets: dict[int, echo_joint.Joint]

    @classmethod
    def load(cls, path: Path, final: bool = False) -> Tables:
        signature = sha(path)
        results = {}
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            if (
                meta["code"] != echo_joint_fit.identity()
                or meta["inputs"] != echo_fit.RECEIPT
                or set(meta["times"]) != {str(i) for i in range(-1, 4)}
                or f["valid"].shape != (6576,)
                or not np.isfinite(f["stats"]).all()
            ):
                raise ValueError("Changed development record")
            group = meta["group"]
            for key in [-1] if final else range(storm_fit.K):
                net = echo_joint.Joint(group, meta["hidden"])
                params = {
                    name: torch.from_numpy(f[f"{key}_{name}"])
                    for name in net.state_dict()
                }
                net.load_state_dict(params)
                results[key] = net.eval()
        return cls(signature, group, results)

    @torch.inference_mode()
    def predict(self, raw: np.ndarray, mask: np.ndarray, key: int) -> np.ndarray:
        if raw.shape != (*mask.shape, len(storm_labels.COLUMNS)) or mask.dtype != bool:
            raise ValueError("Weather mask mismatch")
        where = [storm_labels.COLUMNS.index(n) for n in echo_training.COLUMNS]
        features = echo_joint.features(raw[mask][:, where].astype("f2"), self.group)
        out = np.zeros((*mask.shape, 8), "f")
        joint, _ = self.nets[key](torch.from_numpy(features))
        z = joint.numpy()
        a, b, c, d = np.moveaxis(z, -1, 0)
        past = c + d
        present = b + d
        onset = b / (a + b).clip(0.000001)
        sustain = d / past.clip(0.000001)
        out[mask] = np.concatenate([present, past, onset, sustain], -1).clip(0, 1)
        if not np.isfinite(out).all():
            raise ValueError("Invalid learned response")
        return out

    def grid(self, raw: np.ndarray, sampler: Interpolation, key: int) -> np.ndarray:
        coarse = self.predict(raw, sampler.mask, key)
        return np.concatenate(
            [
                sampler.interpolate(coarse),
                sampler.interpolate(np.roll(coarse, 4, axis=-1)),
            ],
            -1,
        ).clip(0, 1)

    def patch(self, row: dict, final: bool = False) -> np.ndarray:
        valid = int(row["valid"]) + 1 - int(row["offset"])
        key = -1 if final else int(storm_fit.group(np.array([valid]))[0])
        raw = storm_labels.extract(row)
        return self.grid(
            raw, Interpolation(row["coarse"], (TILE, TILE), TILE // 2 % STRIDE), key
        )


def inputs(
    mask: np.ndarray,
    wx: np.ndarray,
    local: np.ndarray,
    coverage: np.ndarray,
    changes: np.ndarray,
    flow: np.ndarray,
    height: np.ndarray,
    lead: int,
) -> np.ndarray:
    """Assemble the exact deployable predictors without an extra image generator."""
    blank = np.zeros((*mask.shape, 3), "f")
    return storm_labels.weather(
        mask, wx, local, blank[..., :2], coverage, blank, changes, flow, height, lead
    )


def diagnostic(row: dict) -> np.ndarray:
    """Verify that missing archived companion fields have zero effect."""
    flow = storm_motion.Wind.from_patch(row).layer("700", 0.83)[SUBSET] / 5
    return inputs(
        row["coarse"],
        row["wx"][SUBSET].astype("f"),
        row["surface"].astype("f"),
        row["forecast"][1].astype("f"),
        row["columns"].astype("f"),
        flow,
        row["air"][..., 5].astype("f"),
        int(row["lead"]),
    )


def national(
    field: object, fine: np.ndarray, probability: np.ndarray, h: int
) -> np.ndarray:
    """Mirror the half-precision forecast intermediate used on the M1."""
    previous, current = field.history[-2], field.history[-1]
    pressure = field.geo.mask
    wx = np.zeros((*pressure.shape, 5), "f")
    local = np.zeros((*pressure.shape, 7), "f")
    part = fine[field.site].astype("f2").astype("f")
    wx[pressure] = part[:, [0, 1, 2, 10, 11]]
    local[pressure] = part[:, 3:10]
    flow = storm_motion.Wind.read(field.geo, current, field.sample).layer("700", 0.83)
    d = column_change.moist(field.geo, previous, current).astype("f2").astype("f")
    return inputs(
        pressure,
        wx,
        local,
        probability.astype("f2").astype("f"),
        d,
        flow[2::5, 2::5] / 5,
        current[..., 5],
        h,
    )
