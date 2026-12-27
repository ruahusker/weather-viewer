"""Forecast weather to eight blinded probabilities. No radar targets are read."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_lifetime import response, train
from scripts.fart_moisture import echo_tables, storm_fit
from scripts.fart_moisture.forecasts import sha


def expand(raw: np.ndarray, sample: Interpolation) -> np.ndarray:
    return np.concatenate(
        (sample.interpolate(raw), sample.interpolate(np.roll(raw, 4, axis=-1))), axis=-1
    ).clip(0.0, 1.0)


def key(row: dict, development: bool) -> int:
    valid = int(row["valid"])
    offset = int(row["offset"])
    if development:
        if offset not in (0, 1):
            raise ValueError("Expect a 2025 pair")
        # The second hour assigns both scans to the same test week, even at midnight.
        return int(storm_fit.group(np.array([valid + 1 - offset]))[0])
    if valid < storm_fit.timestamp(2026):
        raise ValueError("All-year weights require a later date")
    return -1


@dataclass
class Model:
    mode: str
    tag: str
    nets: dict[int, response.Hazard]

    @classmethod
    def open(cls, path: Path, seal: str, development: bool = False) -> Model:
        if sha(path) != seal:
            raise ValueError("Different weights")
        nets = {}
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["meta"]))
            mode = meta["mode"]
            if (
                mode not in response.MODES
                or meta["source"] != train.SEAL
                or meta["code"] != train.identity()
                or tuple(meta["heads"]) != response.HEADS
                or set(meta["sizes"]) != {str(k) for k in train.FOLDS}
                or meta["device"] != "mps"
                or meta["epochs"] != train.EPOCHS
                or meta["batch"] != train.BATCH
            ):
                raise ValueError("Unexpected training procedure")
            for k in range(storm_fit.K) if development else [-1]:
                net = response.Hazard(mode)
                state = {
                    name: torch.from_numpy(f[f"{k}_{name}"])
                    for name in net.state_dict()
                }
                net.load_state_dict(state)
                nets[k] = net.requires_grad_(False).eval()
        return cls(mode, seal, nets)

    @torch.inference_mode()
    def points(self, x: np.ndarray, hour: int | np.ndarray, k: int) -> np.ndarray:
        if k not in self.nets:
            raise ValueError("Development and final weights cannot be interchanged")
        features = response.features(x, hour, self.mode)
        output, _ = self.nets[k](torch.from_numpy(features))
        p = output.sigmoid().numpy()
        if not np.isfinite(p).all():
            raise ValueError("Invalid probability")
        return p

    def grid(
        self, raw: np.ndarray, sample: Interpolation, valid: int, k: int
    ) -> np.ndarray:
        ok = sample.mask
        result = np.zeros((*ok.shape, len(response.HEADS)), "f")
        result[ok] = self.points(raw[ok], valid, k)
        return expand(result, sample)

    def patch(self, row: dict, development: bool = False) -> np.ndarray:
        sample = Interpolation(row["coarse"], row["support"].shape, 4)
        return self.grid(
            echo_tables.diagnostic(row),
            sample,
            int(row["valid"]),
            key(row, development),
        )
