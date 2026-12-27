"""Turn predicted rain and core probabilities into bounded 3 km tendencies.

Start with the previously tested light recovery of tracked rain. Preserve
location-specific detail from the same forecast. No verification support,
surrounding sites, weather from later issues or external models are needed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import cell_inputs, cell_issue, cell_net, outflow
from scripts.fart_analysis.calendar import digest
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import tracked_lock, tracked_score

FIT = "5c4a446062e8660a9f891bc5370c1f153d91f9d22eedad20aa9cbd2e1c9d24f5"
CONTROLS = ("public", "track", "recover")


def check_fit(root: Path, pin: str = FIT) -> dict:
    folder = root / "patches/fit"
    if digest(folder / "receipt.json") != pin:
        raise ValueError("Unknown trained model")
    fit = read(folder / "receipt.json")
    recipe = read(folder / "recipe.json")
    if (
        digest(folder / "recipe.json") != fit["method"]
        or recipe["code"] != digest(Path(cell_net.__file__))
        or recipe["maps"] != digest(Path(cell_inputs.__file__))
        or recipe["training"] != cell_net.DEV
        or recipe["targets"] != tracked_score.DEV
    ):
        raise ValueError("Incompatible cell training")
    return fit


def reconstruct(channels: np.ndarray) -> np.ndarray:
    """Interpolate a centered 9 km tendency back to the original 3 km pixels."""
    if (
        channels.shape != (3, 32, 32)
        or not np.isfinite(channels).all()
        or channels.min() < 0
        or channels.max() > 1
    ):
        raise ValueError("Invalid probability map")
    mid = cv2.resize(
        channels.transpose(1, 2, 0), (96, 96), interpolation=cv2.INTER_LINEAR
    )
    return np.pad(mid.transpose(2, 0, 1), ((0, 0), (16, 16), (16, 16)), mode="edge")


def blend_maps(row: dict) -> tuple:
    public, prior, base = tracked_score.image(
        row, np.stack([row[k].astype("f") / 100 for k in ("public", "tracked", "base")])
    )
    pop, rate = tracked_score.image(
        row, np.stack([row[k].astype("f") for k in ("pop", "rate")]), 0.0
    )
    recovery = tracked_lock.arms()["light"].predict(
        int(row["lead"]), prior, base, public, pop, rate
    )
    return public, prior, recovery


@dataclass(frozen=True)
class Policy:
    group: str = "environment"
    strong: float = 7.0
    weak: float = 3.0
    support: float = 1.0
    mix: float = 0.20
    peak: float = 0.0

    def apply(self, controls: tuple, probability: np.ndarray) -> np.ndarray:
        _public, prior, recovery = controls
        rain, core, nearby = probability
        # Interpolate from the recovered echo toward its less sharpened
        # tracked intensity. Avoid shifting an echo to a stale location.
        z = np.maximum(recovery, 0.0)
        track = np.maximum(prior, 0.0)
        common = (track > 0) & (z > 0)
        ref = z + self.mix * (track - z).clip(-8, 14) * common
        # Use soft support over a 9 km neighborhood. Weak and strong echoes
        # have different likelihoods and are assessed separately.
        wet = np.tanh((rain - 0.18 * self.support) / 0.14)
        grow = np.tanh(
            (0.50 * core / 0.08 + 0.50 * nearby / 0.23 - self.support) / 0.62
        )
        w = np.clip((ref - 21) / 10, 0, 1)
        delta = (1 - w) * self.weak * wet + w * self.strong * grow
        residual = (track - outflow.blur(track, 1.75)).clip(-6, 6)
        delta += self.peak * residual * np.maximum(grow, 0) * common
        value = ref + np.clip(delta, -10, 10) * np.clip((ref - 5) / 12, 0, 1)
        # A strong-only test must change no rain classifications at 20 dBZ.
        if not self.weak:
            value = np.where(z < 20, z, np.maximum(value, 20))
        value = np.clip(value, np.maximum(z - 10, 0), z + 10)
        return outflow.clean(value, z > 0)


def screen() -> dict:
    regular = Policy()
    return {
        **{name: replace(regular, group=name) for name in cell_net.WIDTHS},
        "core_only": replace(regular, weak=0),
        "conservative": replace(regular, support=1.24),
        "selective": replace(regular, support=1.12),
        "active": replace(regular, support=0.8),
        "small": replace(regular, strong=4, weak=1.5),
        "large": replace(regular, strong=10, weak=4.0),
        "tracking": replace(regular, mix=0.6),
        "unmixed": replace(regular, mix=0),
        "texture": replace(regular, peak=0.75),
    }


def predict(row: dict, prob: dict, methods: dict) -> np.ndarray:
    controls = blend_maps(row)
    recon = {k: reconstruct(v) for k, v in prob.items()}
    forecasts = np.stack(
        (*controls, *(p.apply(controls, recon[p.group]) for p in methods.values()))
    )
    sample = forecasts[:, row["i"], row["j"]]
    raw = np.rint(sample * 100).astype("i2")
    if (
        not np.isfinite(sample).all()
        or not np.array_equal(raw[0], row["public"])
        or not np.allclose(sample, raw * 0.01, atol=0.0051, rtol=0)
        or ((raw[2] < 500) & (raw[3:] >= 500)).any()
        or (
            (raw[2] >= 500) & (raw[3:] >= 500) & (np.abs(raw[3:] - raw[2]) > 1000)
        ).any()
    ):
        raise ValueError("Unpaired or unbounded echo")
    return raw


def validation(root: Path) -> tuple:
    a = cell_net.load(root, "development", cell_net.DEV)
    fit = check_fit(root)
    destination = root / "patches/fit"
    candidates = {}
    for group, sha in fit["validation"].items():
        f = cell_issue.load(destination / group / "out-of-fold.npz", sha)
        if not np.array_equal(a["key"], f["key"]) or str(f["method"]) != fit["method"]:
            raise ValueError("Wrong forecast key")
        candidates[group] = f["p"]
    return a, candidates
