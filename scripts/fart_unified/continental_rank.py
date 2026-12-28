"""Run the frozen scale, 33/99 km and local area operators without tiling.

Keep the archived experimental files intact for byte verification. Cross-check
this implementation against their 128-square version and apply to large whole
maps in a single coordinate system. No radar verification data is needed.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.special import expit
from torch.nn import functional as F

from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import archive, render
from scripts.fart_unified import (
    alternatives,
    arrays,
    forecast,
    nearby_flow,
    overlap,
    region_fit,
    region_preds,
    train,
    window_maps,
)
from scripts.fart_unified import region_model as rank

MATCHED = "427c860019a8e2302280c3b5e63bf819fa99c0776babda7c4dc3a8c88d154250"
PINS = {
    "pairs-matched": MATCHED,
    "full": alternatives.FULL_TRAIN,
    "regional": region_preds.PINS["regional"],
}


def grouped(a: torch.Tensor) -> torch.Tensor:
    """Accumulate 8x8 groups in the same order as the fitted 96 km head."""
    n, h, w = a.shape
    k = rank.CELLS
    if h % k or w % k:
        raise ValueError("Partial coverage region")
    return (
        a.reshape(n, h // k, k, w // k, k)
        .transpose(2, 3)
        .reshape(n, h // k, w // k, k * k)
        .sum(-1)
    )


def scale(model: rank.Rank, x: torch.Tensor) -> tuple:
    if model.training or model.variant != "scale" or x.shape[1] != rank.TOTAL:
        raise ValueError("Expected the frozen scale model")
    count = x[:, len(forecast.NAMES)]
    weight = grouped(count).clamp_min(0.01)
    base = rank.odds(x[:, 1])
    region = rank.odds(grouped(x[:, 1] * count) / weight)
    v = torch.cat((x[:, : rank.CONTEXT], torch.zeros_like(x[:, rank.CONTEXT :])), 1)
    a = F.silu(model.input(v))
    for conv in model.blocks:
        a = a + F.silu(conv(a))
    s = model.out(a)
    return base + 2 * torch.tanh(s[:, 0]), region + 2 * torch.tanh(
        grouped(s[:, 1] * count) / weight
    )


def pool(valid: np.ndarray) -> np.ndarray:
    h, w = valid.shape
    if valid.dtype != bool or h % 32 or w % 32:
        raise ValueError("Unaligned native mask")
    return valid.reshape(h // 4, 4, w // 4, 4).mean((1, 3), dtype="f")


def resize(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return cv2.resize(
        x.astype("f", copy=False), shape[::-1], interpolation=cv2.INTER_LINEAR
    )


def enlarge(v: np.ndarray, valid: np.ndarray) -> np.ndarray:
    a = pool(valid)
    if v.shape != a.shape:
        raise ValueError("Different grid")
    w = resize(a, valid.shape)
    z = resize(v.astype("f") * a, valid.shape) / np.maximum(0.01, w)
    return np.where(valid & (w >= 0.25), z, 0).clip(0, 1)


def observed(home: Path, pin: str) -> list:
    """Only deployable members are copied from the training host."""
    rec = archive.read(home / "receipt.json", pin)
    meta = archive.read(home / "method.json", rec["method"])
    if (
        digest(Path(forecast.net.__file__)) != meta["network"]
        or digest(Path(train.__file__)) != meta["source"]
        or digest(Path(arrays.__file__)) != meta["data"]
        or tuple(meta["columns"]) != arrays.CHANNELS
        or meta["inputs"] != arrays.INPUTS["train"]
        or meta["labels"] != arrays.OUTCOMES["train"]
    ):
        raise ValueError("Different architecture or inputs")
    configs = [train.Fit(**z) for z in meta["configs"]]
    names = [v.name for v in configs if v.source == "observed" and v.heads == 3]
    if len(names) != 3 or len(set(names)) != 3:
        raise ValueError("Three matched models required")
    return [train.restore(home, k, rec["models"][k], rec["method"]) for k in names]


class Ensemble:
    def __init__(self, root: Path, device: str = "cpu", full: bool = True) -> None:
        self.device = device
        self.nets = {}
        for tag in ["pairs-matched", "full"] if full else ["pairs-matched"]:
            nets = observed(train.folder(root, tag), PINS[tag])
            self.nets[tag] = [
                m.to(device, memory_format=torch.channels_last) for m in nets
            ]
            if len(self.nets[tag]) != 3:
                raise ValueError("Missing storm members")
        home = train.folder(root, "regional")
        rec = archive.read(home / "receipt.json", PINS["regional"])
        # The identity includes the original M5 training runtime. Log
        # the inference runtime separately for this cross-host replay.
        training = {**region_fit.policy("regional"), "torch": "2.16.0"}
        if archive.read(home / "method.json", rec["method"]) != training:
            raise ValueError("Different model definition")
        self.scale = [
            region_fit.restore(
                home, "scale", seed, rec["method"], rec["models"][f"scale-{seed}"]
            ).to(device, memory_format=torch.channels_last)
            for seed in rank.SEEDS
        ]
        self.cal = rec["calibration"]["scale"]

    @torch.inference_mode()
    def predict(self, x: np.ndarray, valid: np.ndarray, h: int) -> tuple:
        fraction = pool(valid)
        if (
            x.shape != (*fraction.shape, len(arrays.CHANNELS))
            or x.dtype != np.float16
            or not np.isfinite(x).all()
            or not 13 <= h <= 60
        ):
            raise ValueError("Missing inputs")
        source = torch.as_tensor(
            x[None], dtype=torch.float32, device=self.device
        ).permute(0, 3, 1, 2)
        lead = torch.tensor([h], device=self.device, dtype=torch.float32)
        forecasts = {}
        for key, nets in self.nets.items():
            z, _ = forecast.predict(source, lead, nets)
            forecasts[key] = z[0].cpu().numpy().astype("f2")
            forecast.check(forecasts[key])
        prior = forecasts["pairs-matched"]
        a = np.zeros((*fraction.shape, rank.TOTAL), "f2")
        a[..., : rank.CONTEXT] = np.concatenate(
            (prior, fraction[..., None], x[..., rank.INPUT]), -1
        )
        features = torch.as_tensor(
            a[None], dtype=torch.float32, device=self.device
        ).permute(0, 3, 1, 2)
        estimates = [scale(m, features) for m in self.scale]
        outputs = []
        for i, name in enumerate(("point", "region")):
            z = rank.odds(torch.stack([row[i].sigmoid() for row in estimates]).mean(0))
            output = region_fit.calibrate(z, np.array([h]), self.cal, name).sigmoid()
            outputs.append(output[0].cpu().numpy().astype("f2"))
        return (*outputs, forecasts)


def total(a: np.ndarray) -> np.ndarray:
    return nearby_flow.sums(a, overlap.WIDTH)


def targets(p: np.ndarray, q: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Include every valid pixel once in the 96 km head and use sliding 99 km for proposals."""
    h, w = valid.shape
    if (
        h % 32
        or w % 32
        or p.shape != valid.shape
        or valid.dtype != bool
        or q.shape != (h // 32, w // 32)
        or not np.all((p >= 0) & (p <= 1))
        or not np.all((q >= 0) & (q <= 1))
    ):
        raise ValueError("Mismatched amount and location")

    def sums(x: np.ndarray) -> np.ndarray:
        return x.reshape(h // 32, 32, w // 32, 32).sum((1, 3), dtype="f")

    weight = sums(valid)
    old = sums(p * valid) / weight.clip(min=1)
    diff = (overlap.odds(q.astype("f")) - overlap.odds(old)).clip(-1, 1)
    residual = resize(diff * weight, valid.shape) / resize(weight, valid.shape).clip(
        min=1.0
    )
    local = total(p * valid) / total(valid).clip(min=1.0)
    return expit(overlap.odds(local) + residual)


def decide(
    x: np.ndarray, valid: np.ndarray, h: int, p: np.ndarray, q: np.ndarray
) -> tuple:
    """Evaluate the two intensity policies on shared spatial statistics."""
    if (
        x.dtype != np.float32
        or x.shape != valid.shape
        or not np.isfinite(x).all()
        or not 13 <= h <= 60
    ):
        raise ValueError("Invalid incoming reflectivity")
    goal = targets(p, q, valid)
    age = render.smooth(np.array([(h - 15) / 6], "f"))[0]
    mobile = valid & (x >= 5) & (x < 35) & (age > 0)
    if not mobile.any():
        return x.copy(), x.copy()
    count = total(mobile)
    area = total(valid)
    old = total(valid & (x >= 20))
    requested = goal * area * render.smooth((goal - 0.055) / 0.095) - old
    lower = -total(mobile & (x >= 20))
    upper = total(mobile & (x < 20))
    z = overlap.odds(p.astype("f"))
    ranking = (z - total(z * valid) / area.clip(min=1.0)).clip(-1.5, 1.5)
    score = overlap.SLOPE * overlap.odds((x - 5) / 30)
    initial = expit(score / overlap.SOFT)

    def adjust(rule: str) -> np.ndarray:
        amount, gain = overlap.RULES[rule]
        delta = (amount * age * requested).clip(lower, upper)
        corrected = score + age * gain * ranking
        for _ in range(overlap.ITERATIONS):
            v = expit(corrected / overlap.SOFT)
            change = total(mobile * (v - initial))
            slope = total(mobile * v * (1.0 - v)) / overlap.SOFT
            corrected += 0.65 * (
                (delta - change) / (slope + 0.0025 * count + 0.25)
            ).clip(-2, 2)
        final = score + (corrected - score).clip(-5, 5)
        dbz = (5 + 30 * expit(final / overlap.SLOPE)).clip(5.0, 34.9999)
        out = np.where(mobile & (np.abs(final - score) > 1e-5), dbz, x).astype("f")
        if (
            not np.isfinite(out).all()
            or not np.array_equal(out >= 5, x >= 5)
            or not np.array_equal(out >= 35, x >= 35)
        ):
            raise ValueError("Protected field changed")
        return out

    return adjust("location"), adjust("light")


def refine(
    base: np.ndarray,
    parent: np.ndarray,
    valid: np.ndarray,
    h: int,
    p: np.ndarray,
    q: np.ndarray,
) -> tuple:
    placement, amount = decide(parent, valid, h, enlarge(p, valid), q)
    mild = window_maps.centered(placement, amount)
    local = nearby_flow.limit(base, mild, valid, h)
    return placement, mild, local
