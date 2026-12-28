"""Issue causal echo transition probabilities on FART's 3 km lattice.

Select state by the earlier forecast at its actual upstream location. An edge
or unknown code does not imply dry air. Neither radar labels nor an analysis
of forecast performance is accepted by the prediction functions.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.special import expit

from scripts.fart_storm import archive
from scripts.fart_storm.render import smooth
from scripts.fart_unified import lagged, overlap, path_model, train
from scripts.fart_unified import transition_fit as fit
from scripts.fart_unified import transition_inputs as src
from scripts.fart_unified import transition_model as net

MIDPOINTS = tuple((a + b) / 2 for _, a, b in net.RANGES)


def coefficients(calibration: dict, h: np.ndarray) -> np.ndarray:
    """Interpolate temperature and bias so F35–36 has no artificial jump."""
    coef = np.array([calibration[k]["coefficients"] for k, _, _ in net.RANGES], "f")
    if (
        coef.shape != (4, 2)
        or not np.isfinite(coef).all()
        or np.any((coef[:, 0] < 0.25) | (coef[:, 0] > 3) | (abs(coef[:, 1]) > 3))
        or h.ndim != 1
        or not np.isfinite(h).all()
        or np.any((h < 4) | (h > 60))
    ):
        raise ValueError("Calibration outside fitted bounds")
    return np.stack([np.interp(h, MIDPOINTS, v) for v in coef.T], -1).astype("f")


def enlarge(z: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if (
        z.shape[1:] != (32, 32)
        or valid.shape != z.shape
        or not np.isfinite(z).all()
        or not np.all((valid >= 0) & (valid <= 1))
    ):
        raise ValueError("Bad interpolation support")

    def high(x: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                cv2.resize(a, (128, 128), interpolation=cv2.INTER_LINEAR)
                for a in x.astype("f", copy=False)
            ]
        )

    return high(z * valid) / high(valid).clip(min=0.01)


def native(z: np.ndarray, valid: np.ndarray, history: tuple, arm: str) -> tuple:
    """Interpolate logits from 12 km cells, then take the forecast branch at 3 km."""
    if (
        z.shape != (len(valid), net.PREDICT, 32, 32)
        or len(history) != 2
        or any(
            a.shape != (len(valid), 2, 128, 128) or a.dtype != np.uint8 for a in history
        )
    ):
        raise ValueError("Unpaired conditional fields")
    marginal = expit(enlarge(z[:, 0], valid))
    result = marginal.copy()
    if arm in path_model.ARMS:
        for mode, old in enumerate(history):
            branch = path_model.states(old)
            for i in range(path_model.N):
                q = expit(enlarge(z[:, 1 + mode * path_model.N + i], valid))
                result += path_model.WEIGHT * np.where(branch == i, q - marginal, 0)
        if not np.all((result >= 0) & (result <= 1)):
            raise ValueError("Invalid paired forecast")
        return marginal, result
    for mode, lag, w in net.deployment(arm):
        i = 1 + 4 * mode + 2 * lag
        old = history[mode][:, lag]
        initiation = expit(enlarge(z[:, i], valid))
        retention = expit(enlarge(z[:, i + 1], valid))
        branch = np.where(old >= 80, retention, initiation)
        result += w * np.where(old == lagged.UNKNOWN, 0, branch - marginal)
    if not np.all((result >= 0) & (result <= 1)):
        raise ValueError("Bad conditional estimate")
    return marginal, result


def calibrate(p: np.ndarray, h: np.ndarray, cal: dict) -> np.ndarray:
    coef = coefficients(cal, h)
    return expit(overlap.odds(p) * coef[:, 0, None, None] + coef[:, 1, None, None])


class Ensemble:
    def __init__(
        self,
        root: Path,
        pin: str,
        arms: list[str],
        observed: bool = False,
        device: str = "mps",
    ):
        self.paired = bool(set(arms) & set(path_model.ARMS))
        if self.paired and observed:
            raise ValueError("Separate paired and lag-specific experiments")
        trial = (
            "transition-path"
            if self.paired
            else "transition-observed"
            if observed
            else "transition"
        )
        if (
            not arms
            or len(arms) != len(set(arms))
            or not set(arms) <= set(fit.GROUPS[trial])
        ):
            raise ValueError("Unknown arm")
        folder = train.folder(root, trial)
        rec = archive.read(folder / "receipt.json", pin)
        d = archive.read(folder / "method.json", rec["method"])
        if d != fit.policy(trial, d["prior"], d["additional_radar"]) or rec[
            "counts"
        ] != [19280, 2601, 2584]:
            raise ValueError("Training source or schedule changed")
        self.members = {
            a: fit.members(folder, a, rec["method"], rec["models"], device)
            for a in arms
        }
        self.device = device
        self.cal = rec["calibration"]
        self.prior = d["prior"]

    @torch.inference_mode()
    def issue(self, frame: src.Frame, movement: str = "advect") -> dict:
        history = frame.history(movement)
        n = path_model.inputs(frame, history) if self.paired else frame.inputs(history)
        valid = n[..., 6].astype("f")
        lead = net.weights(frame.h)
        x = (
            torch.from_numpy(n)
            .to(device=self.device, dtype=torch.float32)
            .permute(0, 3, 1, 2)
        )
        h = torch.from_numpy(lead).to(self.device)
        point = expit(enlarge(overlap.odds(n[..., 1].astype("f")), valid))
        fields = {
            "initial": (point, point, calibrate(point, frame.h, self.cal["initial"]))
        }
        for arm, models in self.members.items():
            z = fit.ensemble(models, x, h).cpu().numpy()
            main, p = native(z, valid, history, arm)
            fields[arm] = (main, p, calibrate(p, frame.h, self.cal[arm]))
        return fields


def correction(
    probabilities: dict, arm: str, method: str, mask: np.ndarray
) -> np.ndarray:
    """Placement, count and conditional-only corrections in additive log odds."""
    initial = probabilities["initial"]
    marginal, p, q = probabilities[arm]
    if (
        any(
            a.shape != mask.shape or not np.all((a >= 0) & (a <= 1))
            for a in (*initial, marginal, p, q)
        )
        or mask.dtype != bool
    ):
        raise ValueError("Invalid correction fields")

    def centered(v: np.ndarray) -> np.ndarray:
        return v - overlap.total(v * mask) / overlap.total(mask).clip(min=1)

    if method == "condition":
        delta = overlap.odds(p) - overlap.odds(marginal)
    elif method == "place":
        delta = centered(overlap.odds(p) - overlap.odds(initial[0]))
    elif method == "joint":
        change = overlap.odds(q) - overlap.odds(initial[2])
        delta = 0.60 * centered(change) + 0.40 * change
    else:
        raise ValueError("Unknown action")
    return np.where(mask, delta, 0).astype("f")


def translate(
    base: np.ndarray, shift: np.ndarray, mask: np.ndarray, h: np.ndarray
) -> np.ndarray:
    if (
        base.dtype != np.float32
        or mask.dtype != bool
        or mask.shape != base.shape
        or base.shape != (len(h), 128, 128)
        or shift.shape != base.shape
        or not np.isfinite(shift).all()
        or not np.isfinite(base).all()
        or not np.all((h >= 13) & (h <= 60))
    ):
        raise ValueError("Bad long-lead adjustment")
    time = smooth((h.astype("f") - 15) / 6)[:, None, None]
    move = time * 2.5 * np.tanh(shift)
    editable = mask & (base >= 5) & (base < 35) & (np.abs(move) > 1e-5)
    anchor = overlap.odds((base - 5) / 30)
    proposal = (5 + 30 * expit(anchor + move / 7.5)).clip(5, 34.9999)
    z = np.where(editable, proposal, base).astype("f")
    if not np.array_equal(z >= 5, base >= 5) or not np.array_equal(z >= 35, base >= 35):
        raise ValueError("Intensity protections lost")
    return z
