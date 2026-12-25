"""Fit a forecast network dedicated to the vertical wind and thermal profile."""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .accelerator import portable, training_device
from .air import HOURS, SUMMARY, VERSION, WITH_GRADIENTS, AirNet, summarize, tensors
from .archive import ROOT, catalog
from .coverage import HORIZON, NATIONAL
from .network import A_SCALE
from .observations import BALLOON_LAG
from .records import UPPER_LAGS, UPPER_STEPS, training_surface, upper_history
from .training import TrainingBudget, parse_date, site_signature

LOG = logging.getLogger(__name__)
START = parse_date("2014-01-01" if NATIONAL else "2005-01-01")
SPLIT = parse_date("2025-01-01")
END = parse_date("2026-01-01")


def prepare(start: int, end: int, budget: TrainingBudget, gradients: bool = False) -> np.ndarray:
    """Aggregate the archive serially so the repeated fit reads just a compact array."""
    raw = training_surface(start, end - 1)
    source = Path(raw.filename)
    path = ROOT / "air_features" / f"v{VERSION}-{source.stem}-{site_signature()[:14]}.npy"
    if gradients:
        path = path.with_name("spatial-" + path.name)
    shape = (len(raw), len(catalog()["balloons"]), WITH_GRADIENTS if gradients else SUMMARY)
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        work = path.with_suffix(".partial")
        values = np.lib.format.open_memmap(work, mode="w+", shape=shape, dtype=np.float16)
        for i in range(0, len(raw), 256):
            budget.yield_capacity()
            values[i : i + 256] = summarize(raw[i : i + 256], gradients)
            if i % 16384 == 0:
                LOG.info("Local context %d/%d", i, len(raw))
        values.flush()
        del values
        work.replace(path)
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.shape != shape or data.dtype != np.float16:
        raise ValueError("Wrong air training inventory")
    return data


class Examples:
    """Initialize before the first verification report and stop before the split."""

    def __init__(self, budget: TrainingBudget, gradients: bool = False) -> None:
        self.profiles = upper_history(START, END - 1)
        self.surface = prepare(START, END, budget, gradients)

    def batch(self, t: np.ndarray, cutoff: int) -> tuple[tuple[Tensor, ...], Tensor]:
        age = (t - BALLOON_LAG) % 12 + BALLOON_LAG
        stamp = (t - START - age) // 12
        valid = stamp[:, None] + UPPER_STEPS
        if (t < START + 48).any() or START + 12 * valid.max() >= cutoff:
            raise ValueError("Profile labels exceed the selected window")
        obs = self.profiles[stamp[:, None] - UPPER_LAGS]
        lower = self.surface[(t - START)[:, None] - HOURS]
        return tensors(t, age, obs, lower), torch.from_numpy(self.profiles[valid])


def objective(f: Tensor, y: Tensor) -> Tensor:
    """Pseudo-Huber over levels, emphasizing the first two days and wind vectors."""
    scale = f.new_tensor(A_SCALE)
    emphasis = (
        [1.38, 1.20, 1.04, 0.96, 0.86, 0.72, 0.52] if NATIONAL else [1.38, 1.20, 1.04, 0.96, 0.86, 0.59]
    )
    focus = f.new_tensor(emphasis)[None, :, None, None, None]
    blend = f.new_tensor([1.45, 0.7, 1.05, 1.05, 1.55])
    valid = torch.isfinite(y)
    e = (f - y.nan_to_num()) / scale
    base = (torch.sqrt(e.square() + 0.12) - math.sqrt(0.12)) * valid
    loss = (base * focus * blend).sum() / valid.sum().clamp_min(1)
    # Keep the vertical differences in wind and geopotential physically coherent.
    shear = e[..., 1:, 2:] - e[..., :-1, 2:]
    both = valid[..., 1:, 2:] & valid[..., :-1, 2:]
    contrast = ((torch.sqrt(shear.square() + 0.10) - math.sqrt(0.10)) * both).sum() / both.sum().clamp_min(
        1
    )
    return loss + 0.11 * contrast


def moisture_and_flow(f: Tensor, y: Tensor) -> Tensor:
    """Penalize humidity, speed and shear errors in addition to component errors."""

    def humidity(x: Tensor) -> Tensor:
        t, d = x[..., :2].clamp(-125, 60).unbind(-1)
        # RH over water. Keep a gradient for slightly supersaturated estimates.
        return (17.625 * (d / (243.04 + d) - t / (243.04 + t))).clamp(-12, 0.3).exp()

    def error(delta: Tensor, mask: Tensor) -> Tensor:
        return (((delta.square() + 0.04).sqrt() - 0.2) * mask).sum() / mask.sum().clamp_min(1)

    observed = y.nan_to_num()
    valid = torch.isfinite(y)
    wet = error((humidity(f) - humidity(observed)) / 0.40, valid[..., :2].all(-1))
    vectors = f[..., 2:4]
    actual = observed[..., 2:4]
    paired = valid[..., 2:4].all(-1)
    speed = error((vectors.norm(dim=-1) - actual.norm(dim=-1)) / 21.0, paired)
    # Separately reward coherent gradients in the lower troposphere.
    shear = (vectors[..., :4, :] - actual[..., :4, :]).diff(dim=-2)
    gradient = error(shear.norm(dim=-1) / 21.0, paired[..., 1:4] & paired[..., :3])
    return 0.20 * wet + 0.14 * speed + 0.10 * gradient


def layer_errors(f: Tensor, y: Tensor) -> Tensor:
    """Fit observed lapse, thickness and lower-level vapor pressure directly.

    A nearly constant temperature error in a layer has less impact on
    instability than errors of opposite sign at the layer boundaries.
    Compute each contrast only on launches with both measurements.
    """

    def error(delta: Tensor, mask: Tensor) -> Tensor:
        penalty = torch.sqrt(delta.square() + 0.16) - 0.4
        return (penalty * mask).sum() / mask.sum().clamp_min(1)

    def vapor(x: Tensor) -> Tensor:
        dew = x[..., :4, 1].clamp(-115, 42)
        return 6.112 * (17.67 * dew / (243.5 + dew)).exp()

    observed = y.nan_to_num()
    valid = torch.isfinite(y)
    lower, higher = (0, 1, 1, 2, 3), (2, 2, 3, 3, 5)
    residual = f - observed
    diff = residual[..., higher, :] - residual[..., lower, :]
    both = valid[..., higher, :] & valid[..., lower, :]
    lapse = error(diff[..., 0] / 6, both[..., 0])
    thickness = error(diff[..., 4] / f.new_tensor([63.0, 45.0, 102.0, 64.0, 90.0]), both[..., 4])
    pressure = error((vapor(f) - vapor(observed)) / f.new_tensor([7.0, 6.0, 4.0, 2.0]), valid[..., :4, 1])
    return 0.12 * lapse + 0.055 * thickness + 0.15 * pressure


@torch.inference_mode()
def verify(model: AirNet, data: Examples, cycles: np.ndarray) -> dict:
    """Check the six local sites as well as the entire graph during development."""
    if next(model.parameters()).device.type != "cpu":
        model = deepcopy(model).cpu()
    model.eval()
    estimates = []
    observations = []
    for t in np.array_split(cycles, max(1, len(cycles) // 24)):
        x, y = data.batch(t, END)
        estimates.append(model(*x))
        observations.append(y)
    f, y = torch.cat(estimates), torch.cat(observations)
    heads = slice(None, HORIZON // 12 + 1)
    local = slice(None, 6)
    if NATIONAL:
        from .domain import pixel

        local = [i for i, s in enumerate(catalog()["balloons"]) if pixel(s["lat"], s["lon"]) is not None]
    if not torch.isfinite(f).all():
        raise ValueError("Profile network produced invalid numbers")
    overall = objective(f, y).item()
    here = objective(f[:, :, local], y[:, :, local]).item()
    mae = torch.nanmean((f - y).abs()[:, heads, local], dim=(0, 2, 3)).numpy()
    return {
        "score": round(0.4 * overall + 0.6 * here, 7),
        "region": round(here, 7),
        "temp": [round(float(v), 3) for v in mae[:, 0]],
        "wind": [round(float(v), 3) for v in mae[:, 2:4].mean(-1)],
        "height": [round(float(v), 3) for v in mae[:, 4]],
    }


def train(
    folder: Path,
    steps: int,
    size: int,
    seed: int,
    width: int,
    rate: float,
    interval: int,
    dropout: float,
    moisture: bool = False,
    gradients: bool = False,
    steering: bool = False,
    layers: bool = False,
    continue_run: bool = False,
    device: str | None = None,
) -> None:
    folder.mkdir(exist_ok=True, parents=True)
    target = training_device(device)
    if not continue_run and (folder / "best.pt").exists():
        raise FileExistsError(f"Choose another candidate name instead of overwriting {folder}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    budget = TrainingBudget()
    data = Examples(budget, gradients)
    checks = rng.choice(np.arange(SPLIT + 48, END - (HORIZON + 24)), 432, replace=False)
    model = AirNet(width, dropout, gradients, steering).to(target)
    avg = deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.025)
    recipe = {
        "inventory": site_signature(),
        "version": VERSION,
        "start": START,
        "split": SPLIT,
        "end": END,
        "size": size,
        "width": width,
        "seed": seed,
        "dropout": dropout,
        "moisture": moisture,
        "gradients": gradients,
        "steering": steering,
        "layers": layers,
    }
    record = []
    best = np.inf
    offset = 0
    warm = False
    if continue_run:
        saved = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        meta = saved["info"]
        if any(meta.get(k) != v for k, v in recipe.items()):
            raise ValueError("Different balloon forecast training recipe")
        incumbent = int(meta["step"])
        records = json.loads((folder / "scores.json").read_text())
        best = min(row["score"] for row in records)
        avg.load_state_dict(saved["weights"])
        if not math.isclose(verify(avg, data, checks)["score"], best, rel_tol=0.0005):
            raise ValueError("Balloon validation changed across training hosts")
        path = folder / "latest.pt"
        if path.is_file():
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["recipe"] != recipe or state["schedule"] != [steps, interval, rate]:
                raise ValueError("Incompatible balloon continuation")
            offset = state["step"]
            model.load_state_dict(state["state"])
            avg.load_state_dict(state["average"])
            opt.load_state_dict(state["optimizer"])
            rng.bit_generator.state = json.loads(state["numpy"])
            torch.set_rng_state(state["torch"])
            if target.type == "mps" and state.get("mps") is not None:
                torch.mps.set_rng_state(state["mps"])
        else:
            # Older training saved only the best averaged network. Never present
            # it as the last step or apply Adam moments from a different checkpoint.
            offset = incumbent
            model.load_state_dict(saved["weights"])
            rng = np.random.default_rng([seed, offset, 4632])
            torch.manual_seed(seed + offset)
            warm = True
        if not 0 < incumbent <= offset <= steps:
            raise ValueError("Invalid balloon checkpoint step")
        record = [row for row in records if row["step"] <= offset]
        LOG.info("Verified air checkpoint %d/%d score %.7f, fresh optimizer %s", offset, steps, best, warm)
    t0 = time.monotonic()
    losses = []
    LOG.info(
        "Air graph parameter count %d, steps %d, size %d",
        sum(p.numel() for p in model.parameters()),
        steps,
        size,
    )
    for i in range(offset + 1, steps + 1):
        budget.yield_capacity()
        opt.param_groups[0]["lr"] = (
            rate
            * min(1, (i + 10) / min(600, steps * 0.075))
            * (0.055 + 0.945 * (1 + math.cos(i * math.pi / steps)) * 0.5)
        )
        t = rng.integers(START + 48, SPLIT - (HORIZON + 24), size=size)
        if warm:
            opt.param_groups[0]["lr"] *= min(1.0, (i - offset + 10) / 180)
        x, y = data.batch(t, SPLIT)
        x, y = tuple(v.to(target) for v in x), y.to(target)
        opt.zero_grad(set_to_none=True)
        f = model(*x)
        loss = objective(f, y)
        if moisture:
            loss = loss + moisture_and_flow(f, y)
        if layers:
            loss = loss + layer_errors(f, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        for dest, src in zip(avg.parameters(), model.parameters(), strict=True):
            dest.lerp_(src.detach(), max(0.008, 5 / (i + 4)))
        losses.append(loss.item())
        if i in (offset + 1, offset + 10, steps) or i % 100 == 0:
            LOG.info(
                "Air %d/%d, loss %.5f rate %.1f starts/s",
                i,
                steps,
                np.mean(losses),
                (i - offset) * size / (time.monotonic() - t0),
            )
            losses = []
        if i % interval == 0 or i == steps:
            row = verify(avg, data, checks)
            row["step"] = i
            row["device"] = target.type
            record.append(row)
            LOG.info("Development %s", row)
            progress = folder / "scores.tmp"
            progress.write_text(json.dumps(record, indent=2, allow_nan=False))
            progress.replace(folder / "scores.json")
            if row["score"] < best:
                best = row["score"]
                meta = dict(recipe, step=i, device=target.type)
                tmp = folder / "best.tmp"
                torch.save({"info": meta, "weights": portable(avg.state_dict())}, tmp)
                tmp.replace(folder / "best.pt")
            # Save the current net and optimizer separately from the ranked candidate.
            tmp = folder / "latest.tmp"
            torch.save(
                {
                    "recipe": recipe,
                    "step": i,
                    "schedule": [steps, interval, rate],
                    "state": portable(model.state_dict()),
                    "average": portable(avg.state_dict()),
                    "optimizer": portable(opt.state_dict()),
                    "numpy": json.dumps(rng.bit_generator.state),
                    "torch": torch.get_rng_state(),
                    "mps": torch.mps.get_rng_state() if target.type == "mps" else None,
                },
                tmp,
            )
            tmp.replace(folder / "latest.pt")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps"))
    parser.add_argument("--continue-run", action="store_true")
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=9457)
    parser.add_argument("--width", type=int, default=72)
    parser.add_argument("--rate", type=float, default=0.0021)
    parser.add_argument("--interval", type=int, default=800)
    parser.add_argument("--dropout", type=float, default=0.075)
    parser.add_argument("--moisture", action="store_true")
    parser.add_argument("--gradients", action="store_true")
    parser.add_argument("--steering", action="store_true")
    parser.add_argument("--layers", action="store_true")
    torch.set_num_threads(1)
    train(**vars(parser.parse_args()))
