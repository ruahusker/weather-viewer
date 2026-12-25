"""Train sensor components and select only improvements on a later season."""

from __future__ import annotations

import argparse
import json
import logging
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .accelerator import training_device
from .coverage import HORIZON, NATIONAL
from .fusion import BASELINE, CHANNELS, DIRECT, KINDS, SCALE, Module, SensorNet, prepare
from .fusion_data import Examples
from .observations import instant
from .release import digest
from .training import TrainingBudget
from .verification import binary_scores, mean

LOG = logging.getLogger(__name__)
GROUPS = {
    "echo": ((1, 1), (2, 3), (6, 12), (18, 24), (30, 36), (42, 48)) + (((54, 60),) if NATIONAL else ()),
    "satellite": ((1, 1), (2, 3), (4, 6), (7, 12)),
    "radar": ((1, 1), (2, 2), (3, 3)),
    "glm": ((1, 1), (2, 2), (3, 3)),
}
NAMES = {
    0: "temp_f",
    1: "dew_f",
    4: "wind_mph",
    5: "peak_mph",
    7: "sky_pct",
    8: "vis_mi",
    10: "pop",
    11: "wet_inches",
    12: "snow",
    13: "thunder",
    14: "low_ceiling",
    15: "low_vis",
    16: "wind30",
    18: "echo_20dbz",
    19: "echo_35dbz",
    20: "flash_40km",
}
STEPS = {"echo": 8500, "radar": 4700, "satellite": 8000, "flash": 4200, "glm": 2600}


def losses(kind: str, prediction: Tensor, targets: Tensor) -> Tensor:
    """Missing readings have zero gradient. Wet intensity uses only wet cases."""
    terms = []
    for i, k in enumerate(CHANNELS[kind]):
        y = torch.nan_to_num(targets[:, i])
        ok = torch.isfinite(targets[:, i])
        value = prediction[:, i]
        if k in SCALE:
            diff = (value - y) / SCALE[k]
            term = (torch.sqrt(diff.square() + 0.25**2) - 0.25) * (0.65 if k in (4, 5, 8) else 1.0)
        elif k == 11:
            ok = ok & (y >= 0.01)
            ratio = y.clamp(0.01, 4) / value
            term = 0.18 * (ratio - ratio.log() - 1)
        else:
            weight = {10: 3.0, 13: 2.0, 18: 1.5, 19: 2.5}.get(k, 1.0)
            term = weight * F.binary_cross_entropy(value.clamp(1e-6, 1 - 1e-6), y, reduction="none")
        terms.append((term * ok).sum() / ok.sum().clamp_min(8))
    return torch.stack(terms)


@torch.inference_mode()
def predict(model: SensorNet, rows: np.ndarray, step: int = 16384) -> np.ndarray:
    model.eval()
    blocks = []
    for i in range(0, len(rows), step):
        x, f, _ = prepare(model.kind, rows[i : i + step])
        blocks.append(model(x, f).numpy())
    return np.concatenate(blocks)


def optimize(
    kind: str, train: np.ndarray, selection: np.ndarray, steps: int, seed: int, batch_size: int = 1536
) -> tuple[SensorNet, int]:
    """Select one immutable checkpoint for each of the three sensor tasks."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, _, _ = prepare(kind, train[rng.integers(len(train), size=min(120000, len(train)))])
    model = SensorNet(kind, x.size(1))
    model.center.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(0.0001))
    val = prepare(kind, selection[rng.choice(len(selection), min(96000, len(selection)), replace=False)])
    target_device = training_device()
    model.to(target_device)
    val = tuple(item.to(target_device) for item in val)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.025)
    best, keep, saved_step = float("inf"), None, 0
    budget = TrainingBudget()
    for step in range(1, steps + 1):
        budget.yield_capacity()
        ex, base, y = prepare(kind, train[rng.integers(len(train), size=batch_size)])
        ex, base, y = ex.to(target_device), base.to(target_device), y.to(target_device)
        model.train()
        opt.param_groups[0]["lr"] = (
            0.002
            * min(1.0, (step + 15) / 100)
            * (0.075 + 0.925 * 0.5 * (1 + math.cos(np.pi * step / steps)))
        )
        opt.zero_grad(set_to_none=True)
        value = losses(kind, model(ex, base), y).sum()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % max(50, steps // 25) == 0 or step == steps:
            model.eval()
            with torch.inference_mode():
                score = float(losses(kind, model(*val[:2]), val[2]).sum())
            if score < best:
                best, saved_step = score, step
                keep = deepcopy(model.state_dict())
            LOG.info("%s %d/%d score %.5f best %.5f at %d", kind, step, steps, score, best, saved_step)
    if keep is None:
        raise ValueError("No finite sensor checkpoint")
    model.load_state_dict(keep)
    return model.cpu().eval(), saved_step


def baseline(kind: str, data: np.ndarray, direct: Module | None) -> np.ndarray:
    """Short-range corrections must outperform the forecast without imagery."""
    if kind in DIRECT:
        return np.zeros((len(data), len(CHANNELS[kind])), np.float32)
    prior = data["weather"][:, [c for c in CHANNELS[kind] if c < 18]].astype(np.float32)
    if kind in BASELINE:
        if direct is None:
            raise ValueError(f"Missing baseline for {kind}")
        prior = np.column_stack([prior, predict(direct.network, data)])
    return prior


def metric(channel: int, predicted: np.ndarray, actual: np.ndarray) -> np.ndarray:
    if channel in SCALE:
        return np.abs(predicted - actual)
    if channel == 11:
        ratio = np.clip(actual, 0.01, 4) / np.maximum(0.01, predicted)
        return ratio - np.log(ratio) - 1
    return (predicted - actual) ** 2


def choose(kind: str, rows: np.ndarray, pred: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Shrink each adjustment. Require gain across multiple dates and enough events."""
    weights = np.zeros((HORIZON + 1, len(CHANNELS[kind])), np.float32)
    if kind in DIRECT:
        weights[1:] = 1.0
        return weights
    for lo, hi in GROUPS[kind]:
        group = (rows["lead"] >= lo) & (rows["lead"] <= hi)
        for j, k in enumerate(CHANNELS[kind]):
            ok = group & np.isfinite(rows["target"][:, j])
            if k == 11:
                ok &= rows["target"][:, j] >= 0.01
            y = rows["target"][ok, j].astype(np.float64)
            if len(y) < (100 if k == 11 else 1000) or (k > 9 and k != 11 and y.sum() < 75):
                continue
            ref = prior[ok, j]
            delta = pred[ok, j] - ref
            errors = metric(k, ref, y)
            overall = errors.mean()
            month = (rows["start"][ok] // (24 * 30)).astype(np.int32)
            month -= month.min()
            block = np.bincount(month, weights=errors)
            if (block > 0).sum() < 6:
                continue
            best, mix = 0.0, 0.0
            for strength in (0.25, 0.5, 0.75, 1.0):
                updated = metric(k, ref + strength * delta, y)
                score = 1.0 - updated.mean() / overall if overall > 1.0e-8 else 0.0
                improved = (np.bincount(month, weights=updated) < block).sum()
                # Require repeatable skill. Prefer smaller changes when tied.
                gain = score - strength * 0.001
                if gain > max(0.001, best) and improved >= 0.55 * (block > 0).sum():
                    best, mix = gain, strength
            weights[lo : hi + 1, j] = mix
    return weights


def report(kind: str, rows: np.ndarray, module: Module, prior: np.ndarray, pred: np.ndarray) -> dict:
    """Verify the exact chosen correction at every sampled lead."""
    adjusted = prior + module.weights[rows["lead"]] * (pred - prior)
    if kind in ("radar", "echo"):
        adjusted[:, -1] = np.minimum(adjusted[:, -1], adjusted[:, -2])
    result = {}
    for h in np.unique(rows["lead"]):
        at = rows["lead"] == h
        by_key = {}
        for j, k in enumerate(CHANNELS[kind]):
            ok = at & np.isfinite(rows["target"][:, j])
            if k == 11:
                ok &= rows["target"][:, j] >= 0.01
            if not ok.any():
                continue
            y = rows["target"][ok, j].astype(np.float32)
            before, after = prior[ok, j], adjusted[ok, j]
            score = {
                "n": len(y),
                "weight": float(module.weights[h, j]),
                "starts": len(np.unique(rows["start"][ok])),
            }
            if k in SCALE or k == 11:
                score.update(
                    mae=mean(np.abs(after - y)), bias=mean(after - y), base_mae=mean(np.abs(before - y))
                )
                if k == 11:
                    score.update(
                        deviance=mean(metric(k, after, y)), base_deviance=mean(metric(k, before, y))
                    )
            else:
                score.update(binary_scores(after, y))
                if kind not in DIRECT:
                    score["base_brier"] = mean((before - y) ** 2)
            by_key[NAMES[k]] = score
        result[str(h)] = by_key
    return result


def direct_check(scores: dict, name: str) -> bool:
    """Require positive out-of-sample skill in each broad forecast range."""
    bands = ((1, 3), (6, 12), (18, 24), (30, 48)) + (((49, 60),) if NATIONAL else ())
    for lo, hi in bands:
        rows = [s[name] for h, s in scores.items() if lo <= int(h) <= hi and name in s]
        if not rows or min(s["starts"] for s in rows) < 100:
            return False
        ref = sum(s["reference"] * s["n"] for s in rows)
        loss = sum(s["brier"] * s["n"] for s in rows)
        if ref < 200 or loss >= ref:
            return False
    return True


def train(
    kind: str, source: Path, selection: Path, out: Path, steps: int | None = None, seed: int = 752
) -> None:
    train = Examples(source, kind)
    development = Examples(selection, kind, selection=True)
    if train.meta["end"] > development.meta["start"] or train.meta["trained_until"] > train.meta["start"]:
        raise ValueError("Sensor periods overlap")
    out.mkdir(exist_ok=True, parents=True)
    direct = Module.load(out / f"{BASELINE[kind]}.pt", BASELINE[kind]) if kind in BASELINE else None
    net, step = optimize(kind, train.data, development.data, steps or STEPS[kind], seed)
    pred = predict(net, development.data)
    prior = baseline(kind, development.data, direct)
    weights = choose(kind, development.data, pred, prior)
    info = {
        "train": train.meta,
        "selection": development.meta,
        "step": step,
        "seed": seed,
        "training_rows": len(train.data),
        "validation_rows": len(development.data),
    }
    module = Module(net, weights, info)
    scores = report(kind, development.data, module, prior, pred)
    if kind in DIRECT:
        info["eligible"] = all(direct_check(scores, NAMES[k]) for k in CHANNELS[kind])
        LOG.info("%s guidance passed development tests: %s", kind, info["eligible"])
    if kind in BASELINE:
        info["parent"] = digest(out / f"{BASELINE[kind]}.pt")
    (out / f"{kind}.json").write_text(json.dumps(scores, allow_nan=False, indent=2))
    module.save(out / f"{kind}.pt")
    LOG.info(
        "Fit %s using %d rows, step %d, weights %s",
        kind,
        len(train.data),
        step,
        weights[np.unique(development.data["lead"])],
    )


def evaluate(kind: str, examples: Path, path: Path) -> dict:
    """Use only frozen sensor weights on later observations."""
    cases = Examples(examples, kind)
    module = Module.load(path / f"{kind}.pt", kind)
    earlier = module.info["selection"]
    if earlier["end"] > cases.meta["start"] or any(
        earlier[k] != cases.meta[k]
        for k in ("members", "terrain", "calibration", "softness", "inventory", "projection")
    ):
        raise ValueError("Test cases overlap or the forecast setup changed")
    direct = Module.load(path / f"{BASELINE[kind]}.pt", BASELINE[kind]) if kind in BASELINE else None
    if direct and module.info.get("parent") != digest(path / f"{BASELINE[kind]}.pt"):
        raise ValueError(f"Different {kind} baseline at evaluation")
    prior = baseline(kind, cases.data, direct)
    pred = predict(module.network, cases.data)
    return {
        "model": digest(path / f"{kind}.pt"),
        "first": instant(cases.meta["start"]).isoformat(),
        "end_exclusive": instant(cases.meta["end"]).isoformat(),
        "rows": len(cases.data),
        "by_hour": report(kind, cases.data, module, prior, pred),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selection", type=Path)
    mode.add_argument("--test", type=Path)
    ap.add_argument("--kind", choices=KINDS)
    ap.add_argument("--steps", type=int)
    args = ap.parse_args()
    kinds = [args.kind] if args.kind else KINDS
    if args.test:
        scores = {k: evaluate(k, args.source, args.out) for k in kinds}
        args.test.write_text(json.dumps(scores, allow_nan=False, indent=2))
    else:
        for key in kinds:
            train(key, args.source, args.selection, args.out, args.steps)
