"""Fit, attenuate and evaluate observation-only precipitation guidance."""

from __future__ import annotations

import argparse
import json
import logging
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from . import freezing
from .accelerator import training_device
from .coverage import HORIZON
from .evaluation import average, reliability
from .precip import DIRECT, GROUPS, NAMES, PRIOR, Precipitation, PrecipNet
from .precip_cases import LEADS, Cases
from .train_sensor import metric
from .training import TrainingBudget
from .verification import binary_scores

LOG = logging.getLogger(__name__)


def tensors(rows: np.ndarray) -> tuple[Tensor, Tensor, Tensor]:
    return tuple(torch.from_numpy(rows[k].astype(np.float32)) for k in ("x", "prior", "y"))


def losses(p: Tensor, actual: Tensor) -> Tensor:
    """Rain intensity and exceedance losses are conditional on observed wet hours."""
    valid = torch.isfinite(actual)
    y = actual.nan_to_num()
    valid[:, 4] &= y[:, 0] > 0
    valid[:, 6] &= y[:, 0] > 0
    valid[:, 7] &= y[:, 6] > 0
    columns = [0, 1, 2, 3, 5, 6, 7]
    probabilities = p[:, columns].clamp(1.0e-6, 1 - 1.0e-6)
    bce = F.binary_cross_entropy(probabilities, y[:, columns], reduction="none")
    keep = valid[:, columns]
    scores = (bce * keep).sum(0) / keep.sum(0).clamp_min(16)
    ratio = y[:, 4].clamp(0.01, 4) / p[:, 4]
    gamma = ((ratio - ratio.log() - 1) * valid[:, 4]).sum() / valid[:, 4].sum().clamp_min(16)
    weights = p.new_tensor([3.25, 1.5, 2.0, 2.5, 5.0, 0.08, 0.035])
    return (scores * weights).sum() + gamma * 0.12


def train(
    train_rows: np.ndarray, dev: np.ndarray, steps: int, seed: int, width: int, batch: int = 2048
) -> tuple[PrecipNet, int]:
    """Uniformly sample station and hour pairs from the memory-mapped archive."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    examples = train_rows
    if len(examples) < 10000 or len(dev) < 10000:
        raise ValueError("Too few precipitation examples")
    first = tensors(examples[rng.integers(len(examples), size=min(len(examples), 150000))])[0]
    net = PrecipNet(first.size(1), width)
    net.center.copy_(first.mean(0))
    net.scale.copy_(first.std(0).clamp_min(1e-4))
    val = tensors(dev[rng.choice(len(dev), min(len(dev), 240000), replace=False)])
    target_device = training_device()
    net.to(target_device)
    val = tuple(item.to(target_device) for item in val)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.035)
    budget = TrainingBudget()
    state, best, at = None, float("inf"), 0
    for i in range(1, steps + 1):
        budget.yield_capacity()
        choice = rng.integers(len(examples), size=batch)
        x, prior, y = tensors(examples[choice])
        x, prior, y = x.to(target_device), prior.to(target_device), y.to(target_device)
        opt.param_groups[0]["lr"] = float(
            0.0019 * min(1.0, (i + 20) / 175) * (0.10 + 0.45 * (1 + np.cos(np.pi * i / steps)))
        )
        net.train()
        opt.zero_grad(set_to_none=True)
        loss = losses(net(x, prior), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if i % max(100, steps // 20) == 0 or i == 1 or i == steps:
            net.eval()
            with torch.inference_mode():
                error = float(losses(net(*val[:2]), val[2]))
            if error < best:
                at, best = i, error
                state = deepcopy(net.state_dict())
            LOG.info("%d/%d dev %.6f best %.6f at %d", i, steps, error, best, at)
    if state is None:
        raise ValueError("No finite precipitation checkpoint")
    net.load_state_dict(state)
    return net.cpu().eval(), at


def select(rows: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Require improvement across multiple dates before modifying each core field."""
    weights = np.zeros((HORIZON + 1, len(PRIOR)), np.float32)
    for lo, hi in GROUPS:
        group = (rows["lead"] >= lo) & (rows["lead"] <= hi)
        for j, k in enumerate(PRIOR):
            good = group & np.isfinite(rows["y"][:, j])
            if k == 11:
                good &= rows["y"][:, 0] > 0
            actual = rows["y"][good, j].astype(np.float64)
            if len(actual) < 600 or (k != 11 and actual.sum() < 100):
                continue
            base = rows["prior"][good, j].astype(np.float64)
            difference = predicted[good, j] - base
            block = (rows["start"][good] - rows["start"].min()) // (24 * 28)
            original = np.bincount(block, weights=metric(k, base, actual))
            if (original > 0).sum() < 5 or original.sum() <= 0:
                continue
            best = 0.001
            for strength in (0.25, 0.5, 0.75, 1.0):
                mixed = base + strength * difference
                loss = np.bincount(block, weights=metric(k, mixed, actual))
                gain = 1.0 - loss.sum() / original.sum() - strength * 0.001
                improved = np.sum(loss < original)
                if gain > best and improved >= 0.55 * (original > 0).sum():
                    best = gain
                    weights[lo : hi + 1, j] = strength
    return weights


def predict(model: Precipitation, rows: np.ndarray) -> np.ndarray:
    out = np.empty((len(rows), len(NAMES)), np.float32)
    for i in range(0, len(rows), 65536):
        slab = slice(i, i + 65536)
        out[slab] = model.predict(
            rows["x"][slab].astype(np.float32), rows["prior"][slab].astype(np.float32)
        )
    return out


def score(model: Precipitation, rows: np.ndarray, predicted: np.ndarray) -> dict:
    result = {}
    for h in LEADS:
        keep = rows["lead"] == h
        before = rows["prior"][keep].astype(np.float32)
        outputs = predicted[keep]
        after = before + model.weights[h] * (outputs[:, :5] - before)
        after[:, 1] = np.maximum(after[:, 0], after[:, 1])
        after = np.column_stack((after, model.probabilities(after[:, 0], after[:, 4], outputs)))
        y = rows["y"][keep].astype(np.float32)
        by_key = {}
        for j, name in enumerate(NAMES):
            valid = np.isfinite(y[:, j])
            if j == 4:
                valid &= y[:, 0] > 0
            target = y[valid, j]
            if not len(target):
                continue
            value = after[valid, j]
            if j == 4:
                record = {
                    "n": len(target),
                    "observed": average(target),
                    "predicted": average(value),
                    "deviance": average(metric(11, value, target)),
                    "base_deviance": average(metric(11, before[valid, j], target)),
                }
            else:
                record = binary_scores(value, target)
                record["events"] = int(target.sum())
                if j < 4:
                    record["base_brier"] = average((before[valid, j] - target) ** 2)
                    record["candidate_brier"] = average((outputs[valid, j] - target) ** 2)
                else:
                    record["reliability"] = reliability(value, target)
            if j < 5:
                record["weight"] = float(model.weights[h, j])
            by_key[name] = record
        result[str(h)] = by_key
    return result


def eligibility(scores: dict) -> list[str]:
    """Require positive 2025 skill in all four lead ranges for a new map."""
    accepted = []
    for key, product in zip(NAMES[5:], DIRECT):
        for lo, hi in GROUPS:
            rows = [s[key] for h, s in scores.items() if lo <= int(h) <= hi and key in s]
            events = sum(r["events"] for r in rows)
            baseline = sum(r["reference"] * r["n"] for r in rows)
            loss = sum(r["brier"] * r["n"] for r in rows)
            if events < 100 or baseline == 0 or loss >= 0.997 * baseline:
                break
        else:
            accepted.append(product)
    if DIRECT[1] not in accepted and DIRECT[2] in accepted:
        accepted.remove(DIRECT[2])
    return accepted


def fit(source: Path, selection: Path, out: Path, steps: int, seed: int, width: int) -> None:
    historical, dev = Cases(source), Cases(selection, selection=True)
    if historical.source["end"] > dev.source["start"]:
        raise ValueError("Overlapping precipitation periods")
    net, best = train(historical.rows, dev.rows, steps, seed, width)
    info = {"train": historical.source, "selection": dev.source, "step": best, "seed": seed}
    info["freezing"] = freezing.train(historical.rows)
    model = Precipitation(net, np.zeros((HORIZON + 1, len(PRIOR)), np.float32), info)
    predicted = predict(model, dev.rows)
    model.weights = select(dev.rows, predicted)
    report = score(model, dev.rows, predicted)
    model.info["products"] = eligibility(report)
    out.parent.mkdir(exist_ok=True, parents=True)
    model.save(out)
    out.with_suffix(".json").write_text(
        json.dumps({"by_hour": report, "products": model.info["products"]}, indent=2, allow_nan=False)
    )
    LOG.info("Precipitation selection %s with %s", model.info["products"], model.weights[LEADS].tolist())


def evaluate(source: Path, out: Path, test: Path) -> None:
    from .release import digest

    cases = Cases(source)
    model = Precipitation.load(out)
    dev = model.info["selection"]
    if dev["end"] > cases.source["start"] or any(
        dev[k] != cases.source[k] for k in ("members", "calibration", "terrain", "softness", "projection")
    ):
        raise ValueError("Precipitation weights, projection or time periods do not match")
    report = score(model, cases.rows, predict(model, cases.rows))
    result = {
        "model": digest(out),
        "products": model.info["products"],
        "first": cases.source["start"],
        "end": cases.source["end"],
        "by_hour": report,
    }
    test.write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test", type=Path)
    mode.add_argument("--selection", type=Path)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=1797)
    ap.add_argument("--width", type=int, default=72)
    args = ap.parse_args()
    if args.test:
        evaluate(args.source, args.out, args.test)
    else:
        fit(args.source, args.selection, args.out, args.steps, args.seed, args.width)
