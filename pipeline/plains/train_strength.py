"""Test high-end neighborhood reflectivity against later raw base sweeps.

Training and calibration reference frequencies use disjoint historical
observations. Score the direct forecast at all sampled leads and repeat the
short-range check using only points with both source and target sweeps.
"""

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

from .accelerator import training_device
from .coverage import NATIONAL
from .echo_strength import BINS, COUNTS, PRODUCTS, QUANTILE, Bands, Strength
from .evaluation import average
from .fusion import Module, prepare
from .fusion_data import Examples
from .release import digest
from .seasonal import SLOTS, slot
from .train_sensor import predict
from .training import TrainingBudget
from .verification import binary_scores

LOG = logging.getLogger(__name__)
GROUPS = ((1, 3), (4, 12), (13, 24), (25, 48)) + (((49, 60),) if NATIONAL else ())


def inputs(rows: np.ndarray) -> tuple[Tensor, Tensor]:
    x = prepare("echo", rows)[0]
    dbz = rows["dbz"].astype(np.float32)
    if not np.isfinite(dbz).all():
        raise ValueError("Missing radar intensity")
    return x, torch.from_numpy((dbz // 5).clip(0, BINS - 1).astype(np.int64))


def loss(logits: tuple[Tensor, ...], observed: Tensor) -> Tensor:
    # The three groups use different numbers of bins. Reward a sharp and
    # reliable distribution inside each one, despite the rarest heavy cells.
    start = 0
    values = []
    for term, size in zip(logits, COUNTS, strict=True):
        keep = (observed >= start) & (observed < start + size)
        value = F.cross_entropy(term, (observed - start).clamp(0, size - 1), reduction="none")
        values.append((value * keep).sum() / keep.sum().clamp_min(32))
        start += size
    return sum(values)


def optimize(train: np.ndarray, dev: np.ndarray, seed: int, steps: int) -> tuple[Bands, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    scaler, _ = inputs(train[rng.integers(len(train), size=110000)])
    net = Bands(scaler.size(1))
    net.center.copy_(scaler.mean(0))
    net.scale.copy_(scaler.std(0).clamp_min(1e-4))
    check, actual = inputs(dev[rng.choice(len(dev), min(len(dev), 120000), replace=False)])
    target_device = training_device()
    net.to(target_device)
    check, actual = check.to(target_device), actual.to(target_device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)
    budget = TrainingBudget()
    saved = None
    best, at = float("inf"), 0
    for i in range(1, steps + 1):
        budget.yield_capacity()
        rows = train[rng.integers(len(train), size=2048)]
        x, y = inputs(rows)
        x, y = x.to(target_device), y.to(target_device)
        net.train()
        optimizer.param_groups[0]["lr"] = (
            0.0017 * min(1, (i + 20) / 125) * (0.55 + 0.45 * np.cos(np.pi * i / steps))
        )
        optimizer.zero_grad(set_to_none=True)
        value = loss(net(x), y)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if i == 1 or i % max(100, steps // 16) == 0 or i == steps:
            net.eval()
            with torch.inference_mode():
                score = float(loss(net(check), actual))
            if score < best:
                best, at = score, i
                saved = deepcopy(net.state_dict())
            LOG.info("Radar intensity %d/%d dev %.6f best %.6f at %d", i, steps, score, best, at)
    if saved is None:
        raise ValueError("No finite radar intensity checkpoint")
    net.load_state_dict(saved)
    return net.cpu().eval(), at


def reference(rows: np.ndarray) -> list:
    # Each available verifying radar pixel occurs for many leads. Keep one.
    sample = rows[rows["lead"] == 1]
    bin_id = slot(sample["start"].astype(np.int64) + 1)
    dbz = sample["dbz"].astype(np.float32)
    table = []
    for period in range(SLOTS):
        at = dbz[bin_id == period]
        if len(at) < 100:
            raise ValueError("Insufficient history for radar reference")
        table.append([float(np.quantile(np.where(at < 5, 0, at), QUANTILE)), float((at >= 45).mean())])
    return table


def guidance(m: Strength, rows: np.ndarray, echo: Module, radar: Module | None) -> np.ndarray:
    output = np.empty((len(rows), 2), np.float32)
    for j in range(0, len(rows), 32768):
        part = slice(j, j + 32768)
        sample = rows[part]
        prior = predict(echo.network, sample)
        if radar:
            current = predict(radar.network, sample)[:, -2:]
            prior += radar.weights[sample["lead"], -2:] * (current - prior)
            prior[:, 1] = np.minimum(prior[:, 1], prior[:, 0])
        output[part] = m.predict(prepare("echo", sample)[0].numpy(), prior)
    return output


def quantile_error(value: np.ndarray, truth: np.ndarray) -> np.ndarray:
    delta = truth - value
    return np.maximum(delta * QUANTILE, delta * (QUANTILE - 1))


def evaluate(net: Strength, rows: np.ndarray, echo: Module, radar: Module | None = None) -> dict:
    mask = np.isfinite(rows["dbz"])
    if not mask.all():
        rows = rows[mask]
    p, strong = guidance(net, rows, echo, radar).T
    valid = rows["start"].astype(np.int64) + rows["lead"]
    historical, normal = np.asarray(net.info["reference"])[slot(valid)].T
    obs = rows["dbz"].astype(np.float32)
    y = np.where(obs < 5, 0, obs)
    loss_est, fixed = quantile_error(p, y), quantile_error(historical, y)
    event = (y >= 45).astype(np.float32)

    def score(lo: int, hi: int) -> dict:
        at = (rows["lead"] >= lo) & (rows["lead"] <= hi)
        if not at.any():
            return {"n": 0}
        times = valid[at]
        _, block = np.unique(times // 168, return_inverse=True)
        per_week = np.bincount(block, weights=(loss_est[at] - fixed[at]))
        base = float(fixed[at].mean())
        risk = binary_scores(strong[at], event[at])
        typical = float(np.mean((normal[at] - event[at]) ** 2))
        risk.update(
            events=int(event[at].sum()),
            seasonal_brier=typical,
            seasonal_skill=round(1 - risk["brier"] / typical, 6) if typical > 0 else None,
        )
        return {
            "n": int(at.sum()),
            "times": len(np.unique(times)),
            "weeks": len(per_week),
            "winning_weeks": int((per_week < 0).sum()),
            "observed_above": average(y[at] > p[at]),
            "loss": average(loss_est[at]),
            "seasonal_loss": round(base, 6),
            "skill": round(float(1 - loss_est[at].mean() / base), 6) if base else None,
            "strong": risk,
        }

    result = {
        "by_hour": {str(h): score(h, h) for h in np.unique(rows["lead"])},
        "groups": {str(end): score(start, end) for start, end in GROUPS if not radar or end <= 3},
    }
    for end, summary in result["groups"].items():
        LOG.info("Radar to %s hours, use radar image %s %s", end, bool(radar), summary)
    return result


def eligible(scores: dict) -> list[str]:
    """Check both the everywhere-available forecast and the case with live imagery."""
    result = []
    rows = [row for stage in scores.values() for row in stage["groups"].values()]
    if not rows or any(row["n"] < 1000 or row["weeks"] < 25 for row in rows):
        return []
    if all(
        row["skill"] > 0.01
        and row["winning_weeks"] >= 0.58 * row["weeks"]
        and 0.055 <= row["observed_above"] <= 0.145
        for row in rows
    ):
        result.append(PRODUCTS[0])
    if all(
        r["strong"]["events"] >= 150
        and r["strong"]["seasonal_skill"] > 0.002
        and r["strong"]["brier_skill"] > 0
        for r in rows
    ):
        result.append(PRODUCTS[1])
    return result


def run(data: Path, models: Path, source: Path | None, test: Path | None, seed: int, steps: int) -> None:
    development = test is None
    cases = Examples(data, "echo", selection=development)
    short = Examples(data, "radar", selection=development)
    if cases.meta != short.meta:
        raise ValueError("Incompatible radar experiments")
    echo = Module.load(models / "echo.pt", "echo")
    radar = Module.load(models / "radar.pt", "radar")
    weights = {kind: digest(models / (kind + ".pt")) for kind in ("echo", "radar")}
    dest = models / "strength.pt"
    if development:
        train = Examples(source, "echo")
        if (
            train.meta["end"] > cases.meta["start"]
            or echo.info["train"] != train.meta
            or any(m.info["selection"] != cases.meta for m in (echo, radar))
        ):
            raise ValueError("Mismatched echo and radar data or selection period")
        model, step = optimize(train.data, cases.data, seed, steps)
        net = Strength(
            model,
            {
                "train": train.meta,
                "selection": cases.meta,
                "reference": reference(train.data),
                "weights": weights,
                "seed": seed,
                "step": step,
            },
        )
    else:
        net = Strength.load(dest)
        prior = net.info["selection"]
        if (
            net.info["weights"] != weights
            or prior["end"] > cases.meta["start"]
            or any(
                prior[k] != cases.meta[k]
                for k in ("members", "terrain", "calibration", "softness", "projection")
            )
        ):
            raise ValueError("Radar intensity verification requires disjoint periods and frozen models")
    results = {"direct": evaluate(net, cases.data, echo)}
    if radar.weights[:, -2:].any():
        results["radar"] = evaluate(net, short.data, echo, radar)
    if development:
        net.info["products"] = eligible(results)
        net.save(dest)
        test = dest.with_suffix(".json")
    LOG.info("Selected products %s", net.info["products"])
    report = {
        "model": digest(dest),
        "products": net.info["products"],
        "first": cases.meta["start"],
        "end": cases.meta["end"],
        **results,
    }
    test.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("models", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--test", type=Path)
    ap.add_argument("--seed", type=int, default=3937)
    ap.add_argument("--steps", type=int, default=6700)
    run(**vars(ap.parse_args()))
