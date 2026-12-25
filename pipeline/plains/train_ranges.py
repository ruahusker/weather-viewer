"""Learn prediction intervals by smoothed quantile regression on earlier observation errors."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import softplus

from .accelerator import training_device
from .range_samples import load
from .ranges import (
    COLUMNS,
    FIELDS,
    SHAPES,
    Ranges,
    features,
    interval_score,
    limits,
    report,
    scale,
)
from .training import TrainingBudget

LOG = logging.getLogger(__name__)


def distances(rows: np.ndarray) -> np.ndarray:
    return np.repeat(scale(rows["base"], rows["lead"])[:, None, :], 2, axis=1)


def score(rows: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    return interval_score(bounds[:, 0], bounds[:, 1], rows["truth"].astype(np.float32))


def infer(model: Ranges, rows: np.ndarray) -> np.ndarray:
    return model.predict(rows["valid"], rows["lead"], rows["where"], rows["early"], rows["base"])


def inputs(rows: np.ndarray) -> np.ndarray:
    return features(rows["valid"], rows["lead"], rows["where"], rows["early"], rows["base"])


def interval_loss(net: list[torch.Tensor], x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Smoothed 90th-percentile loss for the six normalized interval distances."""
    a, b, c, d, e, f = net
    h = torch.tanh(x @ a + b)
    q = torch.tanh(h @ c + d)
    z = torch.tanh(q @ e + f)
    difference = torch.exp(1.1 * z) - target
    return (softplus(22 * difference) / 22 - 0.9 * difference).sum() / len(x)


def training_rows(
    train: np.ndarray, center: np.ndarray, width: np.ndarray, device: torch.device, budget: TrainingBudget
) -> torch.Tensor:
    """Prepare each station sample once, limiting transient host memory to one chunk."""
    packed = torch.empty((len(train), len(center) + SHAPES[-1][0]), dtype=torch.float32, device=device)
    for i in range(0, len(train), 32768):
        budget.yield_capacity()
        rows = train[i : i + 32768]
        x = ((inputs(rows) - center) / width).clip(-5, 5)
        err = rows["truth"].astype(np.float32) - rows["base"][:, COLUMNS].astype(np.float32)
        target = np.column_stack((-err, err)) / np.tile(scale(rows["base"], rows["lead"]), 2)
        batch = np.column_stack((x, target)).astype(np.float32, copy=False)
        packed[i : i + len(rows)].copy_(torch.from_numpy(batch))
    return packed


def fit(train: np.ndarray, dev: np.ndarray, seed: int, steps: int) -> Ranges:
    """Fit lower and upper distances independently, sharing two hidden layers.

    Both outputs solve an upper 90th percentile problem. The first uses negated
    errors. Multiplicative distances stay positive even for new weather regimes.
    """
    if not steps > 0 or train["valid"].max() >= np.min(dev["valid"] - dev["lead"]):
        raise ValueError("Interval training labels must precede selection forecasts")
    rng = np.random.default_rng(seed)
    sample = inputs(train[rng.integers(len(train), size=min(len(train), 70000))])
    center = sample.mean(axis=0, dtype=np.float64).astype(np.float32)
    width = sample.std(axis=0, dtype=np.float64).clip(1e-3).astype(np.float32)
    net = [
        rng.normal(0, (0.02 if i == 4 else 0.65) / np.sqrt(shape[0]), shape).astype(np.float32)
        if len(shape) == 2
        else np.zeros(shape, np.float32)
        for i, shape in enumerate(SHAPES)
    ]
    device = training_device()
    budget = TrainingBudget()
    model = Ranges(center, width, net, np.ones(3, np.float32), {"seed": seed, "device": device.type})
    params = [torch.nn.Parameter(torch.from_numpy(w).to(device)) for w in net]
    optimizer = torch.optim.AdamW(params, lr=0.0014, weight_decay=0.022, eps=1e-7)
    packed = training_rows(train, center, width, device, budget)
    check = dev[rng.integers(len(dev), size=min(len(dev), 48000))]
    ref = score(check, limits(check["base"], distances(check))).mean(0, dtype=np.float64)
    best = np.inf
    for step in range(1, steps + 1):
        budget.yield_capacity()
        index = torch.from_numpy(rng.integers(len(train), size=1024).astype(np.int32)).to(device)
        rows = packed.index_select(0, index)
        rate = 0.0014 * (0.54 + 0.46 * np.cos(np.pi * step / steps)) * min(1, step / 75)
        optimizer.param_groups[0]["lr"] = float(rate)
        optimizer.zero_grad(set_to_none=True)
        loss = interval_loss(params, rows[:, : len(center)], rows[:, len(center) :])
        loss.backward()
        optimizer.step()
        if step % 500 == 0 or step == steps:
            model.net = [p.detach().cpu().numpy().copy() for p in params]
            candidate = score(check, limits(check["base"], infer(model, check))).mean(0, dtype=np.float64)
            ratio = candidate / ref
            if not np.isfinite(ratio).all():
                raise ValueError("Non-finite validation score")
            if ratio.mean() < best:
                best = ratio.mean()
                model.info["step"] = step
                selected = model.net
            LOG.info("Step %d relative scores %s", step, ratio.round(5))
    model.net = selected
    return model


def select(model: Ranges, rows: np.ndarray) -> None:
    """Prefer the existing T range unless improved and retain new products only on broad gains."""
    model.gain[:] = 1
    baseline = distances(rows)
    learned = infer(model, rows)
    reference = limits(rows["base"], baseline)
    ref_score = score(rows, reference)
    months, inverse = np.unique(
        rows["valid"].astype("datetime64[h]").astype("datetime64[M]"), return_inverse=True
    )
    summary = {}
    for j, name in enumerate(FIELDS):
        best = 0
        weight = 0
        summary[name] = {}
        for gain in [0.5, 1.0] if j == 0 else [1.0]:
            proposed = learned.copy()
            # First fix the temperature range so the dew point check uses the shipping T ceiling.
            proposed[:, :, 0] = baseline[:, :, 0] + (gain if j == 0 else model.gain[0]) * (
                learned[:, :, 0] - baseline[:, :, 0]
            )
            bounds = limits(rows["base"], proposed)
            low, high = bounds[:, 0, j], bounds[:, 1, j]
            result = report(
                low, high, rows["truth"][:, j].astype(np.float32), (reference[:, 0, j], reference[:, 1, j])
            )
            diff = ref_score[:, j] - score(rows, bounds)[:, j]
            wins = int((np.bincount(inverse, weights=diff) > 0).sum())
            result.update(months=len(months), months_improved=wins)
            summary[name][str(gain)] = result
            if (
                wins * 3 >= 2 * len(months)
                and len(months) >= 10
                and abs(result["coverage"] - 0.8) <= 0.035
                and result.get("skill", 0) > max(0.002, best)
            ):
                best = result["skill"]
                weight = gain
        model.gain[j] = weight
        LOG.info("%s chosen weight %.2f, validation %s", name, weight, summary[name])
    model.info.update(development=summary, products=model.products())


def train(source: Path, selection: Path, out: Path, seed: int = 877, steps: int = 8500) -> None:
    rows, old = load(source, False)
    dev, recent = load(selection, True)
    if old["end"] > recent["start"]:
        raise ValueError("Overlapping forecast range training and selection")
    model = fit(rows, dev, seed, steps)
    model.info.update(train=old, selection=recent, train_count=len(rows), dev_count=len(dev))
    select(model, dev)
    model.save(out)
    Ranges.load(out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "selection", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=877)
    parser.add_argument("--steps", type=int, default=8500)
    train(**vars(parser.parse_args()))
