"""Learn snow and precipitation distributions from earlier 24 h forecasts.

A later development year selects the checkpoint and which products to show.
Tests use the frozen product list, even when the independent score declines.
"""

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
from .coverage import HORIZON
from .daily import NCLASSES, SNOW, VERSION, WATER, Daily, Distribution
from .daily_pairs import BLOCK, PAIRS
from .evaluation import amount_scores, average, reliability
from .observations import instant
from .products import DAILY as KEYS
from .training import TrainingBudget, site_signature
from .verification import binary_scores

LOG = logging.getLogger(__name__)
THRESHOLDS = (0.0, 1.0, 3.0, 0.5, 1.0)


def labels(values: np.ndarray, boundaries: tuple[float, ...]) -> np.ndarray:
    """Respect the units and precision of reported snow and rain thresholds."""
    bins = np.searchsorted(np.array(boundaries, dtype=np.float32), values, side="right")
    return np.where(np.isfinite(values), bins, -1)


class Cases:
    """Memory-mapped blocks. Randomly sample rows without concatenating entire years."""

    def __init__(self, folder: Path) -> None:
        self.meta = json.loads((folder / "cases.json").read_text())
        if self.meta["version"] != VERSION or self.meta["inventory"] != site_signature():
            raise ValueError("Unrecognized daily data")
        self.files = []
        for t in range(self.meta["start"] + HORIZON, self.meta["end"], BLOCK):
            rows = np.load(folder / f"{t}.npy", allow_pickle=False, mmap_mode="r")
            if (
                rows.dtype != PAIRS
                or not len(rows)
                or rows["end"].min() < t
                or rows["end"].max() >= min(t + BLOCK, self.meta["end"])
                or not np.isin(rows["lead"], self.meta["leads"]).all()
            ):
                raise ValueError("Wrong 24 h archive block")
            self.files.append(rows)
        self.count = sum(map(len, self.files))
        self.chance = np.array([len(f) / self.count for f in self.files])

    def sample(self, rng: np.random.Generator, batches: int, each: int) -> np.ndarray:
        select = rng.choice(len(self.files), batches, p=self.chance)
        return np.concatenate([self.files[k][rng.integers(len(self.files[k]), size=each)] for k in select])

    def bin_means(self) -> np.ndarray:
        counts = np.zeros(NCLASSES)
        sums = np.zeros_like(counts)
        for block in self.files:
            x = block["snow"]
            snow = x[np.isfinite(x)]
            classes = labels(snow, SNOW)
            sums += np.bincount(classes, weights=snow, minlength=NCLASSES)
            counts += np.bincount(classes, minlength=NCLASSES)
        if counts.min() < 10:
            raise ValueError("Insufficient snowfall observations in a category")
        return sums / counts


def prepare(rows: np.ndarray) -> tuple[Tensor, Tensor]:
    classes = np.stack((labels(rows["snow"], SNOW), labels(rows["water"], WATER)), axis=-1)
    return torch.from_numpy(rows["x"].astype(np.float32)), torch.from_numpy(classes)


def loss(output: Tensor, category: Tensor) -> Tensor:
    errors = F.cross_entropy(
        output.flatten(0, 1), category.flatten(), ignore_index=-1, reduction="none"
    ).view(-1, 2)
    snow, water = errors.sum(0) / (category >= 0).sum(0).clamp_min(1)
    return 2 * snow + water


def optimize(training: Cases, development: Cases, steps: int, seed: int) -> tuple[Distribution, int]:
    """Train jointly, keeping missing snow labels distinct from measured zeros."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, _ = prepare(training.sample(rng, 256, 384))
    net = Distribution(x.shape[-1])
    net.center.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(0.005))
    net.snow_mean.copy_(torch.tensor(training.bin_means()))
    LOG.info("Training with %s rows, snow class means %s", training.count, net.snow_mean.numpy().round(3))
    x_val, categories = prepare(development.sample(rng, 576, 256))
    target_device = training_device()
    net.to(target_device)
    x_val, categories = x_val.to(target_device), categories.to(target_device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.025)
    best, best_step, value = None, 0, math.inf
    budget = TrainingBudget()
    for i in range(1, steps + 1):
        budget.yield_capacity()
        net.train()
        optimizer.param_groups[0]["lr"] = 0.0022 * (0.12 + 0.88 * 0.5 * (1 + math.cos(math.pi * i / steps)))
        x, target = prepare(training.sample(rng, 16, 96))
        x, target = x.to(target_device), target.to(target_device)
        optimizer.zero_grad(set_to_none=True)
        error = loss(net(x), target)
        error.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        if i % 250 == 0 or i == steps:
            net.eval()
            with torch.inference_mode():
                score = float(loss(net(x_val), categories))
            if score < value:
                best, best_step, value = deepcopy(net), i, score
            LOG.info("Step %d, development loss %.6f, best step %d", i, score, best_step)
    if best is None:
        raise ValueError("No valid daily checkpoint")
    return best.cpu(), best_step


def summary(pred: np.ndarray, measured: np.ndarray, dates: np.ndarray) -> dict:
    """Report frequency, coverage, squared-error skill and a reliability table."""
    result = {}
    for k, key in enumerate(KEYS):
        actual = measured[:, 0 if k < 3 else 1]
        estimate = pred[:, k]
        valid = np.isfinite(actual) & np.isfinite(estimate)
        y, guess = actual[valid], estimate[valid]
        if k == 0:
            ref = np.var(y, dtype=np.float64)
            mse = np.mean((y - guess) ** 2, dtype=np.float64)
            result[key] = {
                "n": len(y),
                "mae": average(np.abs(y - guess)),
                "rmse": round(math.sqrt(mse), 5),
                "predicted": average(guess),
                "observed": average(y),
                "mse_skill": round(float(1 - mse / ref), 5) if ref else None,
            }
        else:
            event = y >= THRESHOLDS[k]
            result[key] = dict(
                **binary_scores(guess, event),
                event_days=int(np.unique(dates[valid][event] // 24).size),
                reliability=reliability(guess, event),
            )
    return result


def verify(cases: Cases, model: Daily) -> dict:
    forecast, outcome, times, leads, amount, coop = [], [], [], [], [], []
    budget = TrainingBudget()
    for f in cases.files:
        for start in range(0, len(f), 32768):
            budget.yield_capacity()
            rows = f[start : start + 32768]
            forecast.append(model.predict(rows["x"].astype(np.float32)))
            outcome.append(np.column_stack([rows["snow"], rows["water"]]))
            times.append(rows["end"].copy())
            leads.append(rows["lead"].copy())
            amount.append(rows["expected"].copy())
            coop.append(rows["coop"].copy())
    pred, y, valid, hours, expected, network = map(
        np.concatenate, (forecast, outcome, times, leads, amount, coop)
    )
    by_hour = {}
    for h in cases.meta["leads"]:
        subset = hours == h
        row = summary(pred[subset], y[subset], valid[subset])
        for key, preferred in (("cooperative", True), ("volunteer", False)):
            take = subset & (network == preferred)
            row[f"{key}_liquid_in"] = amount_scores(expected[take], y[take, 1])
        by_hour[str(h)] = row
    return {
        "selection": cases.meta["selection"],
        "first": instant(int(valid.min())).isoformat(),
        "last": instant(int(valid.max())).isoformat(),
        "days": int(np.unique(valid // 24).size),
        "method": "Trailing 24-hour forecast at the station pixel. NWS COOP snowfall, COOP and "
        "CoCoRaHS precipitation. Missing fields excluded. Most windows end in the morning.",
        "combined": summary(pred, y, valid),
        "by_hour": by_hour,
    }


def choose(report: dict) -> dict[str, int]:
    """Choose available products using only development data."""
    if not report["selection"]:
        raise ValueError("Cannot select products on held-out data")
    permitted = {}
    for i, key in enumerate(KEYS):
        pooled = report["combined"][key]
        scores = [by_hour[key] for by_hour in report["by_hour"].values()]
        metric = "mse_skill" if i == 0 else "brier_skill"
        if (pooled.get(metric) or 0) < 0.03 or any((r.get(metric) or 0) <= 0 for r in scores):
            continue
        if i and pooled["event_days"] < 15:
            continue
        ratio = pooled["predicted"] / max(1e-9, pooled["observed"])
        if 0.6 <= ratio <= 1.5:
            permitted[key] = i
    return permitted


def train(source: Path, selection: Path, folder: Path, steps: int, seed: int) -> None:
    a, b = Cases(source), Cases(selection)
    if (
        a.meta["selection"]
        or not b.meta["selection"]
        or a.meta["trained_until"] > a.meta["start"]
        or a.meta["end"] > b.meta["start"]
    ):
        raise ValueError("Daily training must precede model and product selection")
    net, step = optimize(a, b, steps, seed)
    model = Daily(
        net,
        {
            "train": a.meta,
            "selection": b.meta,
            "step": step,
            "seed": seed,
            "training_rows": a.count,
            "validation_rows": b.count,
        },
    )
    report = verify(b, model)
    model.info["products"] = choose(report)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "daily.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    model.save(folder / "daily.pt")
    LOG.info("Daily forecast products %s", model.info["products"])


def evaluate(source: Path, folder: Path, dest: Path) -> None:
    cases = Cases(source)
    model = Daily.load(folder / "daily.pt")
    selection = model.info["selection"]
    if (
        cases.meta["selection"]
        or cases.meta["start"] < selection["end"]
        or cases.meta["start"] < cases.meta["trained_until"]
        or any(
            cases.meta[k] != selection[k]
            for k in ("members", "terrain", "softness", "calibration", "projection")
        )
    ):
        raise ValueError("Independent later data for the selected model required")
    result = verify(cases, model)
    result["products"] = model.info["products"]
    dest.write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selection", type=Path)
    mode.add_argument("--test", type=Path)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=4265)
    args = ap.parse_args()
    if args.test:
        evaluate(args.source, args.out, args.test)
    else:
        train(args.source, args.selection, args.out, args.steps, args.seed)
