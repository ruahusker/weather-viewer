"""Learn and validate short-range brightness temperature evolution from GOES scans."""

from __future__ import annotations

import argparse
import json
import logging
import math
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path

import numpy as np
import torch

from .accelerator import training_device
from .archive import ROOT
from .cloud import BrightnessNet, CloudState, Correction
from .cloud_cases import times
from .domain import mask
from .motion import CORE, Nowcast
from .training import TrainingBudget
from .verify_motion import cloud_cases, stamp

LOG = logging.getLogger(__name__)
CACHE = ROOT / "cloud_features" / "v1"
GROUPS = {
    "train": ("2020-04-01", "2025-01-01"),
    "selection": ("2025-01-01", "2026-01-01"),
}


def examples(start: str, end: str, n: int = 1800) -> tuple[np.ndarray, np.ndarray]:
    """Sample in-state pixels uniformly for each time. Never select on cloud type."""
    coord = np.column_stack(np.where(mask()))
    budget = TrainingBudget()
    rows = []
    stamps = []
    for prev, cur, truth in cloud_cases(stamp(start), stamp(end)):
        budget.yield_capacity()
        when = datetime.fromisoformat(cur.info["time"])
        key = when.strftime("%Y%m%d%H")
        path = CACHE / f"{key}-{n}.npy"
        if not path.is_file():
            rng = np.random.default_rng(int(key))
            points = tuple(coord[rng.choice(len(coord), n, replace=False)].T)
            nowcast = Nowcast(prev, cur)
            if nowcast.cloud is None:
                continue
            state = CloudState(nowcast, points)
            parts = []
            for h, future in enumerate(truth, 1):
                x = state.inputs(h)
                a = np.column_stack((x, future[CORE][points], np.full(n, h, np.float32)))
                parts.append(a[np.isfinite(a).all(1)])
            data = np.concatenate(parts)
            if len(data) < 2.7 * n:
                LOG.warning("Sparse cloud data at %s", key)
                continue
            path.parent.mkdir(exist_ok=True, parents=True)
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                np.save(f, data.astype(np.float16))
            tmp.replace(path)
        rows.append(np.load(path, allow_pickle=False))
        stamps.append(np.full(len(rows[-1]), int(when.timestamp()), np.int64))
        if len(rows) % 50 == 0:
            LOG.info("%d scenes through %s", len(rows), key)
    LOG.info("Sampled %d scenes from %s to %s", len(rows), start, end)
    if not rows:
        raise ValueError("No cloud cases")
    return np.concatenate(rows).astype(np.float32), np.concatenate(stamps)


def cached(start: str, end: str, n: int = 1800) -> tuple[np.ndarray, np.ndarray]:
    """Train on the compact samples from the image host, without full scenes."""
    rows, stamps = [], []
    expected = times(date.fromisoformat(start), date.fromisoformat(end))
    for when in expected:
        issued = int(when.timestamp())
        if issued + 10800 >= stamp(end):
            continue
        path = CACHE / f"{when:%Y%m%d%H}-{n}.npy"
        if not path.is_file():
            continue
        a = np.load(path, allow_pickle=False)
        if (
            a.ndim != 2
            or a.shape[1] != 42
            or not 2.7 * n <= len(a) <= 3 * n
            or not np.isfinite(a).all()
            or not np.isin(a[:, -1], (1, 2, 3)).all()
            or any((a[:, -1] == h).sum() > n for h in (1, 2, 3))
        ):
            raise ValueError(f"Corrupt cloud features {path.name}")
        rows.append(a)
        stamps.append(np.full(len(a), issued, np.int64))
    if not rows or len(rows) < 0.8 * len(expected):
        raise ValueError("Missing more than 20% of the planned thermal scenes")
    LOG.info(
        "Restored %d/%d cloud scenes from %s to %s",
        len(rows),
        len(expected),
        start,
        end,
    )
    return np.concatenate(rows).astype(np.float32), np.concatenate(stamps)


def optimize(train: np.ndarray, held: np.ndarray, steps: int, seed: int) -> tuple[BrightnessNet, int]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    width = train.shape[1] - 2
    net = BrightnessNet(width)
    subset = torch.from_numpy(train[rng.choice(len(train), min(len(train), 80000)), :-2])
    net.center.copy_(subset.mean(0))
    net.scale.copy_(subset.std(0).clamp_min(1.0e-4))
    val = torch.from_numpy(held[rng.choice(len(held), min(len(held), 64000), replace=False)])
    target_device = training_device()
    net.to(target_device)
    val = val.to(target_device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.02)
    best, score, iteration = None, np.inf, 0
    budget = TrainingBudget()
    for i in range(1, steps + 1):
        budget.yield_capacity()
        cases = torch.from_numpy(train[rng.integers(len(train), size=1024)])
        cases = cases.to(target_device)
        opt.param_groups[0]["lr"] = (
            0.002 * min(1.0, (i + 20) / 120) * (0.08 + 0.46 * (1 + math.cos(math.pi * i / steps)))
        )
        net.train()
        opt.zero_grad(set_to_none=True)
        delta = net(cases[:, :-2]) - cases[:, -2]
        # Keep sensitivity to large misses on rapidly changing clouds.
        loss = (torch.sqrt(1 + delta**2) + 0.008 * delta**2).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        if i == 1 or not i % max(100, steps // 24) or i == steps:
            net.eval()
            # The selected network crosses devices before calibration. A copy
            # made inside inference_mode loses the version counters needed
            # by the CPU linear layers after MPS training.
            with torch.no_grad():
                error = net(val[:, :-2]) - val[:, -2]
                mae = float(error.abs().mean())
                if mae < score:
                    best, score, iteration = deepcopy(net), mae, i
                LOG.info(
                    "Cloud %d/%d MAE %.4f best %.4f step %d",
                    i,
                    steps,
                    mae,
                    score,
                    iteration,
                )
    if best is None:
        raise ValueError("No usable brightness model")
    return best.cpu().eval(), iteration


def gate(model: Correction, data: np.ndarray, dates: np.ndarray) -> dict:
    """Check aggregate errors, cold scenes and breadth of improvement by date."""
    corrected = model.predict(data[:, :-2])
    result = {}
    for h in (1, 2, 3):
        use = data[:, -1] == h
        actual, unmodified, new = data[use, -2], data[use, 0], corrected[use]
        days, index = np.unique(dates[use] // 86400, return_inverse=True)
        initial = np.abs(unmodified - actual)
        ref = np.bincount(index, weights=initial)
        cold = actual <= -25.0
        best, weight = initial.mean(), 0.0
        options = []
        for w in (0.25, 0.5, 0.75, 1.0):
            forecast = unmodified + w * (new - unmodified)
            error = np.abs(forecast - actual)
            gain = 1 - error.mean() / initial.mean()
            cold_gain = 1 - error[cold].mean() / initial[cold].mean() if cold.sum() >= 100 else -1.0
            wins = (np.bincount(index, weights=error) < ref).mean()
            options.append(
                {
                    "weight": w,
                    "mae": round(float(error.mean()), 4),
                    "wins": round(float(wins), 4),
                    "cold_gain": round(float(cold_gain), 5),
                }
            )
            if (
                len(days) >= 70
                and gain >= 0.015
                and wins >= 0.6
                and cold_gain >= -0.02
                and error.mean() < best
            ):
                best, weight = error.mean(), w
        model.weight[h - 1] = weight
        result[str(h)] = {
            "starts": len(days),
            "pixels": len(actual),
            "movement": round(float(initial.mean()), 4),
            "updated": round(float(best), 4),
            "weight": weight,
            "options": options,
        }
        LOG.info("F%d moved %.3f corrected %.3f weight %.2f", h, initial.mean(), best, weight)
    return result


def fit(destination: Path, steps: int, seed: int, cache_only: bool = False) -> None:
    load = cached if cache_only else examples
    train, earlier = load(*GROUPS["train"])
    held, recent = load(*GROUPS["selection"])
    if earlier.max() + 10800 >= recent.min():
        raise ValueError("Cloud periods overlap")
    net, best = optimize(train, held, steps, seed)
    info = {
        "step": best,
        "seed": seed,
        "training_scenes": len(np.unique(earlier)),
        "selection_scenes": len(np.unique(recent)),
        "windows": GROUPS,
    }
    model = Correction(net, np.zeros(3), info)
    info["gates"] = gate(model, held, recent)
    destination.parent.mkdir(exist_ok=True, parents=True)
    model.save(destination)
    destination.with_suffix(".json").write_text(json.dumps(info, allow_nan=False, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--prepare", nargs=2, metavar=("START", "END"))
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=5205)
    args = parser.parse_args()
    if args.prepare:
        examples(*args.prepare)
    elif args.destination:
        fit(args.destination, args.steps, args.seed, args.cache_only)
    else:
        parser.error("Specify a checkpoint destination or --prepare START END")
