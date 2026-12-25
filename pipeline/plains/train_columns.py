"""Train the vertical reconstruction against intermediate balloon measurements."""

from __future__ import annotations

import argparse
import json
import logging
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .accelerator import training_device
from .column_data import COLUMN_DIR, quality, stations
from .columns import (
    MANDATORY,
    MIDDLE,
    PRESSURES,
    SCALES,
    Interpolator,
    linear,
    predictors,
)
from .observations import instant
from .training import TrainingBudget, parse_date

LOG = logging.getLogger(__name__)


@dataclass
class Launches:
    t: np.ndarray
    ground: np.ndarray
    levels: np.ndarray
    station: np.ndarray

    @classmethod
    def load(cls, first: int, end: int) -> Launches:
        rows = []
        for n, site in enumerate(stations()):
            with np.load(COLUMN_DIR / (site["id"] + ".npz"), allow_pickle=False) as src:
                t, s, a = src["hours"], src["surface"], src["profiles"]
                mandatory = a[:, MANDATORY]
                required = np.isfinite(mandatory[:, :, [0, 2, 3, 4]]).all(axis=-1)
                valid = (t >= first) & (t < end) & quality(s, a)
                valid &= (required | (PRESSURES[MANDATORY] >= s[:, :1])).all(axis=-1)
                valid &= np.isfinite(a[:, MIDDLE, :4]).mean((1, 2)) >= 0.4
                rows.append((t[valid], s[valid], a[valid], np.full(valid.sum(), n)))
        return cls(*(np.concatenate(blocks) for blocks in zip(*rows)))

    def arrays(self) -> tuple[np.ndarray, ...]:
        subset = self.levels[:, MANDATORY]
        x = predictors(self.ground, subset, self.t)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite upper air anchors")
        reference, ramp = linear(self.ground, subset)
        target = (self.levels[:, MIDDLE, :4] - reference[:, MIDDLE, :4]) / SCALES
        return x, ramp, target


def summary(diff: np.ndarray, delta: np.ndarray) -> dict:
    """Assess temperature/dew point in Celsius and u/v wind in knots."""

    def stats(section: np.ndarray) -> dict:
        errors = diff[:, section]
        adjusted = errors - delta[:, section]
        return {
            "observations": np.isfinite(errors).sum((0, 1)).tolist(),
            "linear_mae": np.nanmean(np.abs(errors), (0, 1), dtype=np.float64).round(4).tolist(),
            "learned_mae": np.nanmean(np.abs(adjusted), (0, 1), dtype=np.float64).round(4).tolist(),
        }

    result = {"all": stats(np.arange(len(MIDDLE)))}
    for j, p in enumerate(PRESSURES[MIDDLE]):
        result[str(int(p))] = stats(np.array([j]))
    return result


def train(folder: Path, first: int, split: int, end: int, steps: int = 6800, seed: int = 871) -> None:
    if not first < split < end:
        raise ValueError("Expected time-separated training and validation launches")
    folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    x, scale, y = Launches.load(first, split).arrays()
    vx, vs, vy = Launches.load(split, end).arrays()
    center = x.mean(0, dtype=np.float64).astype(np.float32)
    std = x.std(0, dtype=np.float64).astype(np.float32).clip(0.01)
    a = torch.from_numpy(((x - center) / std).clip(-6, 6))
    v = torch.from_numpy(((vx - center) / std).clip(-6, 6))
    train_factor, train_y = torch.from_numpy(scale), torch.from_numpy(y)
    test_factor, test_y = torch.from_numpy(vs), torch.from_numpy(vy)
    LOG.info("Fitting to %d soundings, selecting on %d", len(x), len(vx))
    net = nn.Sequential(
        nn.Linear(x.shape[1], 96),
        nn.SiLU(),
        nn.Dropout(0.08),
        nn.Linear(96, 96),
        nn.SiLU(),
        nn.Dropout(0.06),
        nn.Linear(96, len(MIDDLE) * 4),
    )
    target_device = training_device()
    net.to(target_device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.018, betas=(0.9, 0.98))
    best, saved, position = float("inf"), None, 0
    budget = TrainingBudget()
    for i in range(1, steps + 1):
        budget.yield_capacity()
        net.train()
        opt.param_groups[0]["lr"] = 0.002 * (0.12 + 0.88 * 0.5 * (1 + math.cos(math.pi * i / steps)))
        rows = torch.randint(len(a), (512,))
        truth = train_y[rows].to(target_device)
        known = torch.isfinite(truth)
        diff = (
            net(a[rows].to(target_device)).view(len(rows), -1, 4)
            * train_factor[rows, :, None].to(target_device)
            - truth.nan_to_num()
        )
        loss = ((0.15**2 + diff.square()).sqrt() * known).sum() / known.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        if i % 250 == 0 or i == steps:
            net.eval()
            with torch.inference_mode():
                pred = net(v.to(target_device)).cpu().view(len(v), -1, 4) * test_factor[:, :, None]
                score = float((pred - test_y).abs().nanmean())
            if score < best:
                best, saved, position = score, deepcopy(net.state_dict()), i
            LOG.info("%d/%d %.5f best %.5f step %d", i, steps, score, best, position)
    if saved is None:
        raise ValueError("No finite upper air estimates")
    net.load_state_dict(saved)
    net.cpu()
    weights = [p.detach().numpy().T.copy() for p in net.parameters()]
    mix = np.ones((len(MIDDLE), 4), np.float32)
    model = Interpolator(center, std, *weights, mix, end - 1)
    adjusted = model.estimate(vx) * vs[..., None]
    for j in range(len(MIDDLE)):
        for k in range(4):
            error = vy[:, j, k] * SCALES[k]
            valid = np.isfinite(error)
            if valid.sum() < 200:
                mix[j, k] = 0.0
                continue
            ref = np.abs(error[valid]).mean()
            gain, strength = 0.0, 0.0
            for value in (0.33, 0.66, 1.0):
                candidate = np.abs(error[valid] - value * adjusted[valid, j, k]).mean()
                improvement = 1 - candidate / max(ref, 0.001)
                if improvement > max(gain, 0.006):
                    gain, strength = improvement, value
            mix[j, k] = strength
    metrics = summary(vy * SCALES, adjusted * mix)
    info = {
        "first": instant(first).isoformat(),
        "split": instant(split).isoformat(),
        "end_exclusive": instant(end).isoformat(),
        "training_cases": len(x),
        "selection_cases": len(vx),
        "seed": seed,
        "step": position,
        "scores": metrics,
    }
    (folder / "selection.json").write_text(json.dumps(info, allow_nan=False, indent=2))
    model.save(folder / "vertical.npz")
    LOG.info("Vertical reconstruction %s", metrics["all"])


def verify(path: Path, start: int, end: int) -> dict:
    """Independent verification with observed anchors, separate from forecast error."""
    model = Interpolator.load(path)
    if start <= model.cutoff:
        raise ValueError("Test overlaps training or selection")
    x, factor, y = Launches.load(start, end).arrays()
    return {
        "first": instant(start).isoformat(),
        "end_exclusive": instant(end).isoformat(),
        "cases": len(x),
        "scores": summary(y * SCALES, model.estimate(x) * factor[..., None]),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--first", type=parse_date, default="2005-01-01")
    ap.add_argument("--split", type=parse_date, default="2025-01-01")
    ap.add_argument("--end", type=parse_date, default="2026-01-01")
    ap.add_argument("--steps", type=int, default=6800)
    ap.add_argument("--test", type=Path, help="Verify on --first through --end (exclusive)")
    args = ap.parse_args()
    if args.test:
        result = verify(args.folder / "vertical.npz", args.first, args.end)
        args.test.write_text(json.dumps(result, allow_nan=False, indent=2))
    else:
        train(args.folder, args.first, args.split, args.end, args.steps)
