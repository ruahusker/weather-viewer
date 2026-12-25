"""Train a bounded surface response and enable only repeatable improvements.

Use observation targets from the same valid times and station cells as the
environmental features. Fit on out-of-period forecasts. Development matches
set shrinkage independently by weather variable and horizon. The untouched
period is scored as part of the hourly joint forecast in verify_joint.
"""

from __future__ import annotations

import argparse
import json
import logging
from functools import partial
from pathlib import Path

import numpy as np
import torch

from .accelerator import training_device
from .coverage import HORIZON
from .forecast import constrain
from .local_bias import locations
from .precip import GROUPS
from .precip_cases import LEADS, WIDTH, Cases
from .records import surface_history
from .surface_response import (
    CAP,
    CHANNELS,
    NAMES,
    SCALE,
    SurfaceNet,
    SurfaceResponse,
    features,
)
from .training import TrainingBudget, parse_date

LOG = logging.getLogger(__name__)
# Never tune east and north winds separately. The same contraction is applied
# to both vector components and evaluated with the resulting scalar speed.
SUBSETS = ((0,), (1,), (2, 3, 4), (5,), (6,), (7,), (8,))
TRIALS = (0.25, 0.50, 0.75, 1.0)


def sample_indices(issues: int, length: int, stride: int) -> np.ndarray:
    """Sample every site and lead equally over each full cycle of issues."""
    if stride < 1 or length < 1 or issues < 1:
        raise ValueError("Invalid surface sample dimensions")
    pick = np.arange(0, issues * length, stride)
    if stride > 1 and length % stride == 0:
        # The national block is 1,080 sites × 14 leads. A fixed step of seven
        # takes the same seventh of the block forever. Rotate once per issue,
        # keeping the original row count and sorted order for slab reads.
        pick.reshape(issues, -1)[:] += (np.arange(issues) % stride)[:, None]
    elif np.gcd(stride, length) != 1:
        raise ValueError("Uneven surface sample")
    return pick


def examples(
    path: Path, selection: bool, stride: int
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Load matched examples in bounded time slabs without materializing a 5-year copy."""
    cases = Cases(path, selection)
    meta = cases.source
    start, end = meta["start"], meta["end"]
    if end > parse_date("2026-01-01") or (
        not selection and end > parse_date("2025-01-01")
    ):
        raise ValueError("Surface adjustment must precede independent testing")
    ids, _ = locations()
    issue = np.arange(start, end - LEADS[-1], cases.meta["stride"])
    length = len(ids) * len(LEADS)
    if not np.array_equal(ids, meta["ids"]) or len(issue) * length != len(cases.rows):
        raise ValueError("Ineligible surface sample")
    pick = sample_indices(len(issue), length, stride)
    x = np.empty((len(pick), WIDTH), np.float16)
    y = np.empty((len(pick), len(CAP)), np.float32)
    valid = np.empty(len(pick), np.int32)
    budget = TrainingBudget()
    for i in range(0, len(issue), 130):
        stop = min(len(issue), i + 130)
        part = slice(*np.searchsorted(pick, [i * length, stop * length]))
        k = pick[part]
        t = issue[k // length]
        lead = LEADS[k % length // len(ids)]
        block = cases.rows[k]
        if (
            not np.array_equal(block["start"], t)
            or not np.array_equal(block["lead"], lead)
            or not np.array_equal(block["x"][:, 25], lead)
            or not np.isfinite(block["x"]).all()
        ):
            raise ValueError("Misaligned surface examples")
        a = issue[i]
        measured = surface_history(a, int(issue[stop - 1] + LEADS[-1]))
        valid[part] = t + lead
        x[part] = block["x"]
        y[part] = measured[valid[part] - a, ids[k % len(ids)]][:, CHANNELS]
        del measured
        budget.yield_capacity()
    if valid.min() <= start or valid.max() >= end:
        raise ValueError("Invalid surface verification dates")
    LOG.info("Surface %d pairs ending at %d", len(valid), valid.max())
    return meta, x, y, valid


def fit(model: SurfaceNet, x: np.ndarray, y: np.ndarray, steps: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    subset = torch.from_numpy(features(x[::32]))
    model.center.copy_(subset.mean(0))
    model.scale.copy_(subset.std(0).clamp_min(0.05))
    target_device = training_device()
    model.to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=0.0002
    )
    scale = torch.from_numpy(SCALE.copy()).to(target_device)
    budget = TrainingBudget()
    for step in range(1, steps + 1):
        budget.yield_capacity()
        k = rng.integers(0, len(x), size=1536)
        z = torch.from_numpy(features(x[k])).to(target_device)
        obs = torch.from_numpy(y[k]).to(target_device)
        known = torch.isfinite(obs)
        optimizer.zero_grad(set_to_none=True)
        diff = (obs.nan_to_num() - z[:, : len(CAP)] - model(z)) / scale
        # The quadratic term discourages improving the median by sacrificing the tails.
        squared = diff.square()
        error = torch.sqrt(0.12 + squared) + 0.075 * squared.clamp_max(36)
        loss = ((error * known).sum(0) / known.sum(0).clamp_min(4)).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if step % 1000 == 0 or step == steps:
            LOG.info("Surface %d/%d loss %.5f", step, steps, float(loss.detach()))
    model.cpu().eval()


def metrics(error: np.ndarray, fold: np.ndarray) -> tuple[np.ndarray, ...]:
    """MAE, squared error, absolute bias, and four alternating 28-day sets."""
    absolute = np.abs(error)
    by_fold = np.stack(
        [np.nanmean(absolute[fold == i], axis=0, dtype=np.float64) for i in range(4)]
    )
    return (
        np.nanmean(absolute, axis=0, dtype=np.float64),
        np.nanmean(error * error, axis=0, dtype=np.float64),
        np.abs(np.nanmean(error, axis=0, dtype=np.float64)),
        by_fold,
    )


def choose(prior: tuple, candidate: tuple, columns: tuple) -> np.ndarray:
    """Require lower absolute error, consistent weeks and no material RMS or bias penalty."""
    original, mse, bias, weeks = prior
    new, sq, offset, parts = candidate
    gain = 1 - new / original
    passed = (
        (gain >= 0.001)
        & (sq <= mse * 1.001)
        & (offset <= bias + 0.035 * original)
        & ((parts < weeks).sum(0) >= 3)
        & np.all(parts < weeks * 1.01, axis=0)
    )
    score = np.zeros(len(original), np.float64)
    for group in columns:
        idx = list(group)
        if np.all(passed[idx]):
            score[idx] = np.mean(gain[idx] + 0.25 * (1 - np.sqrt(sq[idx] / mse[idx])))
    return score


def assess(
    initial: np.ndarray,
    delta: np.ndarray,
    truth: np.ndarray,
    blocks: np.ndarray,
    weight: np.ndarray | float,
) -> tuple:
    result = initial.copy()
    result[:, : len(CAP)] += delta * weight
    return metrics(truth - constrain(result)[:, : len(CAP)], blocks)


def select(
    x: np.ndarray, y: np.ndarray, valid: np.ndarray, delta: np.ndarray
) -> tuple[np.ndarray, list]:
    """Shrink on the development year. Re-evaluate selected groups together after constraints."""
    leads = x[:, 25]
    fold = (valid - valid.min()) // (24 * 28) % 4
    gain = np.zeros((HORIZON + 1, len(CAP)), np.float32)
    report = []
    for lo, hi in GROUPS:
        k = (leads >= lo) & (leads <= hi)
        initial, d, truth, blocks = (
            x[k, :18].astype(np.float32),
            delta[k],
            y[k],
            fold[k],
        )
        # Other columns in the feature matrix contain log-odds. They play no
        # role in the constraints on the nine continuous fields.
        initial[:, 9:] = 0
        if np.isfinite(truth).sum(0).min() < 5000 or len(np.unique(blocks)) != 4:
            raise ValueError("Inadequate coverage for surface response")

        measure = partial(assess, initial, d, truth, blocks)
        original = measure(0)
        weight = np.zeros(len(CAP), np.float32)
        best = np.zeros(len(CAP))
        for strength in TRIALS:
            step = choose(original, measure(strength), SUBSETS)
            take = step > best + 0.00015
            weight[take] = strength
            best[take] = step[take]
        # Joint constraints (dew point <= T and peak >= wind) can affect a
        # neighboring field. Back off the offending pair when that happens.
        for _ in range(3):
            proposal = measure(weight)
            bad = (
                (proposal[0] > 1.001 * original[0])
                | (proposal[1] > 1.001 * original[1])
                | (proposal[2] > original[2] + 0.035 * original[0])
            )
            if not bad.any():
                break
            for linked in ([0, 1], [2, 3, 4, 5], [6], [7], [8]):
                if bad[linked].any():
                    weight[linked] = 0
        chosen = measure(weight)
        gain[lo : hi + 1] = weight
        LOG.info(
            "Surface F%02d–%02d weights %s, gain %% %s",
            lo,
            hi,
            weight,
            np.round((1 - chosen[0] / original[0]) * 100, 2),
        )
        report.append(
            {
                "leads": [lo, hi],
                "fields": list(NAMES),
                "pairs": np.isfinite(truth).sum(0).tolist(),
                "weights": weight.tolist(),
                "mae_before": original[0].round(5).tolist(),
                "mae_after": chosen[0].round(5).tolist(),
                "rmse_before": np.sqrt(original[1]).round(5).tolist(),
                "rmse_after": np.sqrt(chosen[1]).round(5).tolist(),
            }
        )
    return gain, report


def run(source: Path, model: Path, selection: Path, steps: int, seed: int) -> None:
    torch.manual_seed(seed)
    meta, x, y, _ = examples(source, False, 7)
    net = SurfaceNet()
    fit(net, x, y, steps, seed)
    del x, y
    dev, x, y, valid = examples(selection, True, 1)
    if dev["start"] < meta["end"]:
        raise ValueError("Overlapping surface adjustment forecasts")
    response = SurfaceResponse(
        net,
        np.zeros((HORIZON + 1, len(CAP)), np.float32),
        {
            "train": meta,
            "selection": dev,
            "seed": seed,
            "steps": steps,
            "sampling": "every seventh row, rotate offset when issue length is divisible by seven",
        },
    )
    delta = response.predict(x)
    response.gain, scores = select(x, y, valid, delta)
    response.info.update(scores=scores)
    response.save(model)
    model.with_suffix(".json").write_text(
        json.dumps(response.info, allow_nan=False, indent=2)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=11000)
    parser.add_argument("--seed", type=int, default=8651)
    run(**vars(parser.parse_args()))
