"""Fit and test the short-term response to verified errors of earlier issues."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import immediate as point
from .accelerator import training_device
from .coverage import HORIZON
from .feedback import CAP, LINEAR
from .immediate import (
    AGES,
    CHANNELS,
    HORIZONS,
    INPUTS,
    KNOTS,
    OFFSETS,
    OUTPUTS,
    SCALE,
    WIDTH,
    Immediate,
)
from .local_bias import Layout, locations
from .records import surface_history
from .reforecast import HOURS, Replay
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
SEED = 6240


def cases(replay: Replay, issues: np.ndarray, groups: int = 1, targets: bool = True) -> Iterator[tuple]:
    """Pair verifying observations with strictly earlier *fixed* model issues.

    During training rotate the station subset to limit memory. Keep all
    stations when forming the neighborhood signals and verifying at pixels.
    Missing starts, including those before this replay, supply zero signal.
    """
    if (
        not len(issues)
        or issues.min() < replay.start
        or issues.max() >= replay.end
        or (targets and issues.max() + int(KNOTS.max()) >= replay.end)
    ):
        raise ValueError("Incompatible error replay period")
    ids = replay.ids
    if not np.array_equal(locations()[0], ids):
        raise ValueError("Mismatched station order in the replay")
    weight = point.nearby(ids)
    n = len(ids)
    span = int(OFFSETS.max())
    previous = np.full((span, len(HOURS), n, CHANNELS), np.nan, np.float16)
    index = np.searchsorted(HOURS, HORIZONS)
    focus = np.searchsorted(HOURS, KNOTS)
    if not np.array_equal(HOURS[index], HORIZONS) or not np.array_equal(HOURS[focus], KNOTS):
        raise ValueError("Replay omits required forecasts")
    budget = TrainingBudget()
    for step, (start, end, block) in enumerate(replay.blocks()):
        budget.yield_capacity()
        pick = (step + np.arange(0, n, groups)) % n if groups > 1 else np.arange(n)
        rows = np.flatnonzero((issues >= start) & (issues < end))
        counts = np.concatenate([previous, block[..., list(LINEAR)]], axis=0)
        previous = counts[-span:].copy()
        if not len(rows):
            continue
        base = max(replay.start, start - int(AGES.max()))
        stop = int(issues[rows].max()) + (int(KNOTS.max()) if targets else 0)
        obs = surface_history(base, stop)[:, ids][:, :, LINEAR].astype(np.float32)
        for j in range(0, len(rows), 24):
            part = rows[j : j + 24]
            t = issues[part]
            stamp = t[:, None, None] - AGES[None, :, None]
            prior = stamp - HORIZONS[None, None, :]
            forecast = counts[prior - start + span, index[None, None]].astype(np.float32)
            # The fallback index is solely for rows whose earlier issue is
            # absent. Their missing forecast leaves a NaN innovation.
            error = obs[np.maximum(stamp - base, 0)] - forecast
            x = point.features(error, weight, pick)
            if targets:
                label = obs[t[:, None] - base + KNOTS] - counts[t[:, None] - start + span, focus]
                y = label[:, :, pick].transpose(0, 2, 3, 1)
            else:
                y = None
            yield part, x, y


def sample(replay: Replay) -> tuple[torch.Tensor, torch.Tensor]:
    """Stride seven visits every hour of day. Leave 48 h clear on both sides."""
    step = 4
    times = np.arange(replay.start + 48, replay.end - HORIZON, 7)
    size = len(times) * len(replay.ids[::step])
    x = np.empty((size, CHANNELS, WIDTH), np.float32)
    y = np.empty((size, CHANNELS, len(KNOTS)), np.float32)
    offset = 0
    for part, inputs, truth in cases(replay, times, groups=step):
        stop = offset + len(part) * inputs.shape[1]
        x[offset:stop] = inputs.reshape(-1, CHANNELS, WIDTH)
        y[offset:stop] = truth.reshape(-1, CHANNELS, len(KNOTS)) / SCALE[None, :, None]
        offset = stop
    if offset != size or size < 50000 or not np.isfinite(x).all():
        raise ValueError("Insufficient recent error histories")
    return torch.from_numpy(x), torch.from_numpy(y)


def sparsify(rows: torch.Tensor, cut: torch.Tensor) -> torch.Tensor:
    """Sometimes remove whole issues, with extra exposure to first-day conditions."""
    p = torch.rand((len(rows), 1, 1))
    age = torch.randint(1, 49, (len(rows), 1, 1))
    age = torch.where(p < 0.20, torch.minimum(age, torch.randint(1, 7, age.shape)), age)
    ok = (torch.rand((len(rows), 49)) > 0.08)[:, None, cut.flatten()]
    return rows * ((p > 0.43) | ((cut <= age) & ok))


class RecentErrors(nn.Module):
    """A direct path and one nonlinear layer. No bias so missing inputs imply no change."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUTS, point.HIDDEN, bias=False),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(point.HIDDEN, OUTPUTS, bias=False),
        )
        self.skip = nn.Linear(INPUTS, OUTPUTS, bias=False)
        self.register_buffer("cap", torch.tensor(CAP / SCALE)[None, :, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.view(len(x), -1)
        y = (self.net(flat) + self.skip(flat)).view(-1, CHANNELS, len(KNOTS))
        return self.cap * torch.tanh(y / self.cap)


def train(replay: Replay, steps: int = 2250) -> Immediate:
    if replay.meta["selection"] or replay.start < replay.meta["trained_until"]:
        raise ValueError("Cannot train on in-sample predictions")
    torch.manual_seed(SEED)
    x, y = sample(replay)
    LOG.info("Fitting short-term correction on %d station starts", len(x))
    linear = np.empty(point.SHAPES["linear"], np.float32)
    budget = TrainingBudget()
    for c in range(CHANNELS):
        for k in range(len(KNOTS)):
            budget.yield_capacity()
            target = y[:, c, k].numpy()
            known = np.isfinite(target)
            if known.sum() < 10000:
                raise ValueError("Too few verifying measurements")
            a = x[:, c].numpy()[known]
            b = target[known].clip(-3, 3)
            linear[c, :, k] = np.linalg.solve(a.T @ a + 0.01 * len(a) * np.eye(WIDTH), a.T @ b)
    net = RecentErrors()
    target_device = training_device()
    net.to(target_device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0002)
    cut = torch.tensor(OFFSETS.reshape(1, 1, -1).repeat(2, -1))
    for iteration in range(steps):
        if not iteration % 40:
            budget.yield_capacity()
        i = torch.randint(0, len(x), (1024,))
        z = net(sparsify(x[i], cut).to(target_device))
        t = y[i].to(target_device)
        err = torch.where(torch.isfinite(t), z - t, 0)
        loss = (0.8 * torch.sqrt(err.square() + 0.090**2) + 0.2 * err.square()).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if (iteration + 1) % 500 == 0:
            LOG.info("Recent response %d/%d loss %.5f", iteration + 1, steps, loss.item())
    net.cpu()
    arrays = {
        "linear": linear,
        "skip": net.skip.weight.detach().numpy().T.copy(),
        "hidden": net.net[0].weight.detach().numpy().T.copy(),
        "head": net.net[-1].weight.detach().numpy().T.copy(),
        "mix": np.zeros(point.SHAPES["mix"], np.float32),
        "gain": np.zeros(point.SHAPES["gain"], np.float32),
    }
    model = Immediate(arrays, {"train": replay.meta, "examples": len(x), "seed": SEED, "steps": steps})
    model.validate()
    net.eval()
    with torch.no_grad():
        result = net(x[:16]).numpy().transpose(2, 0, 1) * SCALE
        if not np.allclose(model.candidates(x[:16].numpy()[None])[1][0], result, atol=1e-5):
            raise ValueError("Neural response differs between training and inference")
    return model


def decide(error: np.ndarray, direct: np.ndarray, joint: np.ndarray, blocks: np.ndarray) -> dict:
    """Require an improvement in both errors and repeated wins across verifying months."""
    baseline = np.abs(error)
    mae = float(np.nanmean(baseline, dtype=np.float64))
    mse = float(np.nanmean(error**2, dtype=np.float64))
    count = int(np.isfinite(error).sum())
    score = 0.001
    choice = {"gain": 0.0, "mix": 0.0, "mae": mae, "n": count}
    if count < 10000 or not (mae > 0 and mse > 0):
        raise ValueError("Inadequate observations for selecting a short-term response")
    periods, month = np.unique(blocks, return_inverse=True)
    for mix in (0.0, 0.5, 1.0):
        prediction = (1.0 - mix) * direct + mix * joint
        for gain in (0.35, 0.65, 0.85, 1.0):
            delta = error - gain * prediction
            savings = baseline - np.abs(delta)
            wins = int((np.bincount(month, weights=np.nansum(savings, axis=1)) > 0).sum())
            improvement = float(np.nanmean(savings, dtype=np.float64)) / mae
            rmse = float(1 - np.sqrt(np.nanmean(delta**2, dtype=np.float64) / mse))
            merit = 0.8 * improvement + 0.2 * rmse - 0.00025 * gain
            if (
                len(periods) >= 10
                and wins >= 0.60 * len(periods)
                and improvement > 0.001
                and rmse > 0
                and merit > score
            ):
                score = merit
                choice.update(
                    gain=gain,
                    mix=mix,
                    mae_reduction=improvement,
                    rmse_reduction=rmse,
                    wins=wins,
                    blocks=len(periods),
                )
    return choice


def choose(model: Immediate, replay: Replay) -> None:
    if replay.start < model.info["train"]["end"] or not replay.meta["selection"]:
        raise ValueError("Recent error training and selection must be separate")
    times = np.arange(replay.start + 48, replay.end - HORIZON, 7)
    n = len(replay.ids)
    shape = (len(times), len(KNOTS), n, CHANNELS)
    direct, joint, truth = [np.empty(shape, np.float32) for _ in range(3)]
    projection = Layout.make(locations()[1]).weights
    for part, x, y in cases(replay, times):
        a, b = model.candidates(x)
        direct[part] = point.project(a, projection)
        joint[part] = point.project(b, projection)
        truth[part] = y.transpose(0, 3, 1, 2)
    report = {}
    budget = TrainingBudget()
    for j, lead in enumerate(KNOTS):
        budget.yield_capacity()
        choices = []
        for c in range(CHANNELS):
            result = decide(truth[:, j, :, c], direct[:, j, :, c], joint[:, j, :, c], (times + lead) // 672)
            for key in ("mix", "gain"):
                model.arrays[key][j, c] = result[key]
            choices.append(result)
        report[str(lead)] = choices
        LOG.info(
            "F%02d estimated MAE reduction %% %s",
            lead,
            [round(100 * r.get("mae_reduction", 0), 2) for r in choices],
        )
    model.info.update(selection=replay.meta, dev=report)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("selection", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    fit = train(Replay(args.source))
    choose(fit, Replay(args.selection, independent=False))
    fit.save(args.out)
