"""Evaluate radar evidence for falling precipitation in the first three hours.

Each training case appears twice. One copy uses the observed echo features
at issue time. The other hides the radar features. The difference in the
network's log odds can inform the occurrence forecast without replacing
the existing assessment of rain, snow, or mixed precipitation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from . import fusion, fusion_data
from .accelerator import training_device
from .coverage import HORIZON
from .phase import EchoEffect, Phase, encode
from .training import TrainingBudget

if TYPE_CHECKING:
    from .train_phase import Examples

LOG = logging.getLogger(__name__)
SEED = 13573
STEPS = 3500


@dataclass
class Observed:
    x: np.ndarray
    target: np.ndarray
    valid: np.ndarray
    lead: np.ndarray
    site: np.ndarray

    @classmethod
    def load(cls, path: Path, source: dict, reports: np.ndarray) -> Observed:
        cases = fusion_data.Examples(path, "radar", selection=source["selection"])
        if source != cases.meta:
            raise ValueError("Mismatched radar and precipitation type cases")
        data = cases.data
        ids = source["ids"]
        index = np.full(max(ids) + 1, -1, np.int32)
        index[ids] = np.arange(len(ids))
        if data["id"].min() < 0 or data["id"].max() >= len(index):
            raise ValueError("Unknown radar station")
        site = index[data["id"]]
        if site.min() < 0 or data["lead"].min() < 1 or data["lead"].max() > 3:
            raise ValueError("Unknown radar station or lead")
        valid = data["start"] + data["lead"]
        y = reports[valid - source["start"], site]
        use = (y >= 0) & np.isfinite(data["image"]).all(1)
        x = fusion.prepare("radar", data[use])[0].numpy()
        if not np.isfinite(x).all():
            raise ValueError("Incomplete radar input")
        LOG.info("Radar weather reports by type %s", np.bincount(y[use]))
        return cls(x, y[use], valid[use], data["lead"][use], site[use])

    def align(self, sample: Examples) -> tuple[np.ndarray, np.ndarray]:
        """Pair by verifying hour, lead and location with no reliance on raw row order."""

        def key(rows: Observed | Examples) -> np.ndarray:
            if (rows.site < 0).any() or (rows.site >= 1000).any():
                raise ValueError("Unsupported report station index")
            return (rows.valid.astype(np.int64) * (HORIZON + 1) + rows.lead) * 65536 + rows.site

        targets = key(sample)
        scans = key(self)
        if np.unique(scans).size != len(scans):
            raise ValueError("Repeated radar evidence for a station and lead")
        _, main, imaged = np.intersect1d(targets, scans, return_indices=True)
        if not np.array_equal(self.target[imaged], sample.target[main]):
            raise ValueError("Station labels disagree between paired scans")
        return main, self.x[imaged]


def train(archive: Observed) -> EchoEffect:
    if len(archive.target) < 50000 or np.count_nonzero(archive.target) < 2000:
        raise ValueError("Too few direct reports during radar coverage")
    budget = TrainingBudget()
    x = torch.from_numpy(archive.x)
    y = torch.from_numpy(archive.target > 0).float()
    center = x.mean(0)
    scale = x.std(0).clamp(min=0.01)
    x = ((x - center) / scale).clamp_(-6, 6)
    torch.manual_seed(SEED)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 48),
        nn.SiLU(),
        nn.Dropout(0.10),
        nn.Linear(48, 32),
        nn.SiLU(),
        nn.Dropout(0.06),
        nn.Linear(32, 1),
    )
    target_device = training_device()
    net.to(target_device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0032)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=0.0003)
    for i in range(STEPS):
        if i % 64 == 0:
            budget.yield_capacity()
        idx = torch.randint(0, len(y), (1024,))
        measured = x[idx].to(target_device)
        actual = y[idx].to(target_device)
        blind = measured.clone()
        blind[:, -38:] = 0
        out = net(torch.cat((measured, blind)))[:, 0]
        loss = nn.functional.binary_cross_entropy_with_logits(out, torch.cat((actual, actual)))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        decay.step()
    weights = tuple(t.detach().cpu().numpy().T.copy() for t in net.parameters())
    return EchoEffect((center.numpy(), scale.numpy(), *weights, np.zeros(3, np.float32)))


def select(p: np.ndarray, truth: np.ndarray, valid: np.ndarray, delta: np.ndarray) -> float:
    """Require reductions in squared and log loss, distributed across time blocks."""
    if len(p) < 1000 or truth.sum() < 60:
        return 0.0
    periods, groups = np.unique(valid // (28 * 24), return_inverse=True)
    if len(periods) < 8:
        return 0.0

    def losses(prob: np.ndarray) -> tuple[np.ndarray, float]:
        q = encode(prob).sum(1) / 1000
        loss = -np.log(np.where(truth, q, 1 - q).clip(1e-5, 1)).mean()
        return (truth - q) ** 2, float(loss)

    base, entropy = losses(p)
    best = 0.01
    weight = 0.0
    for gain in (0.25, 0.5, 0.75, 1.0):
        squared, log_loss = losses(EchoEffect.adjust(p, gain * delta))
        score = 1 - squared.mean() / max(1e-7, base.mean()) - 0.004 * gain
        improved = np.bincount(groups, weights=base - squared) > 0
        if score > best and log_loss < entropy and improved.mean() >= 0.60:
            weight = gain
            best = score
    return weight


def apply(
    model: Phase, sample: Examples, radar: Observed, p: np.ndarray, *, selection: bool = False
) -> dict:
    """Change only paired rows. Retain a separate report for the matched subset."""
    if model.echo is None:
        raise ValueError("Missing precipitation radar model")
    ids, features = radar.align(sample)
    delta = model.echo.difference(features)
    report = {}
    for h in (1, 2, 3):
        use = sample.lead[ids] == h
        subset = ids[use]
        original = p[subset]
        change = delta[use]
        event = sample.target[subset] > 0
        valid = sample.valid[subset]
        if selection:
            model.echo.gains[h - 1] = select(original, event, valid, change)
        gain = model.echo.gains[h - 1]
        if not len(subset):
            continue
        adjusted = model.echo.adjust(original, gain * change)
        p[subset] = adjusted
        before = (encode(original).sum(1) / 1000 - event) ** 2
        after = (encode(adjusted).sum(1) / 1000 - event) ** 2
        weeks, index = np.unique(valid // 168, return_inverse=True)
        block = np.bincount(index, weights=before - after)
        counts = np.bincount(index)
        draws = np.random.default_rng(5913).integers(0, len(weeks), size=(1200, len(weeks)))
        interval = np.quantile(block[draws].sum(1) / counts[draws].sum(1), [0.025, 0.975])
        report[str(h)] = {
            "gain": float(gain),
            "n": len(subset),
            "events": int(event.sum()),
            "before": round(float(before.mean()), 7),
            "after": round(float(after.mean()), 7),
            "saved95": interval.round(7).tolist(),
        }
    LOG.info("Paired radar profile %s", report)
    if selection:
        if model.echo.gains.any():
            model.info["radar"] = {
                "gains": model.echo.gains.tolist(),
                "steps": STEPS,
                "seed": SEED,
                "dev": report,
            }
        else:
            model.echo = None
    return report
