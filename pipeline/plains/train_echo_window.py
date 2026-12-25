"""Time-separated training of six-hour probabilities from single-site radar measurements."""

from __future__ import annotations

import argparse
import logging
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .accelerator import training_device
from .coverage import HORIZON, NATIONAL
from .echo_window import PRODUCTS, EchoWindow, EchoWindowNet, features
from .evaluation import brier, reliability
from .reforecast import Replay
from .seasonal import SLOTS, slot
from .training import TrainingBudget
from .window_data import LIMITS, history, samples

LOG = logging.getLogger(__name__)
SEED = 67587


def extract(rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    x = features(rows["start"] + rows["lead"], rows["lead"].astype(np.float32), rows["early"], rows["late"])
    y = (rows["peak"][:, None] >= LIMITS).astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(y)


def fit(train: np.ndarray, dev: np.ndarray, steps: int = 2700) -> tuple[EchoWindowNet, int]:
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    net = EchoWindowNet()
    x, _ = extract(train[rng.integers(len(train), size=120000)])
    net.center.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(0.005))
    check, y = extract(dev[rng.integers(len(dev), size=135000)])
    target_device = training_device()
    net.to(target_device)
    check, y = check.to(target_device), y.to(target_device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.06)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0002)
    budget = TrainingBudget()
    best = float("inf")
    snapshot = None
    for i in range(1, steps + 1):
        budget.yield_capacity()
        idx = rng.integers(len(train), size=2048)
        x, t = extract(train[idx])
        x, t = x.to(target_device), t.to(target_device)
        net.train()
        p = net(x).clip(1.0e-6, 1 - 1.0e-6)
        ce = F.binary_cross_entropy(p, t, reduction="none").mean(0)
        loss = ce[0] + 1.6 * ce[1]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if not i % 180 or i == steps:
            net.eval()
            with torch.no_grad():
                err = (net(check) - y).square().mean(0)
                score = float(err[0] + 1.6 * err[1])
            if score < best:
                best = score
                at = i
                snapshot = deepcopy(net.state_dict())
            LOG.info("Windows %d/%d %s best step %s", i, steps, err.tolist(), at)
    if snapshot is None:
        raise ValueError("Unusable echo estimates")
    net.load_state_dict(snapshot)
    return net.cpu().eval(), at


def monthly(first: int, observations: np.ndarray) -> np.ndarray:
    """Earlier frequencies by site, month and time of day, pooling scarce reports."""
    bins = slot(np.arange(first, first + len(observations)))
    rates = []
    region = np.isfinite(observations).sum()
    base = np.array([(observations >= k).sum() for k in LIMITS]) / max(region, 1)
    for i in range(SLOTS):
        obs = observations[bins == i]
        n = np.isfinite(obs).sum(0)
        hits = np.column_stack([(obs >= k).sum(0) for k in LIMITS])
        freq = (hits.sum(0) + 200 * base) / (n.sum() + 200)
        rates.append((hits + 100 * freq) / (n[:, None] + 100))
    return np.stack(rates).astype(np.float32)


def evaluate(
    prob: np.ndarray,
    peak: np.ndarray,
    site: np.ndarray,
    valid: np.ndarray,
    lead: np.ndarray,
    rates: np.ndarray,
) -> dict:
    """Skill against training-climate frequencies on exactly the same station windows."""
    if (
        not np.isfinite(prob).all()
        or (prob < 0).any()
        or (prob > 1).any()
        or (prob[:, 1] > prob[:, 0] + 1.0e-6).any()
    ):
        raise ValueError("Inconsistent window probabilities")
    base = rates[slot(valid), site]
    y = peak[:, None] >= LIMITS
    out = {}
    for low, high in (
        (6, 12),
        (13, 24),
        (25, 36),
        (37, 48),
        *(((49, 60),) if NATIONAL else ()),
        (HORIZON, HORIZON),
    ):
        take = (lead >= low) & (lead <= high)
        if not take.any():
            raise ValueError("Missing window verification group")
        section = {}
        for j, name in enumerate(PRODUCTS):
            pred = prob[take, j].astype(np.float64)
            events = y[take, j].astype(np.float64)
            times = valid[take]
            stats = brier(pred, events, base[take, j], times)
            stats.update(
                times=len(np.unique(times)),
                weeks=len(np.unique(times // 168)),
                reliability=reliability(pred, events),
            )
            section[name] = stats
            LOG.info(
                "Echo window %s %d-%d skill %.3f, observed %.4f, predicted %.4f (%d pairs)",
                name,
                low,
                high,
                stats.get("skill", 0),
                stats["observed"],
                stats["predicted"],
                stats["n"],
            )
        out[f"{low}-{high}"] = section
    return out


def choose(scores: dict) -> list[str]:
    """Require support, useful calibration and repeatable skill on development data."""
    selected = []
    for key in PRODUCTS:
        groups = [group[key] for group in scores.values()]
        if all(
            r["events"] >= 100
            and r["weeks"] >= 30
            and r.get("skill", 0) > 0.008
            and 0.67 * r["observed"] <= r["predicted"] <= 1.50 * r["observed"]
            for r in groups
        ):
            selected.append(key)
    return selected


def train(source: Path, selection: Path, out: Path) -> None:
    prior = Replay(source)
    dev = Replay(selection, independent=False)
    if prior.end > dev.start or not dev.meta["selection"] or not np.array_equal(prior.ids, dev.ids):
        raise ValueError("Overlapping six-hour radar samples")
    obs = history(prior.start, prior.end)
    x = samples(prior, obs)
    check = samples(dev, history(dev.start, dev.end))
    net, at = fit(x, check)
    rates = monthly(prior.start, obs)
    model = EchoWindow(
        net,
        {
            "train": prior.meta,
            "selection": dev.meta,
            "step": at,
            "examples": len(x),
            "rates": rates.round(7).tolist(),
        },
    )
    valid = check["start"] + check["lead"]
    p = model.predict(valid, check["lead"].astype(np.float32), check["early"], check["late"])
    scores = evaluate(p, check["peak"], check["site"], valid, check["lead"], rates)
    model.info.update(dev=scores, products=choose(scores))
    model.save(out)
    LOG.info("Window development selection %s", model.info["products"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "selection", "out"):
        ap.add_argument(key, type=Path)
    train(**vars(ap.parse_args()))
