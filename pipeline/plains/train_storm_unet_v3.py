"""Refine two frozen StormUNet members for F04–12 using measured echo coverage.

Train on pre-2025 events only. Choose checkpoints on 2025. The validation
archive, future weather and forecasts from other systems are never opened.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .accelerator import thermal_backoff, training_device
from .companions import digest
from .coverage import ROOT
from .storm_unet import LEVELS, StormUNet, load_checkpoint, probs_from_logits, save_checkpoint, tile_exceedance_loss
from .train_storm_unet import TileStore
from .train_storm_unet_v2 import OUT_ROOT as PARENT
from .train_storm_unet_v2 import _update_ema

LOG = logging.getLogger(__name__)
OUT = ROOT / "training" / "validation_20261226" / "storm_v3"
TILES = OUT / "tiles"


def spatial_loss(logits: Tensor, target: Tensor, valid: Tensor, short_weight: float) -> Tensor:
    """Differentiable fractions error at 9 and 33 km, weighted by measured support.

    Aggregate over cases so a dry tile cannot gain skill by inventing a storm.
    Use common valid neighbors on both sides, including around coverage edges.
    """
    idx20, idx35 = list(LEVELS).index(20), list(LEVELS).index(35)
    probs = probs_from_logits(logits)[:, 0, (idx20, idx35)]
    mask = (valid[:, :1].bool() & torch.isfinite(target[:, :1])).float()
    levels = logits.new_tensor([20.0, 35.0])[None, :, None, None]
    obs = (target[:, :1] >= levels).float() * mask
    est = probs * mask
    loss = logits.new_zeros(())
    for side, weight in ((3, short_weight), (11, 1.0 - short_weight)):
        pooled = F.avg_pool2d(torch.cat((est, obs, mask), 1), side, stride=2, padding=side // 2)
        pred, truth, support = pooled[:, :2], pooled[:, 2:4], pooled[:, 4:]
        # Incomplete neighborhoods contribute in proportion to valid area.
        w = support.clamp_min(0.25).reciprocal()
        error = ((pred - truth).square() * w).sum((0, 2, 3))
        power = ((pred.square() + truth.square()) * w).sum((0, 2, 3))
        loss = loss + weight * (error / (power + 1.0)).mean()
    return loss


def loss_fn(logits: Tensor, target: Tensor, valid: Tensor, member: int) -> Tensor:
    """Retain the three ordinal heads while optimizing composite neighborhood skill."""
    original = tile_exceedance_loss(logits, target, valid)
    near, strength = (0.25, 0.38) if member == 1 else (0.45, 0.26)
    return original + strength * spatial_loss(logits, target, valid, near)


@torch.inference_mode()
def evaluate(model: StormUNet, dev: TileStore, rows: np.ndarray, device: torch.device, member: int) -> float:
    model.eval()
    losses = []
    for i in range(0, len(rows), 16):
        x, e, t, y, v = dev.batch(rows[i:i+16], device)
        losses.append(loss_fn(model(x, e, t), y, v, member) * len(x))
    return float(torch.stack(losses).sum() / len(rows))


def train(member: int, steps: int, batch: int, out: Path) -> None:
    seed = 202612260 + member
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = training_device()
    train_set, dev = TileStore(TILES / "train_f4_12"), TileStore(TILES / "development")
    if (
        train_set.day.max() >= 20250101 or dev.day.min() < 20250101 or dev.day.max() >= 20260101
        or train_set.lead.min() < 4 or train_set.lead.max() > 12
    ):
        raise ValueError("Invalid F04-12 fit and selection split")
    rows = np.flatnonzero((dev.lead >= 4) & (dev.lead <= 12))
    src = PARENT / f"network-{member}.pt"
    selected = json.loads((PARENT / "selection.json").read_bytes())
    if digest(src) != selected["files"][src.name]:
        raise ValueError("StormUNet parent failed its frozen checksum")
    net, old = load_checkpoint(src, device)
    if old["train_max_day"] >= 20250101 or old["dev_max_day"] >= 20260101:
        raise ValueError("Parent is not chronologically eligible")
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / src.name
    if checkpoint.exists():
        raise FileExistsError(checkpoint)
    ema = copy.deepcopy(net)
    net.train().requires_grad_(True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0001, weight_decay=0.0005)
    best = math.inf
    elapsed = 0.0
    started = time.monotonic()
    near = np.flatnonzero(train_set.lead <= 6)
    late = np.flatnonzero(train_set.lead > 6)
    for step in range(steps+1):
        if step:
            thermal_backoff(elapsed)
            ts = time.monotonic()
            # A dedicated early-band member sees equal counts from each lead band.
            if member == 1:
                pick = np.r_[rng.choice(near, batch // 2), rng.choice(late, batch - batch // 2)]
            else:
                pick = rng.integers(0, train_set.n, size=batch)
            x, e, t, y, v = train_set.batch(pick, device)
            warmup = min(1.0, step / min(100, max(1, steps // 10)))
            opt.param_groups[0]["lr"] = (0.00012 if member == 1 else 0.00009) * warmup * (
                0.55 + 0.45 * math.cos(math.pi * step / steps)
            )
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(x, e, t), y, v, member)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            _update_ema(ema, net, 0.992 if step > 100 else 0.95)
            elapsed = time.monotonic() - ts
        if step % 300 and step != steps:
            continue
        score = evaluate(ema, dev, rows, device, member)
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation score")
        info = dict(
            model="StormUNet-v3", member=member, seed=seed, device=str(device), step=step,
            steps=steps, batch=batch, train_tiles=train_set.n, dev_tiles=len(rows),
            train_max_day=int(train_set.day.max()), dev_max_day=int(dev.day.max()),
            parent=digest(src), source=digest(Path(__file__)), score=score,
            elapsed_s=round(time.monotonic() - started, 2), utc=datetime.now(UTC).isoformat(),
        )
        if score < best:
            save_checkpoint(ema, checkpoint, info)
            best = score
        with (out / "scores.jsonl").open("a") as stream:
            stream.write(json.dumps(info) + "\n")
        LOG.info("StormUNet-v3 GPU=%s member=%d step=%d/%d dev=%.6f best=%.6f %.1fs",
                 device, member, step, steps, score, best, info["elapsed_s"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--member", type=int, choices=(1, 2), nargs="+", default=[1, 2])
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    for i in args.member:
        train(i, args.steps, args.batch, args.out)
