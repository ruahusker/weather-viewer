"""Train launch water content on matched simultaneous ABI and NCR observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from pipeline.plains import pacific_liquid as rain
from pipeline.plains import pacific_spectrum as spec
from scripts.r38_spectral_train import SignaturePairs

LOG = logging.getLogger(__name__)


def targets(z: Tensor, ceil: Tensor) -> tuple[Tensor, Tensor]:
    mass = rain.moment(z)
    valid = (z > -100).float()
    log = torch.log1p(mass / rain.SCALE)
    n = F.avg_pool2d(valid, 21, 1, 10)
    mean = F.avg_pool2d(log * valid, 21, 1, 10) / n.clamp_min(0.05)
    detail = ((log - mean) * 0.7).tanh()
    return torch.cat([log, mass.sqrt() * 4, mass * 4, detail], 1), valid * (
        (ceil >= 45) | (z < ceil)
    )


def loss_fn(raw: Tensor, z: Tensor, ceil: Tensor) -> Tensor:
    q, v = targets(z, ceil)
    estimate = rain.metrics(raw)
    wt = estimate.new_tensor([1.0, 0.55, 0.28, 0.75])[None, :, None, None]
    per_channel = (q - estimate).square() * wt
    return (v * per_channel).sum() / v.sum().clamp_min(1)


@torch.inference_mode()
def evaluate(net: spec.Spectral, dev: SignaturePairs, device: str, batch: int) -> dict:
    net.eval()
    sums = torch.zeros((6, 4), device=device)
    for i in range(0, dev.n, batch):
        x, y, c = dev.batch(np.arange(i, min(dev.n, i + batch)), device)
        t, m = targets(y, c)
        p = rain.metrics(net(x))
        sums += torch.stack(
            [
                (m * k).sum((0, 2, 3))
                for k in (t, p, t * t, p * p, p * t, torch.ones_like(t))
            ]
        )
    a, b, c, d, e, n = sums.cpu().numpy().astype(float)
    error = (c - 2 * e + d) / (c - a * a / n).clip(1e-7)
    corr = (e - a * b / n) / np.sqrt(((c - a * a / n) * (d - b * b / n)).clip(1.0e-7))
    return {
        "relative": error.tolist(),
        "correlation": corr.tolist(),
        "value": float(error[0] + 0.25 * error[3]),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--start", type=Path)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="mps")
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.manual_seed(3829)
    torch.set_num_threads(2)
    rng = np.random.default_rng(3829)
    dest = opt.root / "work" / opt.name
    dest.mkdir(parents=True, exist_ok=False)
    train = SignaturePairs(opt.root, (2021, 2022, 2023, 2024))
    dev = SignaturePairs(opt.root, (2025,))
    start = None
    net = spec.Spectral(multiband=True)
    if opt.start:
        start = hashlib.sha256(opt.start.read_bytes()).hexdigest()
        net.load_state_dict(spec.load(opt.start).state_dict())
    net.head[-1].reset_parameters()
    with torch.no_grad():
        net.head[-1].bias.copy_(torch.tensor([-1.25, -1.8, -2.4, 0.0]))
    net = net.to(opt.device)
    (dest / "split.json").write_text(
        json.dumps({"train": train.stamps, "dev": dev.stamps, "start": start})
    )
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01)
    steps = train.n // opt.batch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps * opt.epochs, eta_min=0.00005
    )
    best, selected = float("inf"), 0
    before = time.monotonic()
    history = []
    for epoch in range(1, opt.epochs + 1):
        net.train()
        total = torch.zeros((), device=opt.device)
        for ids in rng.permutation(train.n)[: steps * opt.batch].reshape(-1, opt.batch):
            x, y, c = train.batch(ids, opt.device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(x), y, c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.detach()
        report = evaluate(net, dev, opt.device, opt.batch)
        val = report["value"]
        loss = float(total) / steps
        if not np.isfinite(val + loss):
            raise ValueError("Unstable launch retrieval")
        if val < best:
            best, selected = val, epoch
            tmp = dest / "saving.pt"
            torch.save(
                {
                    "version": rain.VERSION,
                    "architecture": spec.VERSION,
                    "epoch": epoch,
                    "score": val,
                    "model": {k: v.cpu() for k, v in net.state_dict().items()},
                },
                tmp,
            )
            tmp.replace(dest / "liquid.pt")
        elapsed = time.monotonic() - before
        history.append(
            dict(report, epoch=epoch, loss=loss, selected=selected, seconds=elapsed)
        )
        (dest / "epochs.json").write_text(json.dumps(history, indent=2))
        LOG.info(
            "epoch %d loss %.5f relative %s corr %s selected %d %.1fs",
            epoch,
            loss,
            np.round(report["relative"], 3),
            np.round(report["correlation"], 3),
            selected,
            elapsed,
        )
        if epoch - selected >= 4:
            break


if __name__ == "__main__":
    main()
