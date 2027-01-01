"""M1 supervised Pacific C08/C10/C13 forecasting from launch-time measurements."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from pipeline.plains import pacific_cloud as cloud

LOG = logging.getLogger(__name__)


def pairs(root: Path, years: list[int]) -> tuple[Tensor, ...]:
    """No target, even on 31 December, crosses a calendar split."""
    pieces = []
    for y in years:
        with np.load(root / f"cloud-{y}.npz") as f:
            t, ir, flow = f["hours"], f["ir"], f["flow"]
        if not np.all(np.diff(t) == 12):
            raise ValueError("Misaligned cloud times")
        valid = (ir[:, cloud.OBS] > 0).mean((1, 2, 3)) > 0.94
        ids = np.flatnonzero(
            valid[1:] & valid[:-1] & ((flow[:-1, 8] > 0).mean((1, 2)) > 0.50)
        )
        pieces.append((ir[ids], flow[ids], ir[ids + 1], t[ids]))
    return tuple(torch.from_numpy(np.concatenate(x)) for x in zip(*pieces))


def batch(data: tuple[Tensor, ...], ids: Tensor, device: str) -> tuple[Tensor, ...]:
    ir, flow, target, hours = [x.index_select(0, ids).to(device) for x in data]
    x = cloud.fields(ir, flow, cloud.clock_fields(hours))
    y = cloud.brightness(target)[:, cloud.OBS]
    mask = (target[:, cloud.OBS] > 0).float()
    return x, y, mask


def classes(y: Tensor) -> Tensor:
    # The training targets are two *spectral* events, not rain labels.
    return torch.stack(
        [y[:, 2] < (245 - 273) / 18, y[:, 1] > (261 - 253) / 12], dim=1
    ).float()


def loss_fn(p: Tensor, y: Tensor, m: Tensor) -> Tensor:
    idx = (slice(None), slice(None), *cloud.VIEW)
    y, m, p = y[idx], m[idx], p[idx]
    err = F.smooth_l1_loss(p[:, :3], y, beta=0.3, reduction="none")
    event = F.binary_cross_entropy_with_logits(p[:, 3:], classes(y), reduction="none")
    # Preserve gradients across the edges of water-vapor and cloud structures.
    diff = p[:, :3] - y
    grad = 0
    for d in (2, 3):
        grad = (
            grad
            + (
                torch.diff(diff, dim=d).abs()
                * m.narrow(d, 1, m.size(d) - 1)
                * m.narrow(d, 0, m.size(d) - 1)
            ).mean()
        )
    return (err * m).mean() + 0.25 * (event * m[:, (2, 1)]).mean() + 0.08 * grad


@torch.inference_mode()
def evaluate(
    net: cloud.CloudEvolution, data: tuple[Tensor, ...], device: str, size: int
) -> dict:
    net.eval()
    total = []
    for ids in torch.arange(len(data[0])).split(size):
        x, y, m = batch(data, ids, device)
        p = net(x)
        ix = (slice(None), slice(None), *cloud.VIEW)
        diffs = [(z[ix] - y[ix]).abs() * m[ix] for z in (x[:, :3], x[:, 3:6], p[:, :3])]
        event = (torch.sigmoid(p[ix][:, 3:]) - classes(y[ix])).square() * m[ix][
            :, (2, 1)
        ]
        total.append(
            torch.cat([a.sum((0, 2, 3)) for a in (*diffs, m[ix], event)]).cpu().numpy()
        )
    agg = np.sum(total, axis=0, dtype=np.float64)
    scale = agg[9:12].clip(1)
    mae = (agg[:9].reshape(3, 3) / scale) * [8, 12, 18]
    brier = agg[-2:] / scale[[2, 1]]
    return {
        "n": len(data[0]),
        "persistence_k": mae[0].tolist(),
        "motion_k": mae[1].tolist(),
        "forecast_k": mae[2].tolist(),
        "brier": brier.tolist(),
        "score": float(mae[-1].mean() + 4 * brier.mean()),
    }


def train(root: Path, output: Path, epochs: int, size: int, device: str) -> None:
    torch.manual_seed(3801)
    output.mkdir(exist_ok=True, parents=True)
    train_set = pairs(root, [2020, 2021, 2022, 2023, 2024])
    dev = pairs(root, [2025])
    LOG.info(
        "GOES C08/C10/C13 %s train=%s validation=%s device=%s",
        cloud.VERSION,
        len(train_set[0]),
        len(dev[0]),
        device,
    )
    net = cloud.CloudEvolution().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0001)
    best = float("inf")
    history = []
    for e in range(epochs):
        net.train()
        t = time.monotonic()
        total = 0.0
        for i, ids in enumerate(torch.randperm(len(train_set[0])).split(size)):
            x, y, valid = batch(train_set, ids, device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(x), y, valid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            total += float(loss.detach().cpu()) * len(ids)
            if i % 80 == 0:
                LOG.info(
                    "epoch=%d n=%d loss=%.4f elapsed=%.1f",
                    e + 1,
                    i,
                    total / min(len(train_set[0]), (i + 1) * size),
                    time.monotonic() - t,
                )
        scheduler.step()
        info = evaluate(net, dev, device, size)
        info.update(
            epoch=e + 1, loss=total / len(train_set[0]), elapsed=time.monotonic() - t
        )
        history.append(info)
        LOG.info("development %s", json.dumps(info))
        (output / "cloud.json").write_text(
            json.dumps(history, indent=2, allow_nan=False)
        )
        if info["score"] < best:
            best = info["score"]
            best_epoch = e
            checkpoint = {
                "version": cloud.VERSION,
                "train": [2020, 2024],
                "dev": 2025,
                "model": {k: v.cpu() for k, v in net.state_dict().items()},
                "epoch": e + 1,
            }
            torch.save(checkpoint, output / "cloud.tmp")
            (output / "cloud.tmp").replace(output / "cloud.pt")
        if e - best_epoch >= 5:
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(2)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    train(args.data, args.output, args.epochs, args.batch, args.device)
