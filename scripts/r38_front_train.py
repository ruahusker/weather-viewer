"""M1 supervised frontal trajectory and dry-intrusion training on GOES only."""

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

from pipeline.plains import pacific_front as pf

LOG = logging.getLogger(__name__)


class Cases:
    def __init__(
        self, root: Path, years: tuple[int, ...], *, storms: bool = False
    ) -> None:
        if not set(years) <= set(range(2021, 2026)):
            raise ValueError("Locked year")
        if storms and 2025 in years:
            raise ValueError("No enrichment in development")
        roots = [root, root.with_name("front-storms")] if storms else [root]
        self.names = []
        self.data = []
        entries = []
        for year in years:
            for path in sorted(p for d in roots for p in d.glob(f"{year}??????.npz")):
                with np.load(path) as f:
                    if str(f["version"]) != pf.VERSION or not np.array_equal(
                        f["leads"], pf.LEADS
                    ):
                        raise ValueError("Stale archive")
                    y = f["y"]
                    ids = np.flatnonzero(
                        (y[:, :, :, 24:116] > 0).mean((1, 2, 3)) > 0.80
                    )
                    if not len(ids):
                        continue
                    entries.extend((len(self.data), j) for j in ids)
                    self.data.append((f["x"], f["paths"], f["src"], y))
                    self.names.append(path.stem)
        self.entries = np.asarray(entries)
        self.n = len(self.entries)
        LOG.info("%s %d starts %d pairs", years, len(self.data), self.n)
        if not self.n:
            raise ValueError("No targets")
        if len(set(self.names)) != len(self.names):
            raise ValueError("Overlapping training samples")

    def batch(self, ids: np.ndarray, device: str) -> tuple:
        batch = self.entries[ids]

        def variable(k: int) -> Tensor:
            return (
                torch.from_numpy(
                    np.stack(
                        [
                            self.data[i][k] if k == 2 else self.data[i][k][j]
                            for i, j in batch
                        ]
                    )
                )
                .to(device)
                .float()
            )

        x = variable(0) / 30.0
        offsets = variable(1) / 8.0
        src = variable(2)
        y = variable(3)
        h = torch.from_numpy((batch[:, 1] + 1) * 3).to(device).float()
        mean = x.new_tensor([273.0, 253.0])[None, :, None, None]
        scale = x.new_tensor([18.0, 12.0])[None, :, None, None]

        def decode(u: Tensor) -> Tensor:
            return torch.where(u > 0, (190 + (u - 1) * 0.55 - mean) / scale, 0.0)

        # Fixed water corridor, including open ocean west of coastal radar.
        valid = (y > 0).float()
        valid[:, :, :7] = 0
        valid[:, :, -7:] = 0
        valid[:, :, :, :24] = 0
        valid[:, :, :, 116:] = 0
        return x, offsets, decode(src), decode(y), h, valid


def sample(src: Tensor, offset: Tensor, origin: tuple[int, int] = pf.FIRST) -> Tensor:
    """Bilinear gather with native MPS derivatives in the sampling coordinates."""
    b, c, h, w = src.shape
    ny, nx = offset.shape[-2:]
    x = offset[:, 0] + torch.arange(nx, device=src.device)[None, None, :] + origin[1]
    y = offset[:, 1] + torch.arange(ny, device=src.device)[None, :, None] + origin[0]
    x = x.clamp(0, w - 1.001)
    y = y.clamp(0, h - 1.001)
    i = x.floor().long()
    j = y.floor().long()
    q = (j * w + i).reshape(b, 1, -1)
    flat = src.flatten(2)

    def grab(delta: int) -> Tensor:
        return torch.gather(flat, 2, (q + delta).expand(-1, c, -1)).reshape(
            b, c, ny, nx
        )

    dx = (x - i.float())[:, None]
    dy = (y - j.float())[:, None]
    return (grab(0) * (1 - dx) + grab(1) * dx) * (1 - dy) + (
        grab(w) * (1 - dx) + grab(w + 1) * dx
    ) * dy


def jacobian(d: Tensor) -> Tensor:
    """Area of the displaced cell, preserving the sign under rigid rotation."""
    dx = d[..., :-1, 1:] - d[..., :-1, :-1]
    dy = d[..., 1:, :-1] - d[..., :-1, :-1]
    return (1 + dx[:, 0]) * (1 + dy[:, 1]) - dx[:, 1] * dy[:, 0]


def loss_fn(net: pf.FrontNet, batch: tuple, *, preserve: bool = False) -> Tensor:
    x, paths, src, y, h, m = batch
    z = net(x)
    u, g, _, correction = pf.mix(z, h, paths)
    t = sample(src, u)
    # Growth may explain observed cooling, but may not replace all motion.
    den = m.sum().clamp_min(1.0)

    def photometric(a: Tensor) -> Tensor:
        return (m * F.smooth_l1_loss(a, y, beta=0.25, reduction="none")).sum() / den

    err = t + g - y

    # The same tendency should not introduce sharp displacement folds.
    def strain(a: Tensor) -> Tensor:
        return (a[:, :, 1:] - a[:, :, :-1]).square().mean() + (
            a[:, :, :, 1:] - a[:, :, :, :-1]
        ).square().mean()

    # Contrast at 60 km. Validity is common to every model.
    context = F.avg_pool2d(err * m, 5, 1, 2) / F.avg_pool2d(m, 5, 1, 2).clamp_min(0.10)
    loss = (
        0.72 * photometric(t + g)
        + 0.28 * photometric(t)
        + 0.14 * ((err - context).abs() * m).sum() / den
        + 0.005 * strain(u)
        + 0.002 * correction.square().mean()
        + 0.01 * g.square().mean()
    )
    if preserve:
        # Penalize path reversals and extreme deformation. Do not constrain
        # the angle of rotation or expect constant cloud area or rain rate.
        area = jacobian(u)
        change = F.relu(0.26 - area) + 0.15 * F.relu(area - 3)
        loss = loss + 0.10 * F.smooth_l1_loss(
            change, torch.zeros_like(change), beta=0.4
        )
    return loss


@torch.inference_mode()
def evaluate(net: pf.FrontNet, cases: Cases, device: str, bs: int) -> dict:
    net.eval()
    counts = torch.zeros(len(pf.LEADS), 2, 10, device=device)
    for i in range(0, cases.n, bs):
        x, p, src, y, h, m = cases.batch(np.arange(i, min(i + bs, cases.n)), device)
        u, g, _w, _err = pf.mix(net(x), h, p)
        corrected = sample(src, u)
        views = [sample(src, z) for z in p.unbind(1)]
        views += [corrected, corrected + g, sample(src, torch.zeros_like(u))]
        values = torch.stack(
            [(m * (v - y).abs()).sum((2, 3)) for v in views]
            + [m.sum((2, 3)), m.sum((2, 3))],
            2,
        )
        which = (h[:, None] == h.new_tensor(pf.LEADS)[None]).float()
        counts += torch.einsum("bt,bcv->tcv", which, values)
    z = counts.cpu().numpy().astype(float)

    def metric(s: np.ndarray) -> np.ndarray:
        return s[..., :8] / np.maximum(1, s[..., 8:9]) * np.array([[18.0], [12.0]])

    avg = metric(z.sum(0))
    return {
        "score": float((0.55 * avg[:, 5] + 0.45 * avg[:, 6]).mean()),
        "overall": avg.tolist(),
        "by_lead": metric(z).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name")
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--storms", action="store_true")
    parser.add_argument("--preserve", action="store_true")
    opt = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(3803)
    rng = np.random.default_rng(3803)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    folder = opt.root / "training/front"
    dest = opt.root / "work" / opt.name
    dest.mkdir(exist_ok=False, parents=True)
    train = Cases(folder, (2021, 2022, 2023, 2024), storms=opt.storms)
    dev = Cases(folder, (2025,))
    (dest / "split.json").write_text(
        json.dumps(
            {
                "train": train.names,
                "dev": dev.names,
                "preserve": opt.preserve,
                "channels": [
                    "main",
                    "slow",
                    "fast",
                    "past3",
                    "past6",
                    "corrected",
                    "growth",
                    "static",
                ],
            },
            indent=2,
        )
    )
    net = pf.FrontNet().to(opt.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.008)
    steps = train.n // opt.batch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, opt.epochs * steps, eta_min=0.00004
    )
    record = []
    best = float("inf")
    start = time.monotonic()
    for epoch in range(1, opt.epochs + 1):
        net.train()
        total = torch.zeros((), device=opt.device)
        for i, ids in enumerate(
            rng.permutation(train.n)[: steps * opt.batch].reshape(-1, opt.batch)
        ):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net, train.batch(ids, opt.device), preserve=opt.preserve)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.detach()
            if epoch == 1 and i in (0, 19, 79):
                LOG.info(
                    "First epoch %d/%d loss %.5f %.1fs",
                    i + 1,
                    steps,
                    float(total) / (i + 1),
                    time.monotonic() - start,
                )
        info = evaluate(net, dev, opt.device, opt.batch)
        score = info["score"]
        value = float(total) / steps
        if not np.isfinite(value + score):
            raise ValueError("Non-finite M1 loss")
        if score < best:
            best = score
            selected = epoch
            tmp = dest / "saving.pt"
            torch.save(
                {
                    "model": {k: v.cpu() for k, v in net.state_dict().items()},
                    "version": pf.VERSION,
                    "epoch": epoch,
                    "score": score,
                    "train": train.names,
                    "dev": dev.names,
                },
                tmp,
            )
            tmp.replace(dest / "front.pt")
        record.append(
            {
                "epoch": epoch,
                "loss": value,
                **info,
                "elapsed": time.monotonic() - start,
                "selected": selected,
            }
        )
        (dest / "epochs.json").write_text(json.dumps(record, indent=2))
        LOG.info(
            "Epoch %d loss %.5f val %.4f T13 %s best %d %.1fs",
            epoch,
            value,
            score,
            np.round(info["overall"][0], 3),
            selected,
            time.monotonic() - start,
        )
        if epoch - selected >= 5:
            break


if __name__ == "__main__":
    main()
