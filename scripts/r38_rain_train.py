"""Fit rain transport to consecutive NEXRAD observations on the training Mac.

This loss uses observations at consecutive valid times to supervise the
wind estimate. They are excluded from the predictors. A good one-hour
transport score is a diagnostic only. Operational skill requires a separate
free-running 18-hour forecast from launch observations.
"""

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

from pipeline.plains import pacific_airmass as air
from pipeline.plains import pacific_front as front
from pipeline.plains import pacific_imagery as geo
from pipeline.plains import pacific_rain_motion as motion
from pipeline.plains import pacific_rainflow as rain
from pipeline.plains import pacific_spin as spin
from pipeline.plains import pacific_steering as st
from scripts.r38_front_train import sample
from scripts.r38_windows import CENTERS, issue_hour

LOG = logging.getLogger(__name__)
N = len(CENTERS)
PIX = 32


def labels(
    dbz: np.ndarray, times: np.ndarray, issue: int
) -> tuple[np.ndarray, np.ndarray]:
    """12 km radar-area means, retaining valid fraction at every grid point."""
    if dbz.shape != (19, N, 128, 128) or times.shape != (19, N):
        raise ValueError("Missing radar geometry")
    lag = (issue + np.arange(19))[:, None] * 3600 - times
    if np.any((times != 0) & ((lag < 0) | (lag > 1200))):
        raise ValueError("Observation outside radar window")
    valid = (dbz > -100) & (times[:, :, None, None] > 0)
    # Saturation of some clear-air scans precludes a reliable intense
    # threshold. Use bounded weak echo intensity and 20 dBZ coverage.
    amplitude = np.clip((dbz.astype("f") - 4) / 24, 0, 1)
    fields = np.stack([amplitude * valid, (dbz >= 20) & valid, valid], axis=2)
    pooled = np.rint(front.reduce(fields, 4) * 240).clip(0, 240).astype("u1")
    dt = np.diff(times, axis=0) / 3600.0
    ok = (times[:-1] > 0) & (times[1:] > 0)
    return pooled, np.where(ok, dt, 0).astype("f")


class Cases:
    def __init__(self, root: Path, *, train: bool, limit: int = 0):
        folder = root / "training"
        self.names = []
        self.records = []
        for y in range(2021, 2025) if train else [2025]:
            for f in sorted((folder / "profiles").glob(f"{y}??????.npz")):
                issue = issue_hour(f.stem)
                radar = root / "truth" / f.name
                if not radar.exists() and train:
                    radar = root / "storms/truth" / f.name
                if not radar.exists():
                    continue
                with (
                    np.load(folder / "water" / f.name) as a,
                    np.load(folder / "winds" / f.name) as c,
                    np.load(f) as b,
                    np.load(radar) as t,
                ):
                    if (
                        any(int(p["issue"]) != issue for p in (a, b, c, t))
                        or str(a["version"]) != air.VERSION
                        or str(b["version"]) != rain.VERSION
                        or str(c["version"]) != spin.VERSION
                        or not np.array_equal(a["leads"], front.LEADS)
                    ):
                        raise ValueError(f"Wrong input release {f.stem}")
                    tiles, dt = labels(t["dbz"], t["times"], issue)
                    if not (tiles[:, :, 1] > 0).any():
                        continue
                    self.names.append(f.stem)
                    self.records.append((a["x"], b["profile"], c["wind"], tiles, dt))
                    if limit and len(self.names) >= limit:
                        return
        if not self.names:
            raise ValueError("Empty wind experiment")

    def batch(self, ids: np.ndarray, device: str) -> tuple[Tensor, ...]:
        def load(k: int) -> Tensor:
            return (
                torch.from_numpy(np.stack([self.records[i][k] for i in ids]))
                .to(device)
                .float()
            )

        v = torch.cat([load(1) / rain.QUANTUM, load(2).unsqueeze(2) / 128], 2)
        return load(0) / 30, v, load(3) / 240, load(4)


def lattice() -> np.ndarray:
    """Sample 24 km velocities at each 12 km radar cell center."""
    yy, xx = np.mgrid[:PIX, :PIX]
    centers = np.array(list(CENTERS.values()))
    row = (centers[:, 0, None, None] - geo.NORTH - 64 - 2) / 8 + yy / 2
    col = (centers[:, 1, None, None] - geo.WEST - 64 - 2) / 8 + xx / 2
    coords = np.stack([col, row], 0).reshape(2, N * PIX, PIX)
    if coords.min() < 0 or coords[0].max() >= st.NX - 1 or coords[1].max() >= st.NY - 1:
        raise ValueError("Radar outside steering grid")
    grid = np.stack(np.mgrid[: N * PIX, :PIX][::-1])
    return (coords - grid).astype("f")


def alignment(velocity: Tensor, radar: Tensor, dt: Tensor, grid: Tensor) -> Tensor:
    """Symmetric displacement errors over overlapping scans, including partial cells."""
    n = velocity.shape[0] * 18
    vel = (velocity[:, :-1] + velocity[:, 1:]).flatten(0, 1) * 0.5
    step = sample(vel, grid.expand(n, -1, -1, -1), (0, 0))
    step = step.reshape(n, 2, N, PIX, PIX).transpose(1, 2).reshape(n * N, 2, PIX, PIX)
    step = step * dt.reshape(n * N, 1, 1, 1)
    old = radar[:, :-1].reshape(n * N, 3, PIX, PIX)
    new = radar[:, 1:].reshape_as(old)
    # Compare both observations on the halfway surface. Neither direction
    # receives an advantage from interpolating the other scan more often.
    offset = torch.cat([-step, step], 0) * 0.5
    shifted = sample(torch.cat([old, new], 0), offset, (0, 0))
    y, x = torch.meshgrid(
        torch.arange(PIX, device=velocity.device),
        torch.arange(PIX, device=velocity.device),
        indexing="ij",
    )
    coords = offset + torch.stack([x, y])
    inside = ((coords >= 0) & (coords <= PIX - 1)).all(1, keepdim=True)
    shifted = shifted * inside

    def skill(f: Tensor) -> Tensor:
        a, b = f.chunk(2, 0)
        # Hold overlap fixed for differentiation so the motion cannot
        # reduce its own error by sending rain beyond radar range.
        va, vb = a[:, 2:], b[:, 2:]
        mask = (va * vb).detach()
        a = a[:, :2] / va.clamp_min(0.25)
        b = b[:, :2] / vb.clamp_min(0.25)
        numer = (2 * a * b * mask).sum((0, 2, 3))
        denom = ((a.square() + b.square()) * mask).sum((0, 2, 3))
        return torch.stack([numer, denom])

    return torch.stack([skill(shifted), skill(F.avg_pool2d(shifted, 3, 1, 1))])


def metric(s: Tensor) -> Tensor:
    return s[:, 0] / s[:, 1].clamp_min(1)


def objective(net: motion.Motion, batch: tuple, grid: Tensor) -> Tensor:
    x, layers, radar, dt = batch
    v, w, change = net(x, layers)
    divergence = (w * (w.clamp_min(1e-6).log() - net.prior)).sum(2).mean()
    # Favor a slowly evolving steering layer over warping individual returns.
    drift = change.diff(dim=1).square().mean()
    rough = change.diff(dim=-2).square().mean() + change.diff(dim=-1).square().mean()
    m = metric(alignment(v, radar, dt, grid))
    return (
        1
        - m.mean()
        + 0.006 * divergence
        + 0.004 * change.square().mean()
        + 0.03 * drift
        + 0.06 * rough
    )


@torch.inference_mode()
def evaluate(
    net: motion.Motion,
    cases: Cases,
    grid: Tensor,
    batch: int,
    device: str,
    *,
    controls: bool = False,
) -> dict:
    net.eval()
    n = 3 if controls else 1
    sums = torch.zeros(n, 2, 2, 2, device=device)
    weights = torch.zeros(len(rain.PRIOR), device=device)
    for i in range(0, len(cases.names), batch):
        x, layers, r, dt = cases.batch(
            np.arange(i, min(i + batch, len(cases.names))), device
        )
        v, w, _ = net(x, layers)
        weights += w.mean((1, 3, 4)).sum(0)
        sums[0] += alignment(v, r, dt, grid)
        if controls:
            sums[1] += alignment(
                (net.prior.exp().unsqueeze(3) * layers).sum(2), r, dt, grid
            )
            sums[2] += alignment(layers[:, :, -1], r, dt, grid)
    scores = [metric(s).cpu().numpy() for s in sums]
    return {
        "alignment": [s.tolist() for s in scores],
        "mean": float(scores[0].mean()),
        "weights": (weights / len(cases.names)).cpu().tolist(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--device", default="mps")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--layers-only", action="store_true")
    p.add_argument("--width", type=int, default=16)
    p.add_argument("--seed", type=int, default=3890)
    opt = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.manual_seed(opt.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(opt.seed)
    dest = opt.root / "work" / opt.name
    dest.mkdir(parents=True, exist_ok=False)
    t = time.monotonic()
    train = Cases(opt.root, train=True, limit=opt.limit)
    dev = Cases(opt.root, train=False, limit=opt.limit)
    LOG.info(
        "%d training, %d development launches in %.1fs",
        len(train.names),
        len(dev.names),
        time.monotonic() - t,
    )
    if len(train.names) < opt.batch:
        raise ValueError("Too few motion cases")
    (dest / "split.json").write_text(
        json.dumps({"train": train.names, "dev": dev.names, "seed": opt.seed})
    )
    model = motion.Motion(opt.width, residual=not opt.layers_only).to(opt.device)
    grid = torch.from_numpy(lattice()).to(opt.device)
    optim = torch.optim.AdamW(model.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, opt.epochs, eta_min=0.00007
    )
    record = []
    best = -1
    choice = 0
    for ep in range(1, opt.epochs + 1):
        model.train()
        n = len(train.names) // opt.batch
        total = torch.zeros((), device=opt.device)
        for j, ids in enumerate(
            rng.permutation(len(train.names))[: n * opt.batch].reshape(n, -1)
        ):
            batch = train.batch(ids, opt.device)
            batch[0][:, :, air.MICROWAVE] *= batch[0].new_tensor(
                (rng.random(len(ids)) > 0.35).astype("f")
            )[:, None, None, None, None]
            optim.zero_grad(set_to_none=True)
            loss = objective(model, batch, grid)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            total += loss.detach()
            if ep == 1 and j == 0:
                LOG.info(
                    "First batch %.4f in %.1fs",
                    float(loss.detach()),
                    time.monotonic() - t,
                )
        schedule.step()
        metrics = evaluate(model, dev, grid, opt.batch, opt.device, controls=ep == 1)
        if not np.isfinite(metrics["mean"] + float(total)):
            raise ValueError("Unstable motion")
        if metrics["mean"] > best:
            best = metrics["mean"]
            choice = ep
            file = dest / "motion.tmp"
            torch.save(
                {
                    "model": model.state_dict(),
                    "version": motion.VERSION,
                    "air": air.VERSION,
                    "layers": rain.VERSION,
                    "width": opt.width,
                    "residual": model.residual,
                    "epoch": ep,
                },
                file,
            )
            file.replace(dest / "motion.pt")
        record.append({"epoch": ep, "loss": float(total) / n, **metrics})
        (dest / "epochs.json").write_text(json.dumps(record, indent=1, allow_nan=False))
        LOG.info(
            "epoch %d score %s best %d %.1fs",
            ep,
            np.round(np.mean(metrics["alignment"], (1, 2)), 5),
            choice,
            time.monotonic() - t,
        )
        if ep - choice >= 4:
            break


if __name__ == "__main__":
    main()
