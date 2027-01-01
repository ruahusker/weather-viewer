"""Fit an hourly rotating wind correction using only observed GOES-West targets.

The differentiable solver composes 18 hourly departures at 24 km before
sampling measured IR and water vapor at 12 km. Native inference integrates
the corrected wind at 12 km. Inspect that second integration separately.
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
from pipeline.plains import pacific_front as pf
from pipeline.plains import pacific_spin as spin
from pipeline.plains import pacific_steering as steer
from scripts.r38_front_train import sample
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


class Cases:
    def __init__(self, folder: Path, *, training: bool, limit: int = 0):
        self.records = []
        self.names = []
        split = range(2021, 2025) if training else (2025,)
        for year in split:
            for file in sorted((folder / "water").glob(f"{year}??????.npz")):
                target = folder / "front" / file.name
                if training and not target.exists():
                    target = folder / "front-storms" / file.name
                wind = folder / "winds" / file.name
                if not target.is_file() or not wind.is_file():
                    raise FileNotFoundError(f"Missing training pair {file.stem}")
                issue = issue_hour(file.stem)
                with np.load(file) as a, np.load(target) as t, np.load(wind) as f:
                    if (
                        any(int(pack["issue"]) != issue for pack in (a, t, f))
                        or str(a["version"]) != air.VERSION
                        or str(t["version"]) != pf.VERSION
                        or str(f["version"]) != spin.VERSION
                        or not np.array_equal(a["leads"], pf.LEADS)
                        or not np.array_equal(t["leads"], pf.LEADS)
                        or not 0 <= float(f["age"]) <= 0.2
                    ):
                        raise ValueError("Misaligned launch packet")
                    self.records.append(
                        (a["x"], f["wind"], f["age"].astype("f"), t["src"], t["y"])
                    )
                    self.names.append(file.stem)
                if limit and len(self.records) >= limit:
                    return
        if not self.names:
            raise ValueError("No training data")
        LOG.info("%d starts from %d to %d", len(self.names), min(split), max(split))

    def batch(self, ids: np.ndarray, device: str) -> tuple:
        def at(index: int) -> Tensor:
            a = np.stack([self.records[i][index] for i in ids])
            return torch.from_numpy(a).to(device).float()

        def kelvin(a: Tensor) -> Tensor:
            m = a.new_tensor([273.0, 253.0])[:, None, None]
            s = a.new_tensor([18.0, 12.0])[:, None, None]
            return torch.where(a > 0, (190 + (a - 1) * 0.55 - m) / s, 0.0)

        raw = at(4)
        valid = (raw > 0).float()
        valid[..., :7, :] = 0
        valid[..., -7:, :] = 0
        valid[..., :, :24] = 0
        valid[..., :, 116:] = 0
        return at(0) / 30, at(1) / 128, at(2), kelvin(at(3)), kelvin(raw), valid


def trace(wind: Tensor, age: Tensor) -> Tensor:
    """Midpoint back-trajectory at every hour, with gradients through the history."""
    if wind.shape[1:] != (19, 2, steer.NY, steer.NX):
        raise ValueError("Invalid training wind")
    b = len(wind)
    # Convert 12 km cells per hour to 24 km cells and center in time.
    v = ((wind[:, 1:] + wind[:, :-1]) * 0.25).flatten(0, 1)
    steps = -sample(v, -v * 0.5, (0, 0)).reshape(b, 18, 2, steer.NY, steer.NX)
    path = -wind[:, 0] * age[:, None, None, None] * 0.5
    paths = []
    for i in range(18):
        local = steps[:, i]
        path = local + sample(path, local, (0, 0))
        if (i + 1) % 3 == 0:
            paths.append(path)
    z = torch.stack(paths, 1).flatten(0, 1)
    z = 2 * F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False)
    return z[:, :, pf.IND[0], pf.IND[1]]


def radiance(src: Tensor, offset: Tensor) -> Tensor:
    repeated = src[:, None].expand(-1, 6, -1, -1, -1).flatten(0, 1)
    return sample(repeated, offset).reshape(len(src), 6, 2, *pf.SIZE)


def result(model: steer.Velocity, batch: tuple) -> tuple:
    x, wind, age, src, _, _ = batch
    dv, change = model(x)
    offsets = trace(wind + dv, age)
    moved = radiance(src, offsets)
    extra = F.interpolate(
        change.flatten(0, 1), scale_factor=2, mode="bilinear", align_corners=False
    )
    return moved, moved + extra.reshape_as(moved), dv, change, offsets


def distortion(offset: Tensor) -> Tensor:
    """Discourage carrying an unresolved filament across many output cells.

    The determinant of the departure map measures change of area. The
    squared Frobenius norm divided by this determinant equals r + 1/r
    for a positive map with principal length ratio r. Penalize severe
    anisotropy and near-folding while leaving rigid rotation, translation
    and ordinary deformation unconstrained. Ignore the external halo.
    """
    if offset.ndim != 4 or offset.shape[1] != 2 or min(offset.shape[-2:]) < 22:
        raise ValueError("Incomplete departure map")
    a = offset[:, :, 8:-8, 8:-8]
    du, dv = (0.5 * (a[:, :, 1:-1, 2:] - a[:, :, 1:-1, :-2])).unbind(1)
    eu, ev = (0.5 * (a[:, :, 2:, 1:-1] - a[:, :, :-2, 1:-1])).unbind(1)
    xx, yy = 1 + du, 1 + ev
    det = xx * yy - dv * eu
    norm = xx.square() + dv.square() + eu.square() + yy.square()
    log_excess = torch.log((norm / (4.25 * det.clamp_min(0.15))).clamp_min(1.0))
    return log_excess.square().mean() + 4 * F.relu(0.25 - det).square().mean()


def loss(model: steer.Velocity, batch: tuple, penalty: float = 0.0) -> Tensor:
    target, valid = batch[-2:]
    moved, forecast, dv, change, offsets = result(model, batch)

    def err(y: Tensor) -> Tensor:
        return (
            valid * F.smooth_l1_loss(y, target, beta=0.18, reduction="none")
        ).sum() / valid.sum().clamp_min(1)

    # Penalize spatial strain and changes in the velocity correction. Most
    # of the image loss must be reduced by motion before heat is added.
    smooth = dv.diff(dim=-1).square().mean() + dv.diff(dim=-2).square().mean()
    steady = dv.diff(dim=1).square().mean()
    return (
        0.70 * err(moved)
        + 0.30 * err(forecast)
        + 0.003 * dv.square().mean()
        + 0.15 * smooth
        + 0.02 * steady
        + 0.008 * change.square().mean()
        + (penalty * distortion(offsets) if penalty else 0)
    )


@torch.inference_mode()
def evaluate(
    net: steer.Velocity, data: Cases, batch: int, device: str, penalty: float = 0.0
) -> dict:
    net.eval()
    stats = torch.zeros((4, 6, 2), device=device)
    deform = torch.zeros((), device=device)
    for i in range(0, len(data.names), batch):
        b = data.batch(np.arange(i, min(i + batch, len(data.names))), device)
        moved, corrected, _, _, offsets = result(net, b)
        deform += len(moved) * distortion(offsets)
        raw = radiance(b[3], trace(b[1], b[2]))
        truth, valid = b[-2:]
        stats += torch.stack(
            [valid, *[(x - truth).abs() * valid for x in (raw, moved, corrected)]]
        ).sum((1, 4, 5))
    s = stats.cpu().numpy().astype(float)
    scale = np.array([18, 12])
    by_lead = s[1:] / s[0].clip(1) * scale
    avg = s[1:].sum(1) / s[0].sum(0).clip(1) * scale
    strain = float(deform) / len(data.names)
    return {
        "distortion": strain,
        "overall": avg.tolist(),
        "by_lead": by_lead.tolist(),
        "cost": float((0.7 * avg[1] + 0.3 * avg[2]) @ [1.0, 1.5])
        + 36 * penalty * strain,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--device", default="mps")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--omit-water", action="store_true")
    p.add_argument("--distortion", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=3871)
    opt = p.parse_args()
    if not 0 <= opt.distortion <= 1:
        p.error("Choose a distortion weight between zero and one")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(2)
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    dest = opt.root / "work" / opt.name
    dest.mkdir(exist_ok=False, parents=True)
    train = Cases(opt.root / "training", training=True, limit=opt.limit)
    dev = Cases(opt.root / "training", training=False, limit=opt.limit)
    (dest / "split.json").write_text(
        json.dumps({"train": train.names, "dev": dev.names})
    )
    net = steer.Velocity(opt.width, omit_water=opt.omit_water).to(opt.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01)
    n = len(train.names) // opt.batch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, n * opt.epochs, eta_min=0.00006
    )
    history = []
    best, chosen = float("inf"), 0
    start = time.monotonic()
    for ep in range(1, opt.epochs + 1):
        net.train()
        total = 0.0
        for i, ids in enumerate(
            rng.permutation(len(train.names))[: n * opt.batch].reshape(n, -1)
        ):
            b = train.batch(ids, opt.device)
            # Sensor availability at arbitrary issuance hours can be poor.
            b[0][:, :, air.MICROWAVE] *= b[0].new_tensor(
                (rng.random(len(ids)) > 0.35).astype("f")
            )[:, None, None, None, None]
            optimizer.zero_grad(set_to_none=True)
            obj = loss(net, b, opt.distortion)
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += obj.detach()
            if i == 0 and ep == 1:
                LOG.info(
                    "first update %.4f %.1fs",
                    float(obj.detach()),
                    time.monotonic() - start,
                )
        metrics = evaluate(net, dev, opt.batch, opt.device, opt.distortion)
        if not np.isfinite(float(total) + metrics["cost"]):
            raise FloatingPointError("Unstable steering optimization")
        history.append({"epoch": ep, "loss": float(total) / n, **metrics})
        (dest / "epochs.json").write_text(
            json.dumps(history, indent=1, allow_nan=False)
        )
        if metrics["cost"] < best:
            best = metrics["cost"]
            chosen = ep
            tmp = dest / "steer.tmp"
            torch.save(
                {
                    "version": steer.VERSION,
                    "air": air.VERSION,
                    "omit_water": opt.omit_water,
                    "distortion": opt.distortion,
                    "width": opt.width,
                    "model": net.state_dict(),
                    "epoch": ep,
                },
                tmp,
            )
            tmp.replace(dest / "steer.pt")
        LOG.info(
            "epoch %d raw/moved/developed K %s best %d %.1fs",
            ep,
            np.round(np.ravel(metrics["overall"]), 3),
            chosen,
            time.monotonic() - start,
        )
        if ep - chosen >= 5:
            break


if __name__ == "__main__":
    main()
