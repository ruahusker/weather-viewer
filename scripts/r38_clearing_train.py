"""Jointly estimate Pacific cloud changes and radar-observed area fractions.

Each forecast uses a single issue. Satellite targets span the whole coastal
corridor. Radar supervision is sparse and ocean-only. Unknown cells and
saturated category codes are excluded separately for each intensity.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from pipeline.plains import pacific_airmass as air
from pipeline.plains import pacific_clearing as cl
from pipeline.plains import pacific_decoder as dec
from pipeline.plains import pacific_front as pf
from pipeline.plains import pacific_imagery as geo
from scripts.r38_windows import OBS, indices, issue_hour

LOG = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def on_grid() -> tuple:
    """Map radar pixels to the same 24 km cell centers as the thermal pairs."""
    r, c = indices()
    y = (r[OBS] - geo.NORTH - 4 * pf.FIRST[0]) // 8
    x = (c[OBS] - geo.WEST - 4 * pf.FIRST[1]) // 8
    h, w = cl.SHAPE
    valid = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    return valid, y[valid] * w + x[valid]


def rain(truth: Path, stamp: str) -> np.ndarray:
    """Return positive and eligible counts. No availability predictor is created."""
    out = np.zeros((len(pf.LEADS), 12, *cl.SHAPE), np.uint8)
    if not truth.is_file():
        return out
    if int(stamp[:4]) > 2025:
        raise ValueError("Reserved sample")
    use, pos = on_grid()
    with np.load(truth) as f:
        if int(f["issue"]) != issue_hour(stamp):
            raise ValueError("Unmatched radar")
        y = f["dbz"][list(pf.LEADS)]
        ceil = f["ceiling"][list(pf.LEADS), :, None, None]

    def count(mask: np.ndarray) -> np.ndarray:
        n = int(np.prod(cl.SHAPE))
        return np.stack(
            [np.bincount(pos[a], minlength=n).reshape(cl.SHAPE) for a in mask[:, use]]
        ).clip(0, 255)

    for i, k in enumerate(dec.LEVELS):
        ok = (y > -100) & ~((ceil < k) & (y >= ceil))
        out[:, i] = count(ok & (y >= k))
        out[:, i + 4] = count(ok if i == 0 else ok & (y >= dec.LEVELS[i - 1]))
        out[:, i + 8] = count(ok)
    return out


class Examples:
    def __init__(
        self,
        root: Path,
        years: tuple[int, ...],
        *,
        training: bool,
        water: bool = False,
        omit_water: bool = False,
    ) -> None:
        if not years or not set(years) <= set(range(2021, 2025 if training else 2026)):
            raise ValueError("Year outside training split")
        self.keys = []
        self.water = water
        self.omit_water = omit_water
        predictors = []
        infrared = []
        echoes = []
        # The water packets for both sampling arms share a flat directory
        # on the M1. Their historical GOES targets remain in separate folders.
        folder = "water" if water else "tendency"
        for r in [root, root / "storms"] if training and not water else [root]:
            for year in years:
                for path in sorted((r / "training" / folder).glob(f"{year}??????.npz")):
                    stamp = path.stem
                    issue = issue_hour(stamp)
                    target = r / "training/front" / path.name
                    if water and training and not target.exists():
                        target = r / "training/front-storms" / path.name
                    if not target.is_file() and water:
                        LOG.info("Skipping incomplete thermal pair %s", stamp)
                        continue
                    with (
                        np.load(path) as a,
                        np.load(target) as b,
                    ):
                        if (
                            int(a["issue"]) != issue
                            or int(b["issue"]) != issue
                            or str(a["version"])
                            != (air.VERSION if water else cl.VERSION)
                            or str(b["version"]) != pf.VERSION
                            or not np.array_equal(a["leads"], pf.LEADS)
                            or not np.array_equal(b["leads"], pf.LEADS)
                        ):
                            raise ValueError("Mismatched thermal targets")
                        x = a["x"] if water else np.concatenate([b["x"], a["x"]], 1)
                        if water and x.shape != (6, air.CHANNELS, *cl.SHAPE):
                            raise ValueError("Inconsistent water channels")
                        y = pf.down(b["y"], 2)
                    label = rain(r / "truth" / path.name, stamp)
                    self.keys.extend((stamp, h) for h in pf.LEADS)
                    predictors.append(x)
                    infrared.append(y)
                    echoes.append(label)
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("Duplicate sample")
        self.x = np.concatenate(predictors)
        self.y = np.concatenate(infrared)
        self.echo = np.concatenate(echoes)
        self.n = len(self.keys)
        LOG.info(
            "%s %d scenes with %d radar targets",
            years,
            self.n,
            int((self.echo[:, 8] > 0).sum()),
        )

    def batch(self, ids: np.ndarray, device: str) -> tuple:
        def t(a: np.ndarray) -> Tensor:
            return torch.from_numpy(a[ids]).to(device).float()

        x = t(self.x) / 30
        if self.omit_water:
            x[:, air.MOIST] = 0
        raw = t(self.y)
        mask = (raw > 0).float()
        mask[:, :, :4] = 0
        mask[:, :, -4:] = 0
        mask[:, :, :, :12] = 0
        mask[:, :, :, 58:] = 0
        y = (
            190 + (raw - 1) * 0.55 - x.new_tensor([273.0, 253.0])[None, :, None, None]
        ) / x.new_tensor([18.0, 12.0])[None, :, None, None]
        # Read the change on the moving path for the circulation experiment.
        baseline = x[:, :1] if self.water else x[:, 10:11]
        delta = (y[:, :1] - baseline) * 18
        turn = torch.cat([delta > 8, delta < -8], 1).float()
        return x, y, mask, turn, t(self.echo)


def objective(
    raw: Tensor, y: Tensor, mask: Tensor, turn: Tensor, echo: Tensor
) -> Tensor:
    den = mask.sum().clamp_min(1)
    thermal = (
        mask * F.smooth_l1_loss(raw[:, :2], y, beta=0.3, reduction="none")
    ).sum() / den
    turn_loss = (
        mask[:, :1]
        * F.binary_cross_entropy_with_logits(raw[:, 2:4], turn, reduction="none")
    ).sum() / den
    pos, condition, valid = echo.chunk(3, 1)
    z = raw[:, 4:]
    weight = z.new_tensor(cl.WEIGHTS)[None, :, None, None]
    bce = F.softplus(-z) * weight * pos + F.softplus(z) * (condition - pos)
    dims = (0, 2, 3)
    categorical = bce.sum(dims) / condition.sum(dims).clamp_min(512)
    # A fractional error within the observed part of a cell. Missing radar
    # must leave this gradient exactly zero.
    frac = pos / valid.clamp_min(1)
    mse = ((cl.fractions(raw) - frac).square() * valid).sum(dims) / valid.sum(
        dims
    ).clamp_min(1)
    rain_loss = (categorical * z.new_tensor([0.55, 0.30, 0.12, 0.03])).sum()
    area_loss = (mse * z.new_tensor([1.0, 2.5, 6.0, 8.0])).sum()
    return thermal + 0.32 * turn_loss + rain_loss + area_loss


@torch.inference_mode()
def evaluate(net: cl.ClearingNet, cases: Examples, batch: int, device: str) -> dict:
    net.eval()
    scores = torch.zeros((len(pf.LEADS), 20), device=device)
    for i in range(0, cases.n, batch):
        ids = np.arange(i, min(i + batch, cases.n))
        x, y, m, t, obs = cases.batch(ids, device)
        raw = net(x)
        pos, _, v = obs.chunk(3, 1)
        a = torch.cat(
            [
                (m * (x[:, :2] - y).abs()),
                (m * (raw[:, :2] - y).abs()),
                m,
                m[:, :1] * (raw[:, 2:4].sigmoid() - t).square(),
                (cl.fractions(raw) - pos / v.clamp_min(1)).square() * v,
                pos,
                v,
            ],
            1,
        ).sum((2, 3))
        take = torch.from_numpy(np.eye(6, dtype="f")[ids % 6]).to(device)
        scores += take.T @ a
    q = scores.cpu().numpy().astype(float)

    def table(x: np.ndarray) -> dict:
        scale = np.array([18, 12]) / x[4:6].clip(1)
        freq = x[12:16] / x[16:20].clip(1)
        brier = x[8:12] / x[16:20].clip(1)
        return {
            "advected": (x[:2] * scale).tolist(),
            "estimated": (x[2:4] * scale).tolist(),
            "turn": (x[6:8] / x[4].clip(1)).tolist(),
            "fraction_mse": brier.tolist(),
            "rate": freq.tolist(),
        }

    avg = table(q.sum(0))
    key = (
        sum(avg["estimated"]) / 20
        + sum(avg["turn"]) * 0.55
        + np.dot(avg["fraction_mse"], [4, 10, 28, 40])
    )
    return {"score": float(key), "overall": avg, "leads": [table(z) for z in q]}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--device", default="mps")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--width", type=int, default=24)
    p.add_argument("--seed", type=int, default=3861)
    p.add_argument("--water", action="store_true")
    p.add_argument("--omit-water", action="store_true")
    p.add_argument("--microwave-drop", type=float, default=0.0)
    opt = p.parse_args()
    if not 0 <= opt.microwave_drop <= 1 or (
        (opt.microwave_drop or opt.omit_water) and not opt.water
    ):
        p.error("Use --water and a valid sensor dropout fraction")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(2)
    torch.manual_seed(opt.seed)
    rng = np.random.default_rng(opt.seed)
    dest = opt.root / "work" / opt.name
    dest.mkdir(exist_ok=False, parents=True)
    flags = {"water": opt.water, "omit_water": opt.omit_water}
    train = Examples(opt.root, (2021, 2022, 2023, 2024), training=True, **flags)
    dev = Examples(opt.root, (2025,), training=False, **flags)
    (dest / "split.json").write_text(json.dumps({"train": train.keys, "dev": dev.keys}))
    channels = air.CHANNELS if opt.water else pf.INPUTS + cl.EXTRA
    net = cl.ClearingNet(opt.width, channels=channels).to(opt.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.009)
    steps = train.n // opt.batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, opt.epochs * steps, eta_min=0.00005
    )
    history = []
    best = float("inf")
    chosen = 0
    start = time.monotonic()
    for ep in range(1, opt.epochs + 1):
        net.train()
        ids = rng.permutation(train.n)
        total = 0.0
        for k in range(steps):
            x, *target = train.batch(
                ids[k * opt.batch : (k + 1) * opt.batch], opt.device
            )
            if opt.microwave_drop:
                keep = rng.random(len(x)) >= opt.microwave_drop
                x[:, air.MICROWAVE] *= x.new_tensor(keep.astype("f"))[
                    :, None, None, None
                ]
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net(x), *target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            sched.step()
            total += loss.detach()
        value = float(total) / steps
        metrics = evaluate(net, dev, opt.batch, opt.device)
        if not np.isfinite(value + metrics["score"]):
            raise FloatingPointError("Invalid clearing forecast")
        history.append({"epoch": ep, "loss": value, **metrics})
        (dest / "epochs.json").write_text(
            json.dumps(history, indent=1, allow_nan=False)
        )
        if metrics["score"] < best:
            best = metrics["score"]
            chosen = ep
            tmp = dest / "model.tmp"
            torch.save(
                {
                    "version": air.VERSION if opt.water else cl.VERSION,
                    "front": pf.VERSION,
                    "omit_water": opt.omit_water,
                    "microwave_drop": opt.microwave_drop,
                    "width": opt.width,
                    "model": net.state_dict(),
                    "epoch": ep,
                },
                tmp,
            )
            tmp.replace(dest / "clearing.pt")
        a = metrics["overall"]
        LOG.info(
            "epoch %d %.4f thermal %s fraction %s score %.5f best %d %.1fs",
            ep,
            value,
            np.round(a["estimated"], 2),
            np.round(a["fraction_mse"], 6),
            metrics["score"],
            chosen,
            time.monotonic() - start,
        )
        if ep - chosen >= 6:
            break


if __name__ == "__main__":
    main()
