"""Estimate Pacific spatial calibration on 2025 development launches only.

Small regularized corrections to already trained, observation-only echo heads.
A masked neighborhood objective and point matches target placement. The final
operating thresholds are learned separately at 3 km with nested event masks.
Validate each result using full, paired forecasts on the native grid.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from pipeline.plains import pacific_placement as place
from pipeline.plains.pacific_echo import Settings
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def load(root: Path, name: str, base: Settings) -> tuple:
    rng = np.random.default_rng(38)
    folder = root / "probability" / name
    stamps = sorted(p.stem for p in folder.glob("2025??????.npz"))
    if len(stamps) < 64:
        raise ValueError("Insufficient 2025 calibration starts")
    shape = (len(stamps), 18, 5, 64, 64)
    xs = np.zeros((*shape[:-2], 10, *shape[-2:]), "f2")
    ys = np.empty(shape, "i1")
    tops = np.empty((*shape[:-2], 1, 1), "i1")
    level = np.array([base.at(h) for h in range(1, 19)], dtype="f")
    cut = np.log(level / (1 - level))[:, None, :, None, None]
    for i, stamp in enumerate(stamps):
        with (
            np.load(folder / (stamp + ".npz")) as issued,
            np.load(root / "truth" / (stamp + ".npz")) as radar,
        ):
            if (
                int(issued["issue"]) != issue_hour(stamp)
                or int(radar["issue"]) != issue_hour(stamp)
                or not np.array_equal(issued["start"][1], radar["times"][0])
            ):
                raise ValueError("Wrong calibration clocks")
            p = issued["prob"].astype("f").clip(1e-7, 1 - 1e-7)
            feat = place.features(p, issued["evidence"])
            # Train at a uniformly sampled phase of a 6 km lattice. Extract
            # all features from the native 3 km field before sampling.
            y, x = rng.integers(0, 2, size=2)
            xs[i, :, :, :4] = (np.log(p / (1 - p)) - cut)[..., y::2, x::2]
            xs[i, :, :, 4:] = feat[..., y::2, x::2]
            ys[i] = radar["dbz"][1:, :, y::2, x::2]
            tops[i, :, :, 0, 0] = radar["ceiling"][1:]
        if i % 25 == 0:
            LOG.info("Prepared %d / %d", i + 1, len(stamps))
    return stamps, xs, ys, tops


def loss(
    z: Tensor,
    dbz: Tensor,
    top: Tensor,
    coefficients: Tensor,
    bias: Tensor,
    inv: float,
    gap_gain: float,
) -> Tensor:
    # The placement signal is shared in each pair. The established four
    # event margins provide initialization for the differentiable fit.
    k = z.new_tensor([5, 20, 35, 45])[None, :, None, None]
    y = (dbz >= k).float()
    mask = ((dbz > -100) & ~((top < k) & (dbz >= top))).float()
    offset = F.conv2d(z[:, 4:], coefficients[:, :, None, None]).repeat_interleave(
        2, dim=1
    )
    m = z[:, :4] + offset.clamp(-6, 6) + bias[None, :, None, None]
    prob = torch.sigmoid(m * inv)
    p = prob * mask
    y = y * mask
    axes = (0, 2, 3)
    n = y.sum(axes)
    # No loss from a saturated scan at an unresolved threshold.
    weights = z.new_tensor([0.5, 1.0, 0.6, 0.35]) * n / (n + 10)

    def pool(a: Tensor) -> Tensor:
        return F.avg_pool2d(a, 5, 1, 2)

    count = pool(mask)
    good = mask * (count >= 0.25).float()
    pred = pool(p) / count.clamp_min(0.1)
    truth = pool(y) / count.clamp_min(0.1)

    def score(a: Tensor, b: Tensor, v: Tensor) -> Tensor:
        return ((a - b).square() * v).sum(axes) / ((a.square() + b.square()) * v).sum(
            axes
        ).clamp_min(1)

    # Subtract each site's mean occupancy when measuring band placement.
    def centered(a: Tensor) -> Tensor:
        return a - (a * good).sum((-1, -2), keepdim=True) / good.sum(
            (-1, -2), keepdim=True
        ).clamp_min(1)

    neighborhood = score(pred, truth, good)
    spatial = score(centered(pred), centered(truth), good)
    hit = (p * y).sum(axes)
    overlap = 1 - (2 * hit) / (p.sum(axes) + n).clamp_min(1)
    # Clear pixels inside active rain neighborhoods are especially
    # informative for distinguishing breaks in coverage from a shield.
    gap = (dbz < 5).float() * good * (truth > 0.06).float()
    filled = (gap * p).sum(axes) / gap.sum(axes).clamp_min(1)
    value = neighborhood + 0.42 * spatial + 0.38 * overlap + gap_gain * filled
    return (weights * value).sum() / weights.sum().clamp_min(0.1)


def fit(
    xs: np.ndarray,
    ys: np.ndarray,
    tops: np.ndarray,
    selected: np.ndarray,
    device: str,
    epochs: int,
    batch: int,
    gap_gain: float,
) -> list:
    rng = np.random.default_rng(701)
    use = np.repeat(selected, 90)
    allowed = np.flatnonzero(use & (ys.reshape(-1, 4096) > -100).any(1))
    x = xs.reshape(-1, 10, 64, 64)
    y = ys.reshape(-1, 1, 64, 64)
    ceiling = tops.reshape(-1, 1, 1, 1)
    anchor = torch.tensor(
        [[0.45, 0.0, 0.7, 0.0, 0.0, 0.0], [0.45, 0.0, 0.7, 0.0, 0.0, 0.0]],
        device=device,
    )
    w = anchor.clone().requires_grad_()
    bias = torch.zeros(4, device=device, requires_grad=True)
    opt = torch.optim.Adam([w, bias], lr=0.036)
    for e in range(epochs):
        order = rng.permutation(allowed)
        costs = []
        for j in range(0, len(order), batch):
            idx = order[j : j + batch]
            z, dbz, top = [
                torch.from_numpy(a[idx]).to(device=device, dtype=torch.float32)
                for a in (x, y, ceiling)
            ]
            opt.zero_grad(set_to_none=True)
            value = loss(
                z, dbz, top, w, bias, 1.5 + e * 1.5 / max(epochs - 1, 1), gap_gain
            )
            objective = (
                value
                + 0.008 * (w - anchor).square().sum()
                + 0.002 * bias.square().sum()
            )
            objective.backward()
            torch.nn.utils.clip_grad_norm_([w, bias], 1.0)
            opt.step()
            costs.append(objective.detach())
        mean = float(torch.stack(costs).mean().cpu())
        LOG.info("Epoch %d objective %.5f", e + 1, mean)
    return place.coefficients(w.detach().cpu().numpy()).tolist()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("run")
    p.add_argument("baseline")
    p.add_argument("name")
    p.add_argument("--epochs", default=6, type=int)
    p.add_argument("--batch", type=int, default=160)
    p.add_argument("--device", default="mps")
    p.add_argument("--gap-gain", default=0.15, type=float)
    p.add_argument("--omit-seasons", action="store_true")
    o = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = o.root / "settings" / (o.name + "-weights.json")
    if out.exists():
        raise ValueError("The calibration already exists")
    start = time.monotonic()
    base = Settings.read(o.root / "settings" / (o.baseline + ".json"))
    stamps, x, y, top = load(o.root, o.run, base)
    season = np.array([(int(stamp[4:6]) % 12) // 3 for stamp in stamps])
    votes = []
    for skip in [-1, 0, 1, 2, 3] if o.omit_seasons else [-1]:
        w = fit(x, y, top, season != skip, o.device, o.epochs, o.batch, o.gap_gain)
        votes.append(w)
        LOG.info("Omit %d, weights %s", skip, np.array(w).round(3))
    selected = np.median(votes, axis=0)
    out.write_text(
        json.dumps(
            {
                "version": place.VERSION,
                "stamps": stamps,
                "run": o.run,
                "baseline": o.baseline,
                "votes": votes,
                "weights": selected.tolist(),
                "epochs": o.epochs,
                "gap_gain": o.gap_gain,
            },
            indent=2,
            allow_nan=False,
        )
    )
    LOG.info("Complete %d starts in %.1fs", len(stamps), time.monotonic() - start)


if __name__ == "__main__":
    main()
