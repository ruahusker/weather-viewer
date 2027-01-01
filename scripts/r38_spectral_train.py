"""Fit an instantaneous, observation-to-observation Pacific texture model.

Supervise only on contemporaneous pairs of GOES C13 and C10 with coastal
NEXRAD composite reflectivity. Labels at +3,6,..18 in the cloud archive are
independent training observations at those times. They do not enter the
forecast of the original launch. Split by origin, never random pixels.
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

from pipeline.plains import pacific_imagery as geo
from pipeline.plains import pacific_spectrum as ps
from scripts.r38_ir_targets import AREA, LEADS
from scripts.r38_train import supervision
from scripts.r38_windows import OBS, indices, issue_hour

LOG = logging.getLogger(__name__)


class Pairs:
    def __init__(
        self, root: Path, years: tuple[int, ...], *, storms: bool = False
    ) -> None:
        if not set(years) <= set(range(2021, 2026)):
            raise ValueError("Reserved dates")
        if storms and 2025 in years:
            raise ValueError("Extra training sample is excluded from validation")
        self.stamps = []
        features = []
        labels = []
        levels = []
        rr, cc = indices()
        r, c = rr[OBS] - geo.NORTH, cc[OBS] - geo.WEST
        roots = [root, root / "storms"] if storms else [root]
        for y in years:
            for path in sorted(
                p
                for location in roots
                for p in (location / "truth").glob(f"{y}??????.npz")
            ):
                launch = path.parent.parent / "archive/goes" / path.name
                if not launch.is_file():
                    continue
                with np.load(path) as radar:
                    hours = radar["times"]
                    dbz = radar["dbz"]
                    ceiling = radar["ceiling"]
                issue = issue_hour(path.stem)
                with np.load(launch) as g:
                    if int(g["hours"]) != issue:
                        raise ValueError("Wrong start")
                    ir = g["data"][:2, r, c].transpose(1, 0, 2, 3)
                    end = float(g["clocks"][0, 0])

                def accept(
                    h: int,
                    x: np.ndarray,
                    clock: float,
                    *,
                    issue: int = issue,
                    hours: np.ndarray = hours,
                    dbz: np.ndarray = dbz,
                    ceiling: np.ndarray = ceiling,
                    stamp: str = path.stem,
                ) -> None:
                    if not clock:
                        return
                    if clock > (issue + h) * 3600:
                        raise ValueError("Unexpected scan clock")
                    ok = (
                        (np.abs(hours[h] - clock) <= 900)
                        & ((dbz[h] > -100).sum((1, 2)) > 512)
                        & ((x > 0).mean((1, 2, 3)) > 0.97)
                    )
                    if not ok.any():
                        return
                    features.append(x[ok])
                    labels.append(dbz[h][ok])
                    levels.append(ceiling[h][ok])
                    self.stamps.append((stamp, h))

                accept(0, ir, end)
                more = path.parent.parent / "targets/infrared" / path.name
                if more.is_file():
                    with np.load(more) as g:
                        if int(g["issue"]) != issue or not np.array_equal(
                            g["leads"], LEADS
                        ):
                            raise ValueError("Wrong observation group")
                        a = g["data"]
                        times = g["ends"]
                    for k, h in enumerate(LEADS):
                        x = a[k][:, r - AREA[0].start, c - AREA[1].start].transpose(
                            1, 0, 2, 3
                        )
                        accept(h, x, times[k, 0])
        if not labels:
            raise ValueError("No training data")
        self.x = np.concatenate(features)
        self.y = np.concatenate(labels)
        self.ceil = np.concatenate(levels)
        self.n = len(self.x)
        LOG.info("years %s frames %d sites %d", years, len(self.stamps), self.n)

    def batch(self, ids: np.ndarray, device: str) -> tuple:
        x = torch.from_numpy(self.x[ids]).to(device)
        y = torch.from_numpy(self.y[ids, None]).to(device).float()
        c = torch.from_numpy(self.ceil[ids, None, None, None]).to(device).float()
        # Exclude the perimeter where the training window lacks context.
        y[:, :, :6] = -128
        y[:, :, -6:] = -128
        y[:, :, :, :6] = -128
        y[:, :, :, -6:] = -128
        # Standard contiguous storage avoids an M1 Metal stride error in
        # backward through dilated convolutions in both matched trials.
        return ps.normalize(x).contiguous(), y, c


class SignaturePairs(Pairs):
    """Matched four-channel scans, independent of a forecast and its lead."""

    def __init__(self, root: Path, years: tuple[int, ...]) -> None:
        if not years or not set(years) <= set(range(2021, 2026)):
            raise ValueError("Reserved dates")
        self.stamps = []
        features = []
        labels = []
        ceiling = []
        for year in years:
            for path in sorted((root / "targets/paired").glob(f"{year}??????.npz")):
                truth = root / "truth" / path.name
                if not truth.is_file():
                    continue
                issue = issue_hour(path.stem)
                with np.load(truth) as r, np.load(path) as a:
                    if (
                        int(a["issue"]) != issue
                        or int(r["issue"]) != issue
                        or not np.array_equal(a["leads"], LEADS)
                    ):
                        raise ValueError("Training pair mismatch")
                    times = r["times"]
                    dbz = r["dbz"]
                    top = r["ceiling"]
                    pairs = [(0, a["launch"], a["at"])]
                    extra = root / "targets/extra" / path.name
                    if extra.exists():
                        with np.load(extra) as f:
                            if int(f["issue"]) != issue or not np.array_equal(
                                f["leads"], LEADS
                            ):
                                raise ValueError("Misaligned additional scans")
                            full = np.concatenate([a["data"], f["extra"]], 2)
                            clocks = np.concatenate([a["clocks"], f["clocks"]], 1)
                            pairs.extend(zip(LEADS, full, clocks, strict=True))
                for h, x, when in pairs:
                    end = when[:, 0]
                    if (end == 0).any():
                        continue
                    cutoff = (issue + h) * 3600
                    if np.any(
                        (when[:, 1] < end)
                        | (when[:, 1] > cutoff)
                        | (end < cutoff - 720)
                    ):
                        raise ValueError("Outside observation clocks")
                    if np.ptp(end) > 120:
                        continue
                    valid = (
                        (np.max(np.abs(times[h, :, None] - end[None]), 1) <= 900)
                        & ((x > 0).mean((1, 2, 3)) > 0.97)
                        & ((dbz[h] > -100).sum((1, 2)) > 512)
                    )
                    if not valid.any():
                        continue
                    features.append(x[valid])
                    labels.append(dbz[h][valid])
                    ceiling.append(top[h][valid])
                    self.stamps.append((path.stem, h))
        self.x = np.concatenate(features)
        self.y = np.concatenate(labels)
        self.ceil = np.concatenate(ceiling)
        self.n = len(self.x)
        LOG.info(
            "years %s four-channel frames %d sites %d", years, len(self.stamps), self.n
        )


def gradient_target(y: Tensor) -> Tensor:
    mask = (y > -100).float()
    z = y.clamp(0, 50)
    n = F.avg_pool2d(mask, 21, 1, 10)
    mean = F.avg_pool2d(z, 21, 1, 10) / n.clamp_min(0.05)
    return ((z - mean) / 15).tanh()


def loss_fn(raw: Tensor, y: Tensor, c: Tensor) -> Tensor:
    t, v = supervision(y, c)
    w = raw.new_tensor(ps.WEIGHT)[None, :, None, None]
    bce = F.binary_cross_entropy_with_logits(raw[:, :3], t, reduction="none")
    cls = (bce * (1 + (w - 1) * t) * v).sum() / v.sum().clamp_min(1.0)
    contrast = gradient_target(y)
    wt = (1 + contrast.abs() * 3) * v[:, :1]
    reg = (wt * (raw[:, 3:4].tanh() - contrast).square()).sum() / wt.sum().clamp_min(
        100.0
    )
    return cls + 0.65 * reg


@torch.inference_mode()
def validate(net: ps.Spectral, data: Pairs, device: str, batch: int) -> dict:
    net.eval()
    counts = torch.zeros(15, device=device)
    for i in range(0, data.n, batch):
        x, y, c = data.batch(np.arange(i, min(data.n, i + batch)), device)
        scores = net.forecast(x)
        t, v = supervision(y, c)
        dims = (0, 2, 3)
        g = gradient_target(y)
        m = v[:, :1]
        p = scores[:, 3:4]
        counts += torch.cat(
            [
                ((scores[:, :3] - t).square() * v).sum(dims),
                (t * v).sum(dims),
                v.sum(dims),
                *[(m * k).sum(dims) for k in (g, p, g * g, p * p, p * g, m)],
            ]
        )
    z = counts.cpu().numpy().astype(float)
    brier = z[:3] / z[6:9].clip(1)
    floor = z[3:6] / z[6:9].clip(1)
    relative = brier / (floor * (1 - floor)).clip(0.0005)
    a, b, c, d, e = z[9:14] / z[-1]
    corr = float((e - a * b) / np.sqrt(max((c - a * a) * (d - b * b), 1.0e-9)))
    return {
        "relative": relative.tolist(),
        "correlation": corr,
        "score": float(np.average(relative, weights=[0.35, 0.5, 0.15]) - 0.10 * corr),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--device", default="mps")
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--storms", action="store_true")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--multiband", action="store_true")
    inputs.add_argument(
        "--matched-pair",
        action="store_true",
        help="Use only C13/C10 on the identical four-channel sample",
    )
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(2)
    torch.manual_seed(3805)
    rng = np.random.default_rng(3805)
    dest = opt.root / "work" / opt.name
    dest.mkdir(parents=True, exist_ok=False)
    if opt.multiband or opt.matched_pair:
        train = SignaturePairs(opt.root, (2021, 2022, 2023, 2024))
        dev = SignaturePairs(opt.root, (2025,))
        if opt.matched_pair:
            train.x = train.x[:, :2].copy()
            dev.x = dev.x[:, :2].copy()
    else:
        train = Pairs(opt.root, (2021, 2022, 2023, 2024), storms=opt.storms)
        dev = Pairs(opt.root, (2025,))
    (dest / "split.json").write_text(
        json.dumps({"train": train.stamps, "dev": dev.stamps}, indent=2)
    )
    net = ps.Spectral(multiband=opt.multiband).to(opt.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.01)
    steps = train.n // opt.batch
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps * opt.epochs, eta_min=0.00005
    )
    best = float("inf")
    elapsed = time.monotonic()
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
            schedule.step()
            total += loss.detach()
        metric = validate(net, dev, opt.device, opt.batch)
        score = metric["score"]
        val = float(total) / steps
        if not np.isfinite(val + score):
            raise FloatingPointError("Invalid spectral epoch")
        if score < best:
            best = score
            selected = epoch
            tmp = dest / "saving.pt"
            torch.save(
                {
                    "model": {k: v.cpu() for k, v in net.state_dict().items()},
                    "version": ps.VERSION,
                    "multiband": opt.multiband,
                    "epoch": epoch,
                    "score": score,
                },
                tmp,
            )
            tmp.replace(dest / "spectral.pt")
        history.append(
            {
                "epoch": epoch,
                "loss": val,
                **metric,
                "selected": selected,
                "seconds": time.monotonic() - elapsed,
            }
        )
        (dest / "epochs.json").write_text(json.dumps(history, indent=2))
        LOG.info(
            "epoch %d %.4f relative %s contrast %.4f best %d %.1fs",
            epoch,
            val,
            np.round(metric["relative"], 3),
            metric["correlation"],
            selected,
            time.monotonic() - elapsed,
        )
        if epoch - selected >= 5:
            break


if __name__ == "__main__":
    main()
