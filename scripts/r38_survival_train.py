"""Fit a compact radar transition model on 2021–23 and choose epoch on 2024.

Use observed 3 km counts in each globally aligned 12 km tile. The previous
observation defines the outcome class and never enters model input.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.pacific_survival import VERSION, Survival, predictors

LOG = logging.getLogger(__name__)
YEARS = (2021, 2022, 2023)
SOURCE = "485c19e279f931f126c108f77b98a8e96fa2a7d1863e55703444ca145163cdf7"


def assemble(root: Path, subset: Path) -> None:
    from pipeline.plains.pacific_refl import ocean_grid
    from scripts.r38_windows import OBS, indices, issue_hour

    rows, cols = (v[OBS] for v in indices())
    water = ocean_grid()[rows, cols] > 0
    subset.mkdir(exist_ok=True, parents=True)
    ready = 0
    for f in sorted((root / "confidence/train").glob("??????????.npz")):
        t = issue_hour(f.stem)
        if int(f.stem[:4]) not in (*YEARS, 2024):
            raise ValueError("Unexpected year in training")
        target = subset / f.name
        if target.exists():
            continue
        with np.load(f) as a, np.load(root / "truth" / f.name) as b:
            if (
                int(a["issue"]) != t
                or int(b["issue"]) != t
                or str(a["base"]) != SOURCE
                or str(a["version"]) != "pacific-confidence-1"
                or not np.array_equal(a["t0"][1], b["times"][0])
            ):
                raise ValueError(f"Bad launch input {f}")
            starts = b["times"]
            lag = (t + np.arange(19))[:, None] * 3600 - starts
            if np.any((starts > 0) & ((lag < 0) | (lag > 1200))):
                raise ValueError("Wrong radar clock")
            z = b["dbz"]
            valid = (z > -100) & (starts[..., None, None] > 0) & water
            current = z[1:]
            previous = z[:-1]
            # A gap in either observed scan is never a clearing event.
            good = valid[1:] & valid[:-1]
            cls = np.where(
                current < 5,
                (previous >= 20) * 1,
                np.where(current < 20, 2, 3 + (previous >= 20)),
            )
            cells = a["cells"]
            coded = cells[0] * 1000 + cells[1]
            ids = (rows[water] // 4) * 1000 + cols[water] // 4
            loc = np.searchsorted(coded, ids)
            if not np.array_equal(coded[loc], ids):
                raise ValueError("Missing native block")
            mask = good[:, water]
            index = loc[None, :] + np.arange(18)[:, None] * len(coded)
            hist = np.bincount(
                (5 * index + cls[:, water])[mask], minlength=len(coded) * 18 * 5
            ).reshape(18, len(coded), 5)
            if hist.max() > 255:
                raise ValueError("Invalid sample count")
            # Sampling is independent of the observed category, including dry days.
            rng = np.random.default_rng(t)
            use = (hist.sum(2) > 0) & (rng.random(hist.shape[:2]) < 0.34)
            x = predictors(a["features"])[use]
            y = hist[use].astype("u1")
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, x=x, y=y, issue=t, base=SOURCE)
            tmp.replace(target)
            ready += 1
            if ready % 25 == 0:
                LOG.info("%d packed through %s", ready, f.stem)
    LOG.info("Packed %d new, %d total", ready, len(list(subset.glob("??????????.npz"))))


def read(data: Path, years: tuple[int, ...]) -> tuple:
    xs = []
    ys = []
    manifest = {}
    for f in sorted(data.glob("??????????.npz")):
        if int(f.stem[:4]) not in years:
            continue
        with np.load(f) as a:
            if str(a["base"]) != SOURCE:
                raise ValueError("Incompatible predictor")
            xs.append(a["x"])
            ys.append(a["y"])
        manifest[f.stem] = hashlib.sha256(f.read_bytes()).hexdigest()
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    LOG.info(
        "Years %s launches %d samples %d counts %s", years, len(xs), len(x), y.sum(0)
    )
    return torch.from_numpy(x), torch.from_numpy(y.astype("f")), manifest


def train(data: Path, path: Path, epochs: int, device: str, seed: int) -> None:
    torch.manual_seed(seed)
    x, y, training = read(data, YEARS)
    u, v, validation = read(data, (2024,))
    if not y.sum(0).min() or not v.sum(0).min():
        raise ValueError("Insufficient transitions")
    model = Survival()
    var, mu = torch.var_mean(x[::16].float(), 0)
    model.center.copy_(mu)
    model.scale.copy_(var.clamp_min(36).rsqrt())
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.03)
    best = float("inf")
    start = time.monotonic()
    path.parent.mkdir(parents=True, exist_ok=True)
    x, y, u, v = (a.to(device) for a in (x, y, u, v))
    fraction = y.sum(0) / y.sum()
    baseline = -((v.sum(0) / v.sum()) * fraction.log()).sum().item()
    LOG.info("Stationary cross entropy %.6f", baseline)
    for epoch in range(1, epochs + 1):
        model.train()
        for ix in torch.randperm(len(x)).split(8192):
            idx = ix.to(device)
            w = y[idx]
            loss = -(w * model(x[idx]).log_softmax(-1)).sum() / w.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            pred = torch.cat([model(batch).log_softmax(-1) for batch in u.split(16384)])
            score = (-(v * pred).sum() / v.sum()).item()
            wet = pred.exp()[:, 3:].sum(1)
            w = v.sum(1)
            target = v[:, 3:].sum(1) / w
            brier = (((wet - target).square() * w).sum() / w.sum()).item()
            LOG.info(
                "epoch %d CE %.7f wet MSE %.7f %.1fs",
                epoch,
                score,
                brier,
                time.monotonic() - start,
            )
        if score < best:
            best = score
            record = {
                "model": {k: t.cpu() for k, t in model.state_dict().items()},
                "years": list(YEARS),
                "version": VERSION,
                "seed": seed,
                "epoch": epoch,
                "ce": score,
                "mse": brier,
                "base": SOURCE,
                "training": training,
                "validation": validation,
            }
            tmp = path.with_suffix(".tmp.pt")
            torch.save(record, tmp)
            tmp.replace(path)
    LOG.info("Best %.7f, baseline %.7f", best, baseline)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pack", action="store_true")
    p.add_argument("--fit", type=Path)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--seed", type=int, default=380117)
    opt = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(2)
    dest = opt.root / "confidence/samples"
    if opt.pack:
        assemble(opt.root, dest)
    if opt.fit:
        train(dest, opt.fit, opt.epochs, opt.device, opt.seed)
