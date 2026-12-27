"""Out-of-period log-score training for 5 and 20 dBZ radar transitions."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from scripts.fart_moisture import echo_fit, echo_response, storm_fit
from scripts.fart_moisture import echo_joint as eq
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive

LOG = logging.getLogger(__name__)
SEED = 272504


def identity() -> dict[str, str]:
    return {
        p.name: sha(p)
        for p in (
            Path(__file__),
            *(Path(m.__file__) for m in (echo_fit, eq, echo_response, storm_fit)),
        )
    }


def data(source: Path, group: str) -> tuple[np.ndarray, ...]:
    d = echo_fit.Dataset(source)
    x, counts, valid, pairs = [], [], [], []
    for i in range(0, len(d.valid), 100):
        span = slice(i, i + 100)
        obs = eq.targets(d.arrays["labels"][span])
        mask = d.arrays["mask"][span, 1, 2:-2, 2:-2].astype(bool)
        # Match the common support used by the earlier logistic experiments.
        sel = mask & (obs[..., 0, :].sum(-1) >= 20)
        row = d.arrays["coarse"][span, 1, 2:-2, 2:-2][sel]
        x.append(eq.features(row, group))
        counts.append(obs[sel])
        ind = np.nonzero(sel)[0] + i
        valid.append(d.valid[ind])
        pairs.append(ind)
    return tuple(np.concatenate(parts) for parts in (x, counts, valid, pairs))


def scores(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    if (
        y.shape != p.shape
        or p.shape[1:] != (2, 4)
        or not np.isfinite(p).all()
        or p.min() < -1e-6
    ):
        raise ValueError("Bad transition table")
    p = p.astype("d")
    a, b, c, d = np.moveaxis(y.astype("d"), -1, 0)
    occur = p[..., 1] + p[..., 3]
    onset = p[..., 1] / (p[..., 0] + p[..., 1]).clip(1e-9)
    keep = p[..., 3] / (p[..., 2] + p[..., 3]).clip(1e-9)
    return np.stack(
        [
            a + b + c + d,
            b + d,
            (a + b + c + d) * occur,
            (a + c) * occur**2 + (b + d) * (1 - occur) ** 2,
            a + b,
            a * onset**2 + b * (1 - onset) ** 2,
            c + d,
            c * keep**2 + d * (1 - keep) ** 2,
            -(y * np.log(p.clip(1e-8))).sum(-1),
        ],
        -1,
    )


def batch_score(
    out: np.ndarray, target: np.ndarray, estimate: np.ndarray, index: np.ndarray
) -> None:
    q = scores(target, estimate)
    for k in range(2):
        for j in range(q.shape[-1]):
            out[:, k, j] = np.bincount(index, weights=q[:, k, j], minlength=len(out))


def fit(
    source: Path,
    dest: Path,
    group: str,
    hidden: int,
    epochs: int,
    batch: int,
    device: str,
) -> None:
    if dest.exists() or not 1 <= epochs <= 60 or not 128 <= batch <= 65536:
        raise ValueError("Require a new destination and valid training schedule")
    t = time.monotonic()
    x, y, valid, idx = data(source, group)
    if (
        len(x) != 1766904
        or not np.array_equal(np.unique(idx), np.arange(6576))
        or not np.isfinite(x).all()
        or not np.all(y.sum(2)[:, 0] == y.sum(2)[:, 1])
    ):
        raise ValueError(f"Unexpected set of {len(x)} matched cells")
    LOG.info("%d cells, %d pairs %.1fs", len(x), idx.max() + 1, time.monotonic() - t)
    meta = {
        "inputs": echo_fit.RECEIPT,
        "code": identity(),
        "group": group,
        "hidden": hidden,
        "epochs": epochs,
        "batch": batch,
        "seed": SEED,
        "device": device,
        "times": {},
    }
    weights = {}
    output = np.empty_like(y, dtype="f")
    baseline = np.empty_like(output)
    used = np.zeros(len(x), bool)
    X = torch.from_numpy(x).to(device)
    Y = torch.from_numpy(y).to(device, dtype=torch.float32)
    for fold in [*range(storm_fit.K), -1]:
        train, test = (
            storm_fit.masks(valid, fold)
            if fold >= 0
            else (np.ones(len(x), bool), np.zeros(len(x), bool))
        )
        eligible = np.flatnonzero(train)
        if np.any(test & train) or np.any(used & test) or len(eligible) < 800000:
            raise ValueError("Unsafe development split")
        rng = np.random.default_rng(SEED + fold)
        torch.manual_seed(SEED + fold)
        model = eq.Joint(group, hidden).to(device)
        adam = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.12)
        progress = []
        for epoch in range(epochs):
            order = rng.permutation(eligible)
            for param in adam.param_groups:
                param["lr"] = 0.005 * (1 - 0.87 * epoch / max(1, epochs - 1))
            losses = []
            for i in range(0, len(order) - batch + 1, batch):
                take = torch.from_numpy(order[i : i + batch].astype("i4")).to(device)
                inputs = torch.index_select(X, 0, take)
                obs = torch.index_select(Y, 0, take)
                adam.zero_grad(set_to_none=True)
                pred, theta = model(inputs)
                loss = eq.loss(pred, theta, obs)
                loss.backward()
                adam.step()
                losses.append(loss.detach())
            progress.append(float(torch.stack(losses).mean().cpu()))
            if not np.isfinite(progress[-1]):
                raise ValueError("Training diverged")
        for name, weight in model.state_dict().items():
            weights[f"{fold}_{name}"] = weight.cpu().detach().numpy()
        with torch.no_grad():
            model = model.cpu().eval()
            locs = np.flatnonzero(test)
            for i in range(0, len(locs), 65536):
                ii = locs[i : i + 65536]
                input_cpu = torch.from_numpy(x[ii])
                z, theta = model(input_cpu)
                output[ii] = z.numpy()
                baseline[ii] = eq.probabilities(
                    input_cpu[:, :2], torch.zeros_like(theta)
                ).numpy()
                used[ii] = True
        LOG.info(
            "%s fold %d n=%d loss=%.5f %.1fs",
            group,
            fold,
            len(eligible),
            progress[-1],
            time.monotonic() - t,
        )
        meta["times"][str(fold)] = {"size": len(eligible), "progress": progress}
    if not used.all():
        raise ValueError("Missing development cells")
    stats = np.zeros((2, 6576, 2, 9), "d")
    for a, b in zip(stats, (baseline, output), strict=True):
        batch_score(a, y, b, idx)
    _, locs = np.unique(idx, return_index=True)
    archive(
        dest,
        meta=json.dumps(meta, allow_nan=False),
        stats=stats,
        valid=valid[locs],
        **weights,
    )
    LOG.info("Saved %s %s", dest, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("group", choices=eq.GROUPS)
    p.add_argument("--hidden", type=int, default=12)
    p.add_argument("--epochs", type=int, default=9)
    p.add_argument("--batch", type=int, default=16384)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    fit(a.source, a.output, a.group, a.hidden, a.epochs, a.batch, a.device)
