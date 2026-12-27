"""Train on one year and score conditional probabilities in buffered 2025 folds.

All times and all leads that share an observation stay together. The final
model is refit on all 2025 rows once, with no later labels.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import accelerator
from scripts.fart_lifetime import labels
from scripts.fart_lifetime import response as life
from scripts.fart_moisture import echo_response, storm_fit
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
SEAL = "82f001835c09c084ea40e23d4ffcef02725fbaa37890cd78ba4d01ebb351b9da"
SEED = 274031
EPOCHS = 7
BATCH = 16384
FOLDS = (*range(storm_fit.K), -1)
STAT = (
    "trials",
    "event",
    "estimate",
    "brier",
    "baseline_brier",
    "constant_brier",
    "logloss",
)
BINS = (
    0,
    0.002,
    0.005,
    0.01,
    0.02,
    0.04,
    0.06,
    0.08,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    1.0,
)


def identity() -> dict:
    return {
        p.name: sha(p)
        for p in [
            Path(__file__),
            *(Path(m.__file__) for m in (labels, life, echo_response, storm_fit)),
        ]
    }


def dataset(data: dict, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X, Y, I = [], [], []
    for i in range(0, labels.COUNT, 96):
        span = slice(i, i + 96)
        tables = data["counts"][span]
        ok = (tables[..., 0, :, :].sum(axis=(-2, -1)) >= 20) & data["support"][span]
        take = np.nonzero(ok)[0] + i
        X.append(life.features(data["raw"][span][ok], data["valid"][take], mode))
        Y.append(life.targets(tables[ok]))
        I.append(take)
    x, y, idx = (np.concatenate(m) for m in (X, Y, I))
    if (
        len(x) != 1766904
        or np.any(y[..., 0] > y[..., 1])
        or np.any(y < 0)
        or not np.array_equal(np.unique(idx), np.arange(labels.COUNT))
    ):
        raise ValueError(f"Unexpected training selection {len(x)}")
    return x, y, idx


def split(valid: np.ndarray, fold: int) -> tuple[np.ndarray, np.ndarray]:
    if fold not in FOLDS:
        raise ValueError("Unknown split")
    if fold == -1:
        storm_fit.group(valid)
        return np.ones(len(valid), bool), np.zeros(len(valid), bool)
    return storm_fit.masks(valid, fold)


def scores(
    counts: np.ndarray, p: np.ndarray, prior: np.ndarray, mean: np.ndarray
) -> np.ndarray:
    yes, n = np.moveaxis(counts.astype("f8"), -1, 0)

    def brier(a: np.ndarray) -> np.ndarray:
        return yes * (1 - a) ** 2 + (n - yes) * a**2

    loss = -yes * np.log(p.clip(1e-8, 1)) - (n - yes) * np.log((1 - p).clip(1e-8, 1))
    return np.stack([n, yes, n * p, brier(p), brier(prior), brier(mean), loss], -1)


def accumulate(
    y: np.ndarray,
    pred: np.ndarray,
    offset: np.ndarray,
    ref: np.ndarray,
    idx: np.ndarray,
    stats: np.ndarray,
    bins: np.ndarray,
) -> None:
    p = pred.astype("d")
    q = scores(y, p, offset.astype("d"), ref)
    if not np.isfinite(q).all() or np.min(q) < 0:
        raise ValueError("Invalid skill data")
    for j in range(len(life.HEADS)):
        classes = np.searchsorted(BINS[1:-1], p[:, j], side="right")
        for s in range(len(STAT)):
            column = q[:, j, s]
            stats[:, j, s] += np.bincount(idx, weights=column, minlength=len(stats))
            bins[j, :, s] += np.bincount(
                classes, weights=column, minlength=len(BINS) - 1
            )


def optimize(
    x: torch.Tensor,
    y: torch.Tensor,
    eligible: np.ndarray,
    mode: str,
    device: torch.device,
    fold: int,
) -> tuple[life.Hazard, list]:
    rng = np.random.default_rng(SEED + fold)
    torch.manual_seed(SEED + fold)
    net = life.Hazard(mode).to(device)
    scale = torch.tensor(life.WEIGHT, device=device)
    optim = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.12)
    history = []
    for epoch in range(EPOCHS):
        start = time.monotonic()
        losses = []
        for param in optim.param_groups:
            param["lr"] = 0.004 * (1 - 0.85 * epoch / (EPOCHS - 1))
        shuffle = rng.permutation(eligible).astype("i4")
        for i in range(0, len(shuffle), BATCH):
            take = torch.from_numpy(shuffle[i : i + BATCH]).to(device)
            raw = torch.index_select(x, 0, take)
            obs = torch.index_select(y, 0, take)
            optim.zero_grad(set_to_none=True)
            output, residual = net(raw)
            loss = life.objective(output, residual, obs, scale)
            loss.backward()
            optim.step()
            losses.append(loss.detach() * len(take))
        history.append(float(torch.stack(losses).sum().cpu()) / len(shuffle))
        if not np.isfinite(history[-1]):
            raise ValueError("Training diverged")
        accelerator.thermal_backoff(time.monotonic() - start)
    return net.eval().cpu(), history


def train(data: dict, output: Path, mode: str, device: torch.device) -> None:
    t = time.monotonic()
    code = identity()
    if output.exists() or mode not in life.MODES:
        raise ValueError("Require a fresh output and known predictors")
    x, y, index = dataset(data, mode)
    LOG.info("%s features %s built in %.1fs", mode, x.shape, time.monotonic() - t)
    gpu_x = torch.from_numpy(x).to(device)
    gpu_y = torch.from_numpy(y).to(device)
    stats = np.zeros((labels.COUNT, len(life.HEADS), len(STAT)), dtype="d")
    bins = np.zeros((len(life.HEADS), len(BINS) - 1, len(STAT)), dtype="d")
    used = np.zeros(len(x), bool)
    state = {}
    history = {}
    sizes = {}
    for k in FOLDS:
        use, test = split(data["valid"], k)
        eligible = np.flatnonzero(use[index])
        check = np.flatnonzero(test[index])
        if np.any(use & test) or used[check].any() or len(eligible) < 800000:
            raise ValueError("Incompatible split")
        net, losses = optimize(gpu_x, gpu_y, eligible, mode, device, k)
        totals = y[eligible].sum(0, dtype="d")
        null = totals[:, 0] / totals[:, 1]
        for name, weight in net.state_dict().items():
            state[f"{k}_{name}"] = weight.detach().numpy()
        with torch.inference_mode():
            for i in range(0, len(check), 65536):
                ii = check[i : i + 65536]
                a = torch.from_numpy(x[ii])
                z, _ = net(a)
                accumulate(
                    y[ii],
                    z.sigmoid().numpy(),
                    a[:, : len(life.HEADS)].sigmoid().numpy(),
                    null,
                    index[ii],
                    stats,
                    bins,
                )
                used[ii] = True
        history[str(k)] = losses
        sizes[str(k)] = [len(eligible), len(check)]
        LOG.info(
            "%s fold %d fit %d test %d loss %.6f time %.1fs",
            mode,
            k,
            len(eligible),
            len(check),
            losses[-1],
            time.monotonic() - t,
        )
    if (
        not used.all()
        or code != identity()
        or not np.allclose(stats.sum(0), bins.sum(1))
    ):
        raise ValueError("Incomplete prediction records")
    meta = {
        "source": SEAL,
        "code": code,
        "mode": mode,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch": BATCH,
        "device": str(device),
        "heads": life.HEADS,
        "stat": STAT,
        "bins": BINS,
        "history": history,
        "sizes": sizes,
    }
    with output.with_suffix(".part").open("xb") as stream:
        np.savez_compressed(
            stream,
            meta=json.dumps(meta, sort_keys=True, allow_nan=False),
            valid=data["valid"],
            lead=data["lead"],
            site=data["site"],
            oof=stats,
            reliability=bins,
            **state,
        )
    output.with_suffix(".part").replace(output)
    LOG.info("Training finished %s %s %s", mode, sha(output), summary(stats))


def summary(stats: np.ndarray) -> dict:
    a = stats.sum(axis=0)
    return {
        key: round(1 - row[3] / row[5], 4)
        for key, row in zip(life.HEADS, a, strict=True)
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--modes", nargs="+", choices=life.MODES, default=life.MODES)
    p.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = p.parse_args()
    device = accelerator.training_device(args.device)
    sample = labels.read(args.root / "data", SEAL)
    for mode in args.modes:
        train(sample, args.root / (mode + ".npz"), mode, device)
