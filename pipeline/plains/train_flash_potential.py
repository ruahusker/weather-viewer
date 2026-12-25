"""Fit a conditional flash activity model and separately test the frozen forecast.

The probability head already estimates whether there will be any flash. The
added intensity head must improve over the same probability multiplied by
a constant historical positive intensity. Verification uses future GLM
point measurements only as targets, never as inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import lightning
from .accelerator import training_device
from .flash_potential import FIELD, GROUPS, Intensity, Potential
from .fusion import Module, prepare
from .fusion_data import Examples
from .observations import instant
from .pack_sensors import context
from .release import digest
from .train_sensor import predict
from .training import TrainingBudget

LOG = logging.getLogger(__name__)


def counts(rows: np.ndarray, archive: Path | None = None) -> tuple[np.ndarray, int]:
    """Recover counts for each observed interval and require exact occurrence agreement."""
    archive = lightning.FLASHES if archive is None else archive
    ids, coords, _ = context()
    sites = lightning.sphere(coords)
    lookup = np.full(int(ids.max()) + 1, -1, int)
    lookup[ids] = np.arange(len(ids))
    times, inv = np.unique(rows["start"] + rows["lead"], return_inverse=True)
    observed = np.empty((len(times), len(ids)), np.int32)
    for j, t in enumerate(times):
        cutoff = instant(int(t))
        points, _ = lightning.load(archive / cutoff.strftime("%Y%m%d%H.npz"), cutoff)
        tree = cKDTree(lightning.sphere(points))
        observed[j] = tree.query_ball_point(
            sites, lightning.chord(lightning.RADIUS_KM), return_length=True
        )
    loc = lookup[rows["id"]]
    values = observed[inv, loc]
    if loc.min() < 0 or not np.array_equal(values > 0, rows["target"][:, 0]):
        raise ValueError("GLM target registration mismatch")
    LOG.info(
        "%d intervals, %d rows including %d with flashes",
        len(times),
        len(rows),
        (values > 0).sum(),
    )
    return np.log1p(values.astype(np.float32)), len(times)


def optimize(
    rows: np.ndarray,
    labels: np.ndarray,
    dev: np.ndarray,
    dev_labels: np.ndarray,
    seed: int,
    steps: int,
) -> tuple[Intensity, int, str]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = training_device()
    train = prepare("flash", rows[labels > 0])[0]
    check = prepare("flash", dev[dev_labels > 0])[0].to(device)
    target = torch.from_numpy(labels[labels > 0]).to(device)
    truth = torch.from_numpy(dev_labels[dev_labels > 0]).to(device)
    net = Intensity()
    net.center.copy_(train.mean(0))
    net.scale.copy_(train.std(0).clamp_min(1.0e-4))
    train = train.to(device)
    net.to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.035)
    loss = torch.nn.MSELoss()
    budget = TrainingBudget()
    best, at, saved = float("inf"), 0, None
    for i in range(1, steps + 1):
        budget.yield_capacity()
        idx = torch.from_numpy(rng.integers(len(train), size=2048)).to(device)
        optimizer.zero_grad(set_to_none=True)
        y = net(train[idx])
        score = loss(y, target[idx])
        score.backward()
        optimizer.step()
        if i % 100 == 0 or i == steps:
            net.eval()
            with torch.no_grad():
                v = float(loss(net(check), truth).cpu())
            if v < best:
                best, at, saved = v, i, deepcopy(net.state_dict())
            LOG.info(
                "%s flash activity %d/%d positive validation MSE %.6f",
                device,
                i,
                steps,
                v,
            )
            net.train()
    if not at:
        raise ValueError("Missing development evaluation")
    net.load_state_dict(saved)
    return net.cpu().eval(), at, str(device)


def forecasts(
    net: Potential,
    rows: np.ndarray,
    flash: Module,
    glm: Module | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Use the actual direct probabilities, repeating short leads with launch-time GLM."""
    base = predict(flash.network, rows)[:, 0]
    if glm is not None:
        revised = predict(glm.network, rows)[:, 0]
        base += glm.weights[rows["lead"], 0] * (revised - base)
    activity = np.empty_like(base)
    for i in range(0, len(rows), 16384):
        a = slice(i, i + 16384)
        x = prepare("flash", rows[a])[0].numpy()
        activity[a] = net.predict(x, base[a])
    return activity, base * net.info["positive_mean"]


def evaluate(
    net: Potential,
    rows: np.ndarray,
    truth: np.ndarray,
    flash: Module,
    glm: Module | None = None,
) -> dict:
    activity, baseline = forecasts(net, rows, flash, glm)
    flat = net.info["mean"]
    groups = GROUPS if glm is None else GROUPS[:1]
    scores = {}
    for lo, hi in groups:
        take = (rows["lead"] >= lo) & (rows["lead"] <= hi)
        y = truth[take].astype(float)
        net_mse = float(np.mean((activity[take] - y) ** 2))
        reference = float(np.mean((baseline[take] - y) ** 2))
        climate = float(np.mean((flat - y) ** 2))
        scores[f"{lo}-{hi}"] = {
            "rows": len(y),
            "positive": int((y > 0).sum()),
            "mse": net_mse,
            "constant_mse": climate,
            "occurrence_mse": reference,
            "improvement": 1 - net_mse / reference,
            "observed": float(y.mean()),
            "predicted": float(activity[take].mean()),
        }
    return scores


def eligible(results: dict) -> bool:
    """Require gains over a constant and over calibrated occurrence in aggregate."""
    for mode in ("direct", "adjusted"):
        bands = results[mode]
        if set(bands) != {
            f"{lo}-{hi}" for lo, hi in (GROUPS if mode == "direct" else GROUPS[:1])
        }:
            return False
        if not all(
            0 < v["mse"] < v["constant_mse"]
            and v["positive"] >= 100
            and v["mse"] <= 1.01 * v["occurrence_mse"]
            for v in bands.values()
        ):
            return False
        improved = sum(v["rows"] * v["mse"] for v in bands.values())
        prior = sum(v["rows"] * v["occurrence_mse"] for v in bands.values())
        if improved >= 0.99 * prior:
            return False
    return True


def run(
    data: Path, models: Path, dest: Path, source: Path | None, seed: int, steps: int
) -> None:
    selection = source is not None
    samples = Examples(data, "flash", selection=selection)
    direct = Module.load(models / "flash.pt", "flash")
    correction = Module.load(models / "glm.pt", "glm")
    weights = {k: digest(models / f"{k}.pt") for k in ("flash", "glm")}
    path = models / "flash_potential.pt"
    if selection:
        train = Examples(source, "flash")
        if (
            train.meta["end"] > samples.meta["start"]
            or train.meta["trained_until"] > train.meta["start"]
            or train.meta != direct.info["train"]
            or any(m.info["selection"] != samples.meta for m in (direct, correction))
        ):
            raise ValueError("Mismatched development inputs")
        y, n = counts(train.data)
        dev, _ = counts(samples.data)
        network, step, device = optimize(train.data, y, samples.data, dev, seed, steps)
        net = Potential(
            network,
            {
                "train": train.meta,
                "selection": samples.meta,
                "weights": weights,
                "seed": seed,
                "device": device,
                "step": step,
                "steps": steps,
                "training_rows": len(y),
                "training_intervals": n,
                "positive_rows": int((y > 0).sum()),
                "mean": float(y.mean()),
                "positive_mean": float(y[y > 0].mean()),
            },
        )
        del train, y
    else:
        net = Potential.load(path)
        prior = net.info["selection"]
        if (
            net.info["weights"] != weights
            or prior["end"] > samples.meta["start"]
            or any(
                prior[k] != samples.meta[k]
                for k in ("members", "terrain", "calibration", "softness", "projection")
            )
            or net.info.get("products") != [FIELD]
        ):
            raise ValueError(
                "Require approved development, disjoint verification and frozen forecast inputs"
            )
        dev, _ = counts(samples.data)
    results = {"direct": evaluate(net, samples.data, dev, direct)}
    short = Examples(data, "glm", selection=selection)
    if short.meta != samples.meta:
        raise ValueError("Short lead inputs differ")
    y, _ = counts(short.data)
    results["adjusted"] = evaluate(net, short.data, y, direct, correction)
    approved = eligible(results)
    if selection:
        net.info.update(products=[FIELD] if approved else [], scores=results)
        net.save(path)
    report = {
        "version": 1,
        "approved": approved,
        "selection": selection,
        "data": samples.meta,
        "source": weights,
        "network": digest(path),
        "scores": results,
    }
    dest.write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info(
        "Accepted activity forecast: %s %s",
        approved,
        {k: round(v["improvement"], 4) for k, v in results["direct"].items()},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--seed", type=int, default=333)
    parser.add_argument("--steps", type=int, default=2200)
    run(**vars(parser.parse_args()))
