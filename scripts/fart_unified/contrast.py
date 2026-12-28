"""Paired look-alike trial with equal parameter count and an assignment control.

Fit only on historical 2020-23 radar. The same 2024 forecast validation loss
determines early stopping for both arms and for the unpaired reference.
No optimizer decisions use 2025 or any later measurements.
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm.archive import read
from scripts.fart_unified import arrays, forecast, network, train
from scripts.fart_unified import lookalikes as pairs

LOG = logging.getLogger(__name__)
SEEDS = (60281, 60283, 60289)
COEFFICIENT = 0.035


def prepare(
    root: Path, name: str, kind: str, configs: list[train.Fit], full: dict | None
) -> tuple:
    if kind not in pairs.MODES:
        raise ValueError("Unknown look-alike objective")
    home = train.folder(root, name)
    home.mkdir(exist_ok=True, parents=True)
    # 'source' is the training interface checked on restore. Record the actual
    # fitting entry point and loss separately so a prior model cannot be reused.
    spec = {
        "configs": [asdict(c) for c in configs],
        "source": digest(Path(train.__file__)),
        "fit_program": digest(Path(__file__)),
        "objective": digest(Path(pairs.__file__)),
        "network": digest(Path(network.__file__)),
        "data": digest(Path(arrays.__file__)),
        "calendar": "fit 2020–23, stop 2024, no year crossings",
        "inputs": arrays.INPUTS["train"],
        "labels": arrays.OUTCOMES["train"],
        "radar": arrays.radar_ref("train", full),
        "device": "mps",
        "torch": str(torch.__version__),
        "columns": list(arrays.CHANNELS),
        "band_weights": [0.15, 0.15, 0.20, 0.50],
        "scores": ["brier5", "brier20", "brier35", "log_loss"],
        "match": kind,
        "coefficient": COEFFICIENT,
        "descriptors": list(pairs.NAMES),
        "block_km": pairs.TILE * 12,
        "positive": pairs.POSITIVE,
        "negative": pairs.NEGATIVE,
        "measured_fraction": pairs.MIN_FRACTION,
    }
    return home, freeze(home / "method.json", spec)


def fit_one(
    home: Path,
    cfg: train.Fit,
    kind: str,
    method: str,
    data: arrays.Corpus,
    src: tuple,
    matcher: pairs.Index,
) -> str:
    out = home / cfg.name
    out.mkdir(exist_ok=True)
    done = out / "receipt.json"
    best_weights = out / "best.pt"
    if done.is_file():
        rec = read(done)
        if (
            rec["method"] != method
            or rec["weights"] != digest(best_weights)
            or rec["config"] != asdict(cfg)
            or rec["match"] != kind
        ):
            raise ValueError("Different fitted pair")
        return digest(done)
    ids = np.flatnonzero(data.year < 2024)
    valid = np.flatnonzero(data.year == 2024)
    if (
        len(ids) != 21213
        or len(valid) != 5764
        or np.any(data.year > 2024)
        or not np.array_equal(ids, np.arange(len(matcher.band)))
    ):
        raise ValueError("Incorrect optimization split")
    device = "mps"
    rng = np.random.default_rng(cfg.seed)
    control = np.random.default_rng(cfg.seed + 90210)
    torch.manual_seed(cfg.seed)
    model = network.Storm(cfg.heads, cfg.source, cfg.width).to(
        device, memory_format=torch.channels_last
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    best = 0
    least = float("inf")
    logs = []
    started = time.monotonic()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        lr = 0.00018 + 0.00212 * (
            0.5 + 0.5 * math.cos(math.pi * (epoch - 1) / cfg.epochs)
        )
        for g in optimizer.param_groups:
            g["lr"] = lr
        losses = []
        stats = np.zeros(4)
        order = rng.permutation(ids)
        for start in range(0, len(order), cfg.batch):
            ix = order[start : start + cfg.batch]
            contrast = matcher.pairs(ix, control)
            stats += contrast.stats()
            x, y, h = train.batch(src, ix, device)
            optimizer.zero_grad(set_to_none=True)
            p, each = model(x, h)
            proper = network.objective(p, each, x, h, y)
            rank_loss = pairs.loss(p, y, contrast.indices(kind))
            loss = proper + COEFFICIENT * rank_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(torch.stack([proper.detach(), rank_loss.detach()]))
        result = train.validate(model, src, valid, data, cfg, device)
        base, pair = torch.stack(losses).mean(0).cpu().tolist()
        if (
            not np.isfinite([result["loss"], base, pair]).all()
            or stats[0] == 0
            or stats[2] >= stats[3]
            or not stats[1]
        ):
            raise ValueError("Invalid matching or unstable training")
        result.update(
            epoch=epoch,
            lr=lr,
            train=base,
            contrast=pair,
            pairs=int(stats[0]),
            reassigned=int(stats[1]),
            mean_distances=(stats[2:] / stats[0]).tolist(),
        )
        logs.append(result)
        if result["loss"] < least:
            least = result["loss"]
            best = epoch
            tmp = best_weights.with_suffix(".part")
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp
            )
            tmp.replace(best_weights)
        LOG.info(
            "%s %s epoch %d pairs %d (%.2f/%.2f) stop %.7f long %.7f best %d %.1fs",
            kind,
            cfg.name,
            epoch,
            stats[0],
            *result["mean_distances"],
            result["loss"],
            result["bands"]["60"][1],
            best,
            time.monotonic() - started,
        )
        if epoch - best >= cfg.patience:
            break
    return freeze(
        done,
        {
            "config": asdict(cfg),
            "method": method,
            "match": kind,
            "best": best,
            "weights": digest(best_weights),
            "history": logs,
            "train": len(ids),
            "validation": len(valid),
        },
    )


def run(root: Path, tag: str, radar: str | None) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("M5 Metal device required")
    torch.set_num_threads(1)
    full = {"train": radar} if radar else None
    configs = [train.Fit("observed", 3, seed) for seed in SEEDS]
    results = {k: prepare(root, tag + "-" + k, k, configs, full) for k in pairs.MODES}
    data = arrays.Corpus.load(root, "train", full)
    index = pairs.Index.fit(data)
    LOG.info(
        "Eligible tile outcomes %d wet %d quiet",
        index.positive.sum(),
        index.negative.sum(),
    )
    src = train.tensors(data, "mps")
    receipts = {kind: {} for kind in pairs.MODES}
    for cfg in configs:
        for kind, (home, method) in results.items():
            value = fit_one(home, cfg, kind, method, data, src, index)
            receipts[kind][cfg.name] = value
            train.restore(home, cfg.name, value, method)
            torch.mps.empty_cache()
    for kind, (home, method) in results.items():
        pin = freeze(
            home / "receipt.json", {"method": method, "models": receipts[kind]}
        )
        _, meta = forecast.load_models(home, pin)
        if meta["match"] != kind or meta["fit_program"] != digest(Path(__file__)):
            raise ValueError("Different training provenance")
        LOG.info("%s %s", kind, pin)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("tag")
    ap.add_argument("--radar")
    a = ap.parse_args()
    run(a.root, a.tag, a.radar)
