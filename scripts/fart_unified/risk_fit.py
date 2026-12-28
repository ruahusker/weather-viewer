"""Fit the conditional edit-risk estimator on excluded-year forecasts only."""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    arrays,
    choices,
    crossfit,
    daily,
    native_draw,
    risk,
    train,
)

LOG = logging.getLogger(__name__)
BATCH = 96
EPOCHS = 18
PATIENCE = 4
EXCLUDED = "350556b0653df23bcd3ad8fa3cec5203d92f145e372a84eb7a94a506ce798fa4"
DEVICE = "mps"


@dataclass
class Data:
    x: torch.Tensor
    y: torch.Tensor
    h: np.ndarray
    year: np.ndarray

    def split(self) -> tuple:
        ids = np.flatnonzero(self.year < 2024)
        valid = np.flatnonzero(self.year == 2024)
        if (
            not np.isin(self.year, crossfit.YEARS).all()
            or len(ids) != 13257
            or len(valid) != 3608
            or not np.array_equal(ids, np.arange(len(ids)))
            or np.any((self.h < 13) | (self.h > 60))
        ):
            raise ValueError("Incorrect conditional risk split")
        return ids, valid

    def batch(self, idx: np.ndarray, device: str = DEVICE) -> tuple:
        key = torch.from_numpy(idx)
        return tuple(
            x.index_select(0, key)
            .to(device=device, dtype=torch.float32)
            .permute(0, 3, 1, 2)
            for x in (self.x, self.y)
        )


def load(root: Path, parent: str) -> Data:
    start = time.monotonic()
    refs = choices.Daily(root, "train", parent)
    meta = archive.read(refs.folder / "method.json", refs.rec["method"])
    if meta["guidance"] != EXCLUDED:
        raise ValueError("In-sample guidance not allowed")
    inputs = arrays.Forecasts(root, "train")
    labels = arrays.receipt(root, "train", "outcomes", arrays.OUTCOMES["train"])
    n = refs.rec["counts"][0]
    if n != 16865:
        raise ValueError("Incomplete comparison calendar")
    features = np.empty((n, 32, 32, risk.TOTAL), "f2")
    target = np.empty((n, 32, 32, 2 * len(risk.GROUPS)), "u1")
    hours = np.empty(n, "i4")
    year = np.empty(n, "i4")
    pos = 0
    for j, t in enumerate(refs.issues, 1):
        x = refs.get(t)
        group = arrays.training_split(t, x.h)
        if group not in crossfit.YEARS:
            raise ValueError("Unexpected year")
        f = choices.aligned(inputs.get(t), x)
        y = daily.labels(inputs.home / "outcomes", labels, x)
        span = slice(pos, pos + len(x.h))
        features[span] = risk.features_for(f, x.p, x.b, x.m, x.mask)
        target[span] = risk.targets(y, x.b, x.m)
        hours[span] = x.h
        year[span] = group
        pos += len(x.h)
        if j % 400 == 0 or j == len(refs.issues):
            LOG.info("Loaded %d/%d %.1fs", pos, n, time.monotonic() - start)
    if pos != n:
        raise ValueError("Mismatched training sample")
    return Data(torch.from_numpy(features), torch.from_numpy(target), hours, year)


def policy(parent: str) -> dict:
    return {
        "parent": parent,
        "guidance": EXCLUDED,
        "group": "train",
        "years": [2020, 2023],
        "stop": 2024,
        "inputs": arrays.INPUTS["train"],
        "labels": arrays.OUTCOMES["train"],
        "device": DEVICE,
        "source": {
            m.__name__: digest(Path(m.__file__))
            for m in (arrays, risk, choices, native_draw, daily)
        },
        "program": digest(Path(__file__)),
        "seeds": list(risk.SEEDS),
        "variants": list(risk.SOURCES),
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "batch": BATCH,
        "torch": str(torch.__version__),
    }


@torch.inference_mode()
def assess(net: risk.Risk, d: Data, valid: np.ndarray) -> dict:
    net.eval()
    rows = []
    ref = []
    for i in range(0, len(valid), BATCH):
        x, y = d.batch(valid[i : i + BATCH])
        rows.append(risk.errors(net(x), y))
        ref.append(risk.errors(x[:, :1], y))
    return risk.selection(
        torch.cat(rows).cpu().numpy(), torch.cat(ref).cpu().numpy(), d.h[valid]
    )


def restore(home: Path, source: str, seed: int, sig: str, pin: str) -> risk.Risk:
    if source not in risk.SOURCES or seed not in risk.SEEDS:
        raise ValueError("Unregistered variant")
    folder = home / f"{source}-{seed}"
    rec = archive.read(folder / "receipt.json", pin)
    if (
        rec["method"] != sig
        or rec["source"] != source
        or rec["seed"] != seed
        or digest(folder / "best.pt") != rec["weights"]
    ):
        raise ValueError("Changed model")
    model = risk.Risk(source)
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    )
    return model.eval().requires_grad_(False)


def fit(home: Path, d: Data, sig: str, source: str, seed: int) -> str:
    path = home / f"{source}-{seed}"
    path.mkdir(exist_ok=True)
    final = path / "receipt.json"
    if final.exists():
        pin = digest(final)
        restore(home, source, seed, sig, pin)
        return pin
    ids, valid = d.split()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = risk.Risk(source).to(DEVICE, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.04)
    best = 0
    logs = []
    least = float("inf")
    start = time.monotonic()
    for epoch in range(EPOCHS + 1):
        if epoch:
            net.train()
            lr = 0.00009 + 0.00131 * (1 + math.cos(math.pi * (epoch - 1) / EPOCHS)) / 2
            for g in optimizer.param_groups:
                g["lr"] = lr
            losses = []
            order = rng.permutation(ids)
            for i in range(0, len(ids), BATCH):
                x, y = d.batch(order[i : i + BATCH])
                optimizer.zero_grad(set_to_none=True)
                p = net(x)
                loss = risk.objective(p, x, y)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                optimizer.step()
                losses.append(loss.detach())
            average = float(torch.stack(losses).mean())
            if not np.isfinite(average):
                raise ValueError("Unstable fit")
        result = assess(net, d, valid)
        result["training"] = average if epoch else None
        logs.append(result)
        if not np.isfinite(result["loss"]):
            raise ValueError("Nonfinite validation")
        if result["loss"] < least:
            least = result["loss"]
            best = epoch
            file = path / "best.pt"
            torch.save(
                {k: v.detach().cpu() for k, v in net.state_dict().items()},
                file.with_suffix(".part"),
            )
            file.with_suffix(".part").replace(file)
        LOG.info(
            "%s %d epoch %d loss %.6f late %s best %d %.1fs",
            source,
            seed,
            epoch,
            result["loss"],
            np.round(result["late"]["relative"], 4),
            best,
            time.monotonic() - start,
        )
        if epoch - best >= PATIENCE:
            break
    return freeze(
        final,
        {
            "method": sig,
            "source": source,
            "seed": seed,
            "best": best,
            "weights": digest(path / "best.pt"),
            "history": logs,
            "training": len(ids),
            "validation": len(valid),
        },
    )


def run(root: Path, parent: str) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("M5 GPU required")
    torch.set_num_threads(1)
    home = train.folder(root, "risk")
    home.mkdir(exist_ok=True)
    sig = freeze(home / "method.json", policy(parent))
    d = load(root, parent)
    entries = {}
    for seed in risk.SEEDS:
        for source in risk.SOURCES:
            pin = fit(home, d, sig, source, seed)
            restore(home, source, seed, sig, pin)
            entries[f"{source}-{seed}"] = pin
            torch.mps.empty_cache()
    LOG.info(
        "Risk %s", freeze(home / "receipt.json", {"method": sig, "models": entries})
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("parent")
    a = ap.parse_args()
    run(a.root, a.parent)
