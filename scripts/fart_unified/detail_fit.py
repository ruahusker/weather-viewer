"""Matched M1 experiment on 2020–23, with early stopping in early 2024."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import detail_archive as samples
from scripts.fart_unified import detail_model as net
from scripts.fart_unified import transition_data

LOG = logging.getLogger(__name__)
PIN = "742ebf8f158cb0f8f8799dedbb75839796d220c011adecd796cb71622c05c37c"
SEEDS = (51929, 51941, 51949)
BATCH = 64
EPOCHS = 10
PATIENCE = 3
LR = 0.0014
DEVICE = "mps"


def folder(root: Path) -> Path:
    return root / "unified/detail/models"


def policy() -> dict:
    return {
        "code": digest(Path(__file__)),
        "network": digest(Path(net.__file__)),
        "calendar": digest(Path(transition_data.__file__)),
        "inputs": PIN,
        "reader": samples.policy(),
        "arms": list(net.ARMS),
        "seeds": list(SEEDS),
        "epochs": EPOCHS,
        "batch": BATCH,
        "learning_rate": LR,
        "patience": PATIENCE,
        "version": str(torch.__version__),
    }


@dataclass
class Data:
    issue: np.ndarray
    lead: np.ndarray
    site: np.ndarray
    x: torch.Tensor
    clock: torch.Tensor
    y: torch.Tensor
    split: tuple

    @classmethod
    def read(cls, root: Path) -> Data:
        t, h, s, x, y = samples.load(root, PIN)
        years = t.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
        parts = transition_data.partition(h, t + h, years)
        return cls(
            t,
            h,
            s,
            torch.from_numpy(x),
            torch.from_numpy(net.clock(t, h)),
            torch.from_numpy(y),
            parts,
        )

    def batch(self, idx: np.ndarray, device: str = DEVICE) -> tuple:
        ids = torch.from_numpy(idx)
        return tuple(
            a.index_select(0, ids).to(device=device, dtype=torch.float32)
            for a in (self.x, self.clock, self.y)
        )


def statistics(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Brier scores for the endpoint, the two origin rates, and joint wet events."""
    p, q, both = net.marginals(z)
    hit = (y == 2).float()
    known = (y > 0).float()
    valid = known[:, 2:3]
    target = hit[:, 2:3]
    past = hit[:, :2]
    weights = torch.cat((valid, known[:, :2], valid * known[:, :2]), 1)
    events = torch.cat((target, past, target * past), 1)
    forecasts = torch.cat((p, q, both), 1)
    return torch.stack(
        [
            v.sum((2, 3))
            for v in (
                weights,
                weights * events,
                weights * forecasts,
                weights * (events - forecasts).square(),
            )
        ],
        -1,
    )


def summarize(rows: np.ndarray, h: np.ndarray) -> dict:
    if rows.shape != (len(h), 5, 4) or not np.isfinite(rows).all():
        raise ValueError("Invalid counts")
    result = {}
    value = 0.0
    for name, k, wt in (("late", h >= 36, 0.7), ("early", h < 36, 0.3)):
        count, yes, pred, err = rows[k].astype("d").sum(0).T
        if (count <= 0).any():
            raise ValueError("No supervision in this band")
        result[name] = {
            "cells": count.tolist(),
            "observed": (yes / count).tolist(),
            "mean": (pred / count).tolist(),
            "brier": (err / count).tolist(),
        }
        value += wt * np.dot(err / count, [0.65, 0.075, 0.075, 0.1, 0.1])
    return {**result, "selection": float(value)}


@torch.inference_mode()
def evaluate(model: net.Joint, d: Data, ids: np.ndarray) -> dict:
    model.eval()
    rows = []
    for k in range(0, len(ids), BATCH):
        x, t, y = d.batch(ids[k : k + BATCH])
        rows.append(statistics(model(x, t), y))
    return summarize(torch.cat(rows).cpu().numpy(), d.lead[ids])


def key(arm: str, seed: int) -> str:
    if arm not in net.ARMS or seed not in SEEDS:
        raise ValueError("Unknown member")
    return f"{arm}-{seed}"


def restore(home: Path, name: str, sig: str, pin: str) -> net.Joint:
    work = home / name
    item = archive.read(work / "receipt.json", pin)
    if (
        item["method"] != sig
        or key(item["arm"], item["seed"]) != name
        or digest(work / "weights.pt") != item["weights"]
    ):
        raise ValueError("Invalid weights")
    model = net.Joint(item["arm"])
    model.load_state_dict(
        torch.load(work / "weights.pt", weights_only=True, map_location="cpu")
    )
    return model.eval().requires_grad_(False)


def train(home: Path, d: Data, arm: str, seed: int, sig: str) -> str:
    name = key(arm, seed)
    work = home / name
    work.mkdir(exist_ok=True)
    out = work / "receipt.json"
    weights = work / "weights.pt"
    if out.is_file():
        existing = digest(out)
        restore(home, name, sig, existing)
        return existing
    tr, stop, _ = d.split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = net.Joint(arm).to(DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.04)
    best = 0
    low = float("inf")
    history = []
    begin = time.monotonic()
    for epoch in range(EPOCHS + 1):
        mean = None
        if epoch:
            order = rng.permutation(tr)
            losses = []
            model.train()
            for k in range(0, len(tr), BATCH):
                x, t, y = d.batch(order[k : k + BATCH])
                opt.zero_grad(set_to_none=True)
                z = model(x, t)
                loss = net.objective(z, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(loss.detach())
            mean = float(torch.stack(losses).mean().cpu())
            if not np.isfinite(mean):
                raise ValueError("Non-finite training loss")
        summary = evaluate(model, d, stop)
        history.append({**summary, "train": mean})
        if summary["selection"] < low:
            best = epoch
            low = summary["selection"]
            torch.save(model.state_dict(), weights.with_suffix(".tmp"))
            weights.with_suffix(".tmp").replace(weights)
        LOG.info(
            "%s epoch %s selection %.7f late Brier %.7f best %s %.1fs",
            name,
            epoch,
            summary["selection"],
            summary["late"]["brier"][0],
            best,
            time.monotonic() - begin,
        )
        if epoch - best >= PATIENCE:
            break
    return freeze(
        out,
        {
            "arm": arm,
            "seed": seed,
            "method": sig,
            "weights": digest(weights),
            "best": best,
            "history": history,
            "fit": len(tr),
            "stop": len(stop),
        },
    )


def run(root: Path) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("Mac GPU required")
    torch.set_num_threads(1)
    out = folder(root)
    out.mkdir(parents=True, exist_ok=True)
    sig = freeze(out / "method.json", policy())
    d = Data.read(root)
    LOG.info("Fit, stop, later calibration %s", [len(k) for k in d.split])
    models = {}
    for seed in SEEDS:
        for arm in net.ARMS:
            models[key(arm, seed)] = train(out, d, arm, seed, sig)
    LOG.info(
        "Native comparison %s",
        freeze(out / "receipt.json", {"models": models, "method": sig}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
