"""Fit the unified echo probabilities on the M5, with an independent 2024 stopping set.

Keep all forecasts of the same weather on the same side of the split. Stop
decisions use measured-area 20 dBZ Brier score. Never import the replay scorer
or read 2025 weather or outcomes here.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm.archive import read
from scripts.fart_unified import arrays
from scripts.fart_unified import network as net

LOG = logging.getLogger(__name__)
FIRST = (0, 6, 18, 35, 60)


@dataclass(frozen=True)
class Fit:
    source: str
    heads: int
    seed: int
    width: int = 32
    batch: int = 128
    epochs: int = 18
    patience: int = 4

    @property
    def name(self) -> str:
        return f"{self.source}-{self.heads}-{self.seed}"


def folder(root: Path, trial: str) -> Path:
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,48}", trial):
        raise ValueError("Invalid trial")
    return root / "unified/models" / trial


def performance(records: np.ndarray, h: np.ndarray) -> dict:
    if records.shape != (len(h), 5) or not np.isfinite(records).all():
        raise ValueError("Invalid validation terms")

    def subset(lo: int, hi: int) -> list:
        v = records[(h > lo) & (h <= hi)].astype("d").sum(0)
        if v[0] <= 0:
            raise ValueError("Missing validation range")
        return (v[1:] / v[0]).tolist()

    bands = {str(b): subset(a, b) for a, b in itertools.pairwise(FIRST)}
    # Long leads receive most of the weight. All three parts must stay useful.
    result = sum(
        bands[str(x)][1] * w
        for x, w in zip(FIRST[1:], [0.15, 0.15, 0.20, 0.50], strict=True)
    )
    return {"loss": result, "bands": bands, "overall": subset(0, 60)}


def tensors(data: arrays.Corpus, device: str) -> tuple:
    # Keep compact data on the CPU. Transfer only each minibatch to unified GPU memory.
    return (
        torch.from_numpy(data.x),
        torch.from_numpy(data.target),
        torch.from_numpy(data.lead).to(device),
    )


def batch(src: tuple, ids: np.ndarray, device: str) -> tuple:
    x, y, h = src
    key = torch.from_numpy(ids)
    obs = (
        x.index_select(0, key)
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
    )
    targets = (
        y.index_select(0, key)
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2)
    )
    return obs, targets, h.index_select(0, key.to(device))


@torch.inference_mode()
def validate(
    model: nn.Module,
    src: tuple,
    ids: np.ndarray,
    data: arrays.Corpus,
    cfg: Fit,
    device: str,
) -> dict:
    model.eval()
    table = []
    for k in range(0, len(ids), cfg.batch):
        x, y, h = batch(src, ids[k : k + cfg.batch], device)
        p, _ = model(x, h)
        table.append(net.stats(p, y))
    return performance(torch.cat(table).cpu().numpy(), data.lead[ids])


def train_model(
    directory: Path, cfg: Fit, method: str, data: arrays.Corpus, src: tuple, device: str
) -> str:
    path = directory / cfg.name
    path.mkdir(exist_ok=True)
    done = path / "receipt.json"
    checkpoint = path / "best.pt"
    if done.exists():
        record = read(done)
        if (
            record["method"] != method
            or record["config"] != asdict(cfg)
            or digest(checkpoint) != record["weights"]
        ):
            raise ValueError("Conflicting weights")
        return digest(done)
    train = np.flatnonzero(data.year < 2024)
    valid = np.flatnonzero(data.year == 2024)
    if len(train) != 21213 or len(valid) != 5764 or np.any(data.year > 2024):
        raise ValueError("Unexpected fit split")
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    model = net.Storm(cfg.heads, cfg.source, cfg.width).to(
        device, memory_format=torch.channels_last
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.02)
    start = time.monotonic()
    best = None
    rows = []
    best_loss = float("inf")
    LOG.info(
        "%s fit %d, validation %d, parameters %d",
        cfg.name,
        len(train),
        len(valid),
        sum(p.numel() for p in model.parameters()),
    )
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = rng.permutation(train)
        lr = 0.00018 + 0.00212 * (
            0.5 + 0.5 * math.cos(math.pi * (epoch - 1) / cfg.epochs)
        )
        for g in opt.param_groups:
            g["lr"] = lr
        losses = []
        for k in range(0, len(order), cfg.batch):
            x, y, h = batch(src, order[k : k + cfg.batch], device)
            opt.zero_grad(set_to_none=True)
            p, each = model(x, h)
            loss = net.objective(p, each, x, h, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(loss.detach())
        r = validate(model, src, valid, data, cfg, device)
        r.update(epoch=epoch, lr=lr, train=float(torch.stack(losses).mean().item()))
        rows.append(r)
        if not np.isfinite(r["train"]):
            raise ValueError("Unstable training")
        if r["loss"] < best_loss:
            best_loss = r["loss"]
            best = epoch
            temp = checkpoint.with_suffix(".part")
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}, temp
            )
            temp.replace(checkpoint)
        LOG.info(
            "%s epoch %02d selection %.7f F36-60 %.7f F01-06 %.7f best %d, %.1fs",
            cfg.name,
            epoch,
            r["loss"],
            r["bands"]["60"][1],
            r["bands"]["6"][1],
            best,
            time.monotonic() - start,
        )
        if epoch - best >= cfg.patience:
            break
    return freeze(
        done,
        {
            "config": asdict(cfg),
            "method": method,
            "best": best,
            "weights": digest(checkpoint),
            "history": rows,
            "train": len(train),
            "validation": len(valid),
        },
    )


def restore(directory: Path, name: str, entry: str, method: str) -> nn.Module:
    if not re.fullmatch(r"[a-z]+-[13]-[0-9]+", name):
        raise ValueError("Invalid member name")
    path = directory / name
    record = read(path / "receipt.json", entry)
    cfg = Fit(**record["config"])
    weight = path / "best.pt"
    if (
        digest(weight) != record["weights"]
        or name != cfg.name
        or record["method"] != method
    ):
        raise ValueError("Changed network")
    model = net.Storm(cfg.heads, cfg.source, cfg.width)
    model.load_state_dict(
        torch.load(weight, weights_only=True, map_location="cpu"), strict=True
    )
    if not torch.equal(
        model.mask.cpu().ravel(), torch.from_numpy(net.sensor_mask(cfg.source))
    ):
        raise ValueError("Ablation changed")
    return model.eval()


def fit(root: Path, name: str, configs: list[Fit], radar_pin: str | None) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("M5 Metal device required for training")
    torch.set_num_threads(1)
    device = "mps"
    folder_path = folder(root, name)
    folder_path.mkdir(exist_ok=True, parents=True)
    full = {"train": radar_pin} if radar_pin else None
    method = freeze(
        folder_path / "method.json",
        {
            "configs": [asdict(c) for c in configs],
            "source": digest(Path(__file__)),
            "network": digest(Path(net.__file__)),
            "data": digest(Path(arrays.__file__)),
            "calendar": "fit 2020–23, stop 2024, no year crossings",
            "inputs": arrays.INPUTS["train"],
            "labels": arrays.OUTCOMES["train"],
            "radar": arrays.radar_ref("train", full),
            "device": device,
            "torch": str(torch.__version__),
            "columns": list(arrays.CHANNELS),
            "band_weights": [0.15, 0.15, 0.20, 0.50],
            "scores": ["brier5", "brier20", "brier35", "log_loss"],
        },
    )
    data = arrays.Corpus.load(root, "train", full)
    src = tensors(data, device)
    models = {}
    for cfg in configs:
        models[cfg.name] = train_model(folder_path, cfg, method, data, src, device)
        restore(folder_path, cfg.name, models[cfg.name], method)
        torch.mps.empty_cache()
    LOG.info(
        "Training complete %s",
        freeze(folder_path / "receipt.json", {"method": method, "models": models}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("trial")
    p.add_argument("--seeds", nargs="+", type=int, default=[60281])
    p.add_argument(
        "--arms", nargs="+", default=["observed-3", "observed-1", "weather-3", "sky-3"]
    )
    p.add_argument("--radar")
    args = p.parse_args()
    options = [
        Fit(arm.split("-")[0], int(arm.split("-")[1]), seed)
        for seed in args.seeds
        for arm in args.arms
    ]
    fit(args.root, args.trial, options, args.radar)
