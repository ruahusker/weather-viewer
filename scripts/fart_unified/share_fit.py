"""Train relative location forecasts on M5 Metal, without 2025 labels."""

from __future__ import annotations

import argparse
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm.archive import read
from scripts.fart_unified import arrays, share, train

LOG = logging.getLogger(__name__)
BATCH = 128
EPOCHS = 18
PATIENCE = 4


def spec() -> dict:
    return {
        "labels": arrays.OUTCOMES["train"],
        "inputs": arrays.INPUTS["train"],
        "seeds": list(share.SEEDS),
        "levels": list(share.LEVELS),
        "sources": list(share.SOURCES),
        "network": digest(Path(share.__file__)),
        "fit": digest(Path(__file__)),
        "reader": digest(Path(arrays.__file__)),
        "training_api": digest(Path(train.__file__)),
        "hours": [13, 60],
        "train": [2020, 2023],
        "stop": 2024,
        "device": "mps",
    }


@torch.inference_mode()
def validate(model: share.Share, src: tuple, d: arrays.Corpus, ids: np.ndarray) -> dict:
    model.eval()
    rows = []
    for i in range(0, len(ids), BATCH):
        x, y, _ = train.batch(src, ids[i : i + BATCH], "mps")
        rows.append(torch.cat(share.terms(model(x), y, 32), 1))
    return share.selection(torch.cat(rows).cpu().numpy(), d.lead[ids])


def restore(folder: Path, method: str, source: str, seed: int, pin: str) -> share.Share:
    if source not in share.SOURCES or seed not in share.SEEDS:
        raise ValueError("Unknown spatial arm")
    path = folder / f"{source}-{seed}"
    record = read(path / "receipt.json", pin)
    if (
        record["source"] != source
        or record["seed"] != seed
        or record["method"] != method
        or digest(path / "best.pt") != record["weights"]
    ):
        raise ValueError("Changed position fit")
    net = share.Share(source)
    state = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    if not torch.equal(state["enable"], net.enable):
        raise ValueError("Different observations")
    net.load_state_dict(state, strict=True)
    return net.eval()


def fit(
    folder: Path, method: str, source: str, seed: int, d: arrays.Corpus, src: tuple
) -> str:
    path = folder / f"{source}-{seed}"
    path.mkdir(exist_ok=True)
    done = path / "receipt.json"
    if done.exists():
        return digest(done)
    train_ids = np.flatnonzero((d.lead >= 13) & (d.year < 2024))
    valid = np.flatnonzero((d.lead >= 13) & (d.year == 2024))
    if (
        not len(train_ids)
        or not len(valid)
        or np.any(d.year > 2024)
        or not np.all((d.hour[train_ids] + d.lead[train_ids]) < d.hour[valid].min())
    ):
        raise ValueError("Overlapping storm calendars")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = share.Share(source).to("mps", memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.02)
    start = time.monotonic()
    best = 0
    high = -np.inf
    log = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(train_ids)
        lr = 0.00015 + 0.00165 * (0.5 + 0.5 * math.cos(math.pi * (epoch - 1) / EPOCHS))
        for g in opt.param_groups:
            g["lr"] = lr
        history = []
        for i in range(0, len(order), BATCH):
            x, y, h = train.batch(src, order[i : i + BATCH], "mps")
            opt.zero_grad(set_to_none=True)
            z = model(x)
            loss = share.objective(z, y, h)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            history.append(loss.detach())
        row = validate(model, src, d, valid)
        row.update(epoch=epoch, lr=lr, loss=torch.stack(history).mean().item())
        if not np.isfinite([row["loss"], row["gain"]]).all():
            raise ValueError("Non-finite spatial fit")
        log.append(row)
        if row["gain"] > high:
            high = row["gain"]
            best = epoch
            tmp = path / "best.part"
            torch.save(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp
            )
            tmp.replace(path / "best.pt")
        LOG.info(
            "%s-%d epoch %02d gain %.6f late %.6f best %d %.1fs",
            source,
            seed,
            epoch,
            row["gain"],
            row["bands"]["60"][1],
            best,
            time.monotonic() - start,
        )
        if epoch - best >= PATIENCE:
            break
    return freeze(
        done,
        {
            "source": source,
            "seed": seed,
            "method": method,
            "best": best,
            "train": len(train_ids),
            "valid": len(valid),
            "history": log,
            "weights": digest(path / "best.pt"),
        },
    )


def run(root: Path, trial: str) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("M5 required for training")
    torch.set_num_threads(1)
    folder = train.folder(root, trial)
    folder.mkdir(exist_ok=True, parents=True)
    method = freeze(folder / "method.json", spec())
    d = arrays.Corpus.load(root, "train")
    src = train.tensors(d, "mps")
    models = {}
    for seed in share.SEEDS:
        for source in share.SOURCES:
            pin = fit(folder, method, source, seed, d, src)
            restore(folder, method, source, seed, pin)
            torch.mps.empty_cache()
            models[f"{source}-{seed}"] = pin
    LOG.info(
        "Share fit %s",
        freeze(folder / "receipt.json", {"method": method, "models": models}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("trial")
    a = parser.parse_args()
    run(a.root, a.trial)
