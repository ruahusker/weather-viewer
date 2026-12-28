"""M1 training on the 2024 native physics calendar. No 2025 inputs here."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import lift_data as data
from scripts.fart_unified import lift_net as net

LOG = logging.getLogger(__name__)
TRAIN = "f6e4e7f93ae44cbd1285845cc02cf2b036c837a3a600455424ae3be19d4aa026"
DEVICE = "mps"
LR = 0.0015
BATCH = 96
EPOCHS = 12
PATIENCE = 3


def home(root: Path) -> Path:
    return root / "unified" / "native-lift" / "models"


def policy() -> dict:
    return {
        "code": digest(Path(__file__)),
        "network": digest(Path(net.__file__)),
        "train": TRAIN,
        "inputs": data.method("extra"),
        "device": DEVICE,
        "torch": str(torch.__version__),
        "batch": BATCH,
        "lr": LR,
        "max": EPOCHS,
        "patience": PATIENCE,
        "arms": list(net.ARMS),
        "seeds": list(net.SEEDS),
        "labels": list(net.LABELS),
        "weight": net.RANK,
    }


@dataclass
class Examples:
    t: np.ndarray
    h: np.ndarray
    x: np.ndarray
    y: np.ndarray

    @classmethod
    def read(cls, root: Path) -> Examples:
        reader = data.Reader(root, "extra", TRAIN)
        n = len(reader.issues) * data.N
        clock = np.empty(n, dtype="i8")
        leads = np.empty_like(clock)
        z = np.empty((n, 32, 32, data.TOTAL), "f2")
        counts = np.empty((n, 32, 32, 6), "u1")
        for j, t in enumerate(reader.issues):
            use = slice(data.N * j, data.N * (j + 1))
            s, h, x = reader.read(t)
            a, b, y = reader.read(t, True)
            if not np.array_equal(s, a) or not np.array_equal(h, b):
                raise ValueError("Forecast and measured dates differ")
            z[use] = x
            counts[use] = y
            clock[use] = t
            leads[use] = h
        net.split(clock, 0)
        return cls(clock, leads, z, counts)


def batch(
    x: torch.Tensor, y: torch.Tensor, ids: np.ndarray, draw: tuple, device: str = DEVICE
) -> tuple:
    rows = torch.from_numpy(ids)
    p, m = draw
    return (
        x.index_select(0, rows)
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2),
        y.index_select(0, rows)
        .to(device=device, dtype=torch.float32)
        .permute(0, 3, 1, 2),
        torch.from_numpy(p).to(device),
        torch.from_numpy(m).to(device),
    )


@torch.inference_mode()
def assess(
    model: net.Detector,
    x: torch.Tensor,
    y: torch.Tensor,
    valid: np.ndarray,
    samples: tuple,
    h: np.ndarray,
) -> dict:
    model.eval()
    stats = []
    for k in range(0, len(valid), BATCH):
        a = slice(k, k + BATCH)
        v, t, p, m = batch(x, y, valid[a], (samples[0][a], samples[1][a]))
        stats.append(net.counts(model(v), t, p, m))
    return net.selection(torch.cat(stats).cpu().numpy(), h[valid])


def key(arm: str, fold: int) -> str:
    if arm not in net.ARMS or fold not in range(len(net.SEEDS)):
        raise ValueError("Invalid model identifier")
    return f"{arm}-{fold}"


def verify(path: Path, sig: str, name: str, pin: str) -> dict:
    d = path / name
    r = archive.read(d / "receipt.json", pin)
    if (
        r["name"] != name
        or r["method"] != sig
        or digest(d / "weights.pt") != r["weights"]
        or len(r["history"]) != r["stop"] + 1
        or r["best"] != int(np.argmin([u["objective"] for u in r["history"]]))
    ):
        raise ValueError("Changed model or epoch")
    return r


def fit(
    path: Path,
    sig: str,
    ex: Examples,
    x: torch.Tensor,
    y: torch.Tensor,
    arm: str,
    fold: int,
) -> str:
    name = key(arm, fold)
    d = path / name
    d.mkdir(exist_ok=True)
    card = d / "receipt.json"
    if card.is_file():
        pin = digest(card)
        verify(path, sig, name, pin)
        return pin
    seed = net.SEEDS[fold]
    tr, valid = net.split(ex.t, fold)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    model = net.Detector(arm).to(device=DEVICE, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=0.001, foreach=False
    )
    samples = net.pairs(ex.y[valid], np.random.default_rng(seed + 100))
    history = []
    best = 0
    start = time.monotonic()
    for epoch in range(EPOCHS + 1):
        if shutil.disk_usage(path).free < 20 * 2**30:
            raise RuntimeError("M1 reserve")
        if epoch:
            model.train()
            draw = rng.permutation(tr)
            losses = []
            for i in range(0, len(draw), BATCH):
                ids = draw[i : i + BATCH]
                z, t, p, m = batch(x, y, ids, net.pairs(ex.y[ids], rng))
                optimizer.zero_grad(set_to_none=True)
                score = net.objective(net.counts(model(z), t, p, m), arm)
                score.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, foreach=False)
                optimizer.step()
                losses.append(score.detach())
            if not torch.isfinite(torch.stack(losses)).all().item():
                raise FloatingPointError("Invalid fit")
        record = assess(model, x, y, valid, samples, ex.h)
        if not history or record["objective"] < history[best]["objective"]:
            best = epoch
            state = {
                k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
            }
            torch.save(state, d / "weights.part")
            (d / "weights.part").replace(d / "weights.pt")
        history.append(record)
        LOG.info(
            "%s epoch %d selection %.7f late dry %.7f onset %.7f best %d %.1fs",
            name,
            epoch,
            record["objective"],
            *record["late"]["brier"][:2],
            best,
            time.monotonic() - start,
        )
        if epoch - best >= PATIENCE:
            break
    return freeze(
        card,
        {
            "method": sig,
            "name": name,
            "seed": seed,
            "fold": fold,
            "arm": arm,
            "history": history,
            "best": best,
            "stop": epoch,
            "weights": digest(d / "weights.pt"),
            "train": np.unique(ex.t[tr]).tolist(),
            "hold": np.unique(ex.t[valid]).tolist(),
        },
    )


def run(root: Path) -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError("Needs MPS")
    torch.set_num_threads(1)
    h = home(root)
    h.mkdir(exist_ok=True)
    sig = freeze(h / "method.json", policy())
    ex = Examples.read(root)
    y = torch.from_numpy(ex.y)
    results = {}
    for arm in net.ARMS:
        x = torch.from_numpy(net.inputs(ex.x, arm))
        for fold in range(len(net.SEEDS)):
            results[key(arm, fold)] = fit(h, sig, ex, x, y, arm, fold)
        del x
    LOG.info(
        "Calibrated checkpoints %s",
        freeze(h / "receipt.json", {"method": sig, "models": results}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
