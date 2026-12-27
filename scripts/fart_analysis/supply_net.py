"""Fit an observation-only probability of precipitation echoes with a paired control.

All fitting uses historical FART forecasts paired with 2020-24 measured radar.
The control and the experiment receive identical atmospheric profiles, launch
times, local fields, random initialization and order. Only the extra terms for
water supply, cooling and evaporation change. Never use reserved labels here.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.fart_analysis import supply
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import spatial_fit as fit
from scripts.fart_moisture import spatial_net as net
from scripts.fart_moisture import spatial_score as score

LOG = logging.getLogger(__name__)
BATCH = 64
EPOCHS = 14
SEEDS = (4207, 5857, 6491)
MODES = ("water", "control")
TASKS = (0.65, 2.5, 2.5, 3.0, 0.18, 0.65, 0.45, 0.55)
DILATIONS = (1, 2, 3)
WIDTH = len(supply.BASE) + supply.COUNT


class Water(net.EchoField):
    def __init__(self, mode: str) -> None:
        if mode not in MODES or sum(DILATIONS) != supply.MARGIN:
            raise ValueError("Unrecognized conditioning")
        super().__init__("field_path")
        self.mode = mode
        self.encoder = nn.Sequential(nn.Conv2d(WIDTH, net.WIDTH, 1), nn.SiLU())
        self.body = nn.Sequential(*(net.Mixing(d, True) for d in DILATIONS))
        keep = torch.ones((1, WIDTH, 1, 1))
        if mode == "control":
            keep[:, len(supply.BASE) :] = 0
        self.register_buffer("keep", keep, persistent=False)

    def forward(
        self, context: torch.Tensor, local: torch.Tensor, travel: torch.Tensor
    ) -> torch.Tensor:
        x = self.body(self.encoder(context * self.keep))
        return self.reader(torch.cat((x, local, travel), 1))


def inputs(profile: np.ndarray, extra: np.ndarray) -> np.ndarray:
    v = profile[:, supply.INSET, supply.INSET]
    if extra.shape != (*v.shape[:-1], supply.COUNT):
        raise ValueError("Physics fields are misaligned")
    out = np.empty((*v.shape[:-1], WIDTH), "f2")
    out[..., : len(supply.BASE)] = np.take(v, supply.BASE, axis=-1)
    out[..., len(supply.BASE) :] = extra
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite weather input")
    return out


def dataset(root: Path, split: str) -> fit.Cases:
    d = fit.read(root.parent / "context", split)
    folder = root / "supply" / split
    table = json.loads((folder / "inventory.json").read_text())
    if (
        table["source"] != list(fit.RECORDS[split])
        or table["implementation"] != digest(Path(supply.__file__))
        or table["count"] != len(d)
    ):
        raise ValueError("Incompatible supply file")
    a = np.empty((len(d), 37, 37, WIDTH), "f2")
    at = 0
    for name, sha in sorted(table["files"].items()):
        p = folder / f"{name}.npy"
        if sha != digest(p):
            raise ValueError(f"Changed data {p}")
        x = np.load(p, allow_pickle=False)
        s = slice(at, at + len(x))
        if not np.all(d.names[s] == name):
            raise ValueError("Station alignment")
        a[s] = inputs(d.profile[s], x)
        at += len(x)
    if at != len(d):
        raise ValueError("Case alignment")
    d.profile = a
    return d


def metadata(root: Path, mode: str, seed: int) -> dict:
    return {
        "code": {
            **fit.code(),
            "supply.py": digest(Path(supply.__file__)),
            "supply_net.py": digest(Path(__file__)),
        },
        "seed": seed,
        "mode": mode,
        "data": fit.RECORDS["train"][1],
        "supply": digest(root / "supply/train/inventory.json"),
        "epochs": EPOCHS,
        "tasks": list(TASKS),
        "batch": BATCH,
    }


def train(d: fit.Cases, mode: str, seed: int, device: str) -> tuple[dict, list]:
    if d.split != "train" or d.digest != fit.RECORDS["train"][1]:
        raise ValueError("Restricted to training rows")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Water(mode).to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=EPOCHS, eta_min=0.00025
    )
    tasks = torch.tensor(TASKS, device=device).view(1, -1, 1, 1)
    history = []
    start = time.monotonic()
    for epoch in range(EPOCHS):
        total = torch.zeros((), device=device)
        order = rng.permutation(len(d))
        for j in range(0, len(d), BATCH):
            i = order[j : j + BATCH]
            y = fit.tensor(d.labels[i], device)
            w = fit.tensor(d.weight[i], device) / 25
            opt.zero_grad(set_to_none=True)
            logits = model(*d.batch(i, device))
            err = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            loss = (err * w * tasks).sum() / w.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.detach() * len(i)
        schedule.step()
        history.append(float(total.item() / len(d)))
        if not np.isfinite(history[-1]):
            raise RuntimeError("Invalid loss")
        LOG.info(
            "%s %d epoch %d loss %.6f %.1fs",
            mode,
            seed,
            epoch + 1,
            history[-1],
            time.monotonic() - start,
        )
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}, history


def weights(root: Path, mode: str, seed: int) -> tuple[dict, str]:
    f = root / "supply" / f"{mode}-{seed}.pt"
    info = json.loads(f.with_suffix(".json").read_bytes())
    key = digest(f)
    if key != info["sha256"] or info["parameters"] != metadata(root, mode, seed):
        raise ValueError(f"Changed fit {f}")
    return torch.load(f, map_location="cpu", weights_only=True), key


def run(root: Path, device: str) -> None:
    d = dataset(root, "train")
    for seed in SEEDS:
        for mode in MODES:
            f = root / "supply" / f"{mode}-{seed}.pt"
            if f.exists():
                weights(root, mode, seed)
                continue
            spec = metadata(root, mode, seed)
            state, history = train(d, mode, seed, device)
            tmp = f.with_suffix(".part")
            torch.save(state, tmp)
            sha = digest(tmp)
            freeze(
                f.with_suffix(".json"),
                {"parameters": spec, "history": history, "sha256": sha},
            )
            tmp.replace(f)


def load(root: Path, mode: str, device: str) -> tuple[list, dict]:
    models, saved = [], {}
    for seed in SEEDS:
        state, key = weights(root, mode, seed)
        model = Water(mode)
        model.load_state_dict(state)
        models.append(
            model.eval()
            .requires_grad_(False)
            .to(device=device, memory_format=torch.channels_last)
        )
        saved[str(seed)] = key
    return models, saved


def dev(root: Path, device: str) -> None:
    d = dataset(root, "dev")
    report = {}
    for mode in MODES:
        models, saved = load(root, mode, device)
        p = np.empty(d.labels.shape, "f")
        for j in range(0, len(d), BATCH):
            s = slice(j, j + BATCH)
            p[s] = score.probability(models, d.batch(s, device))
        metrics = {}
        for start, end in [(13, 35), (36, 60), (13, 60)]:
            mask = (d.index[:, 1] >= start) & (d.index[:, 1] <= end)
            m = score.scores(p[mask], d.labels[mask], d.weight[mask])
            metrics[str((start, end))] = m
            LOG.info("%s %d-%d %d 20dBZ %s", mode, start, end, mask.sum(), m["cover20"])
        report[mode] = {"models": saved, "metrics": metrics}
        np.save(root / "supply" / f"dev-{mode}.npy", p.astype("f2"))
    LOG.info("Supply performance %s", freeze(root / "supply/scores.json", report))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--device", default="mps", choices=("mps", "cpu"))
    p.add_argument("--score-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    if not a.score_only:
        run(a.root, a.device)
    dev(a.root, a.device)
