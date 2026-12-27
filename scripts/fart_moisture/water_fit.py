"""Controlled tests of how much GOES vapor channels add to FART at F01–12.

Use identical training points, minibatches, seeds and hidden dimensions.
Evaluate cloud information both with issue-time radar and in its absence.
The two logits represent a 20 dBZ exceedance and 35 conditional on 20.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.plains.echo_examples import COAST
from pipeline.plains.storm_dates import schedule
from scripts.fart_moisture.water_matrix import VERSION

LOG = logging.getLogger(__name__)
SOURCES = ("weather", "infrared", "middle", "all")
SEEDS = (355, 1515, 7821)
PARTS = {
    "train": (2020, 2021, 2022, 2023, 2024),
    "dev": (2025,),
    "check": (2026,),
    "smoke": (2020,),
}
DAYS = {"train": 1718, "dev": 357, "check": 346, "smoke": 270}
WIDTH = 64
BATCH = 16384
EPOCHS = 7
COLUMNS = 153
LAYOUT = 185
CONTEXT = "7fdaa58d1ca95fb89739d562af206e91db7539296a916300f3e6ac7c35ef379a"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(x: np.ndarray, source: str, radar: bool) -> np.ndarray:
    """All arms have equal size. No indirect path through cloud tracking."""
    if x.ndim != 2 or x.shape[1] != LAYOUT or source not in SOURCES:
        raise ValueError("Unknown instrument design")
    out = np.zeros((len(x), COLUMNS), dtype=x.dtype)
    out[:, :42] = x[:, :42]
    if radar:
        out[:, 42:97] = x[:, 42:97]
    if source == "infrared":
        out[:, 97:129] = x[:, 97:129]
    if source in ("middle", "all"):
        out[:, 97:129] = x[:, 129:161]
    if source == "all":
        out[:, 129:] = x[:, 161:]
    return out


@dataclass
class Cases:
    group: str
    x: np.ndarray
    y: np.ndarray
    meta: dict
    fingerprint: str

    def tensors(
        self, device: str
    ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
        if self.group not in ("smoke", "train"):
            raise ValueError("Train only on earlier years")
        center = self.x.mean(0, dtype=float).astype("f")
        squared = np.zeros(len(center), float)
        for j in range(0, len(self.x), 65536):
            squared += ((self.x[j : j + 65536] - center) ** 2).sum(0, dtype=float)
        scale = np.sqrt(squared / len(self.x)).clip(1e-3).astype("f")
        expanded = np.empty(self.x.shape, "f")
        for j in range(0, len(expanded), 65536):
            a = slice(j, j + 65536)
            expanded[a] = np.clip((self.x[a] - center) / scale, -6, 6)
        if not np.isfinite(expanded).all():
            raise ValueError("Invalid normalized weather")
        return (
            torch.from_numpy(expanded).to(device),
            torch.from_numpy(self.y).to(device),
            center,
            scale,
        )


def load(folder: Path, group: str) -> Cases:
    calendar = {int(day): (int(init), int(h)) for day, init, h in schedule()}
    paths = sorted(p for year in PARTS[group] for p in folder.glob(f"{year}*.npz"))
    if len(paths) != DAYS[group] or len({p.stem for p in paths}) != len(paths):
        raise ValueError(f"Expected {DAYS[group]} {group} dates, found {len(paths)}")
    h = hashlib.sha256()
    data = []
    flags = []
    meta = {
        k: []
        for k in (
            "valid",
            "lead",
            "coast",
            "available",
            "timely",
            "initial",
            "day",
            "site",
        )
    }
    for path in paths:
        h.update(sha(path).encode())
        with np.load(path, allow_pickle=False) as z:
            day = int(z["day"])
            issue, lead = int(z["issue"]), int(z["lead"])
            if (
                str(day) != path.stem
                or int(z["version"]) != VERSION
                or str(z["context"]) != CONTEXT
                or not 1 <= lead <= 12
                or calendar.get(day) != (issue, lead)
                or (
                    group != "smoke"
                    and int(str(np.datetime64(issue + lead, "h"))[:4])
                    not in PARTS[group]
                )
            ):
                raise ValueError(f"Invalid forecast calendar or context {day}")
            x, y = z["x"], z["y"]
            if (
                x.shape != (len(y), LAYOUT)
                or not np.isfinite(x).all()
                or np.isinf(y).any()
            ):
                raise ValueError(f"Unexpected features {day}")
            use = np.isfinite(y)
            if not use.any():
                continue
            a = x[use]
            data.append(a)
            flags.append((y[use, None] >= np.array([20.0, 35.0])).astype("f"))
            site = z["sites"][use]
            for k, v, d in (
                ("day", day, "i4"),
                ("lead", lead, "i1"),
                ("valid", issue + lead, "i4"),
                ("available", bool(str(z["extra"])), "?"),
                ("timely", bool(z["timely"]), "?"),
            ):
                meta[k].append(np.full(len(a), v, d))
            meta["site"].append(site)
            meta["coast"].append(np.isin(site, np.asarray(COAST, "S3")))
            meta["initial"].append(
                np.where(a[:, 43] > 0.5, a[:, 42] >= 20, -1).astype("i1")
            )
    result = Cases(
        group,
        np.vstack(data),
        np.vstack(flags),
        {k: np.concatenate(v) for k, v in meta.items()},
        h.hexdigest(),
    )
    LOG.info(
        "%s %d dates %d rows %s", group, len(paths), len(result.y), result.fingerprint
    )
    return result


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(COLUMNS, WIDTH),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(WIDTH, WIDTH // 2),
            nn.SiLU(),
            nn.Linear(WIDTH // 2, 2),
        )
        with torch.no_grad():
            self.layers[-1].bias.copy_(torch.tensor([-3.0, -1.8]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

    def loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        v = F.binary_cross_entropy_with_logits(self(x), y, reduction="none")
        return (v[:, 0] + v[:, 1] * y[:, 0]).mean()

    def forecast(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(self(x))
        return torch.stack((p[:, 0], p[:, 0] * p[:, 1]), dim=1)


def fitted_name(source: str, radar: bool) -> str:
    return ("radar-" if radar else "open-") + source


def fit_arm(
    x: torch.Tensor,
    y: torch.Tensor,
    source: str,
    radar: bool,
    epochs: int,
    seeds: tuple[int, ...],
) -> tuple[list, list]:
    # Layout projection is a fixed gather. Every withheld channel is replaced
    # by constant zero, including all missing-data indicators of the source.
    indices = select(np.arange(1, LAYOUT + 1, dtype="i4")[None], source, radar)[0]
    chosen = torch.as_tensor((indices - 1).clip(0).astype("int64"), device=x.device)
    mask = torch.as_tensor((indices > 0).astype("f"), device=x.device)
    pairs = x.index_select(1, chosen) * mask
    saved = []
    all_losses = []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = Model().to(x.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.003)
        start = time.monotonic()
        losses = []
        for epoch in range(epochs):
            total = torch.zeros((), device=x.device)
            for g in optimizer.param_groups:
                g["lr"] = 0.002 * (
                    0.15 + 0.85 * np.cos(np.pi * epoch / (2 * epochs)) ** 2
                )
            order = torch.from_numpy(rng.permutation(len(y))).to(x.device)
            for j in range(0, len(order), BATCH):
                idx = order[j : j + BATCH]
                optimizer.zero_grad(set_to_none=True)
                cost = model.loss(pairs.index_select(0, idx), y.index_select(0, idx))
                cost.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
                total += cost.detach() * len(idx)
            score = total.item() / len(order)
            if not np.isfinite(score):
                raise ValueError("Training diverged")
            losses.append(score)
            LOG.info(
                "%s seed %d epoch %d %.6f %.1fs",
                fitted_name(source, radar),
                seed,
                epoch + 1,
                score,
                time.monotonic() - start,
            )
        saved.append(model.cpu().eval().state_dict())
        all_losses.append(losses)
    return saved, all_losses


def fit(root: Path, group: str, device: str) -> None:
    train = load(root / "matrix", group)
    dest = root / ("fits" if group == "train" else "smoke")
    dest.mkdir(exist_ok=True)
    x, y, center, scale = train.tensors(device)
    seeds, epochs = (SEEDS, EPOCHS) if group == "train" else (SEEDS[:1], 2)
    for radar in (True, False):
        for source in SOURCES:
            path = dest / (fitted_name(source, radar) + ".pt")
            info = {
                "source": source,
                "radar": radar,
                "epochs": epochs,
                "seeds": list(seeds),
                "group": group,
                "version": VERSION,
                "training": train.fingerprint,
                "rows": len(y),
            }
            if path.exists():
                prev = json.loads(path.with_suffix(".json").read_text())
                if prev["digest"] != sha(path) or prev["architecture"] != info:
                    raise ValueError("Stale model or training data")
                continue
            saved, log = fit_arm(x, y, source, radar, epochs, seeds)
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as f:
                torch.save(
                    {
                        "state": saved,
                        "center": torch.from_numpy(center),
                        "scale": torch.from_numpy(scale),
                        "info": info,
                    },
                    f,
                )
            tmp.replace(path)
            path.with_suffix(".json").write_text(
                json.dumps(
                    {"digest": sha(path), "loss": log, "architecture": info}, indent=1
                )
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--group", choices=["train", "smoke"], default="train")
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = p.parse_args()
    torch.set_num_threads(3)
    fit(args.root, args.group, args.device)
