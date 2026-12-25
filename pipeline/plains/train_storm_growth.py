"""Fit echo intensity distributions to archived radar observations on Metal.

Oversample rarer convective returns, then correct for those selection odds
in the objective. The loss combines category likelihood and threshold
probability errors, including the cost of a false initiation in clear air.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .accelerator import portable, training_device
from .coverage import ROOT
from .storm_cases import CASES, CONTEXT, sha
from .storm_dates import schedule
from .storm_features import CHANNELS, RADAR_CHANNELS, VERSION
from .storm_model import LEVELS, EchoModel, chances
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
OUT = ROOT / "training" / "storm_growth"
RECIPES = ((72, 0.13, 61073), (96, 0.17, 81185))
STEPS = 9000
BATCH = 4096


def read_cases(
    development: bool, smoke: bool, *, rank: int | None = None
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Read only train or development files. Do not inspect the test cases."""
    directory = CASES
    positions = {}
    if rank is not None:
        from . import storm_spatial

        if development or rank not in (0, 1):
            raise ValueError("Only the first two extra training samples are allowed")
        directory = storm_spatial.directory("train", rank) / f"cases-{VERSION}"
        positions = {
            int(d.strftime("%Y%m%d")): storm_spatial.sites(d)[rank]
            for d, _, _ in storm_spatial.calendar("train")
        }
    context = sha(CONTEXT)
    features, targets = [], []
    seen = hashlib.sha256()
    dates = 0
    leads = np.zeros(12, np.int32)
    for day, issue, h in schedule():
        if day >= 20260101 or (day >= 20250101) != development:
            continue
        src = directory / f"{day}.npz"
        if not src.exists():
            continue
        with np.load(src) as z:
            if (
                int(z["day"]) != day
                or int(z["issue"]) != issue
                or int(z["lead"]) != h
                or int(z["version"]) != VERSION
                or str(z["context"]) != context
                or (rank is not None and str(z["site"]) != positions.get(day))
            ):
                raise ValueError("Incompatible case archive")
            x = z["features"]
            target = z["target"].astype("f")
            valid = np.isfinite(target) & np.isfinite(z["initial"])
            keep = np.flatnonzero(valid.any(1))
            if development and len(keep) > 640:
                keep = np.random.default_rng(day).choice(keep, 640, replace=False)
            if x.shape != (len(target), CHANNELS) or not np.isfinite(x).all():
                raise ValueError("Invalid model inputs")
            y = np.where(valid, np.searchsorted(LEVELS, target, side="right"), -1)
            features.append(x[keep])
            targets.append(y[keep].astype("i1"))
            dates += 1
            seen.update(f"{day} {sha(src)}\n".encode())
            leads[h - 1] += 1
        if smoke and dates >= 15:
            break
    if not smoke and min(leads) < (15 if development else 95):
        raise ValueError(f"Too few independent storm dates by lead {leads}")
    return (
        np.concatenate(features),
        np.concatenate(targets),
        {
            "dates": dates,
            "leads": leads.tolist(),
            "hash": seen.hexdigest(),
            "context": context,
            "rows": sum(map(len, features)),
        },
    )


def expanded_training(smoke: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    """Combine distant radar footprints without counting them as extra dates."""
    groups = [read_cases(False, smoke, rank=rank) for rank in (None, 0, 1)]
    sources = [source for _, _, source in groups]
    if len({s["context"] for s in sources}) != 1 or len({s["hash"] for s in sources}) != 3:
        raise ValueError("Inconsistent or duplicate radar training samples")
    manifest = {
        "sources": sources,
        "cases": sum(s["dates"] for s in sources),
        "rows": sum(s["rows"] for s in sources),
        "leads": np.sum([s["leads"] for s in sources], axis=0).tolist(),
        "context": sources[0]["context"],
        "hash": hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest(),
    }
    return (
        np.concatenate([x for x, _, _ in groups]),
        np.concatenate([y for _, y, _ in groups]),
        manifest,
    )


class Sampler:
    def __init__(self, y: np.ndarray, seed: int) -> None:
        highest = y.max(1)
        self.pool = (
            np.arange(len(y)),
            np.flatnonzero(highest >= 4),
            np.flatnonzero(highest >= 7),
        )
        mix = [BATCH * 3 // 4, BATCH // 8, BATCH // 8]
        for j in (1, 2):
            if not len(self.pool[j]):
                mix[0] += mix[j]
                mix[j] = 0
        self.mix = mix
        odds = np.zeros(len(y), np.float64)
        for group, n in zip(self.pool, mix, strict=True):
            if n:
                odds[group] += n / len(group)
        self.weight = (BATCH / (len(y) * odds)).astype("f")
        self.rng = np.random.default_rng(seed)

    def draw(self) -> tuple[np.ndarray, np.ndarray]:
        ids = np.concatenate(
            [
                p[self.rng.integers(len(p), size=n)]
                for p, n in zip(self.pool, self.mix, strict=True)
                if n
            ]
        )
        return ids, self.weight[ids]


def objective(logits: Tensor, category: Tensor, weight: Tensor) -> Tensor:
    valid = (category >= 0).float() * weight[:, None]
    ce = (
        -logits.log_softmax(-1).gather(-1, category.clamp_min(0)[..., None]).squeeze(-1)
    )
    # Proper losses at 5, 20 and 35 dBZ complement the full intensity distribution.
    p = chances(logits)
    score = ce
    for k, importance in ((1, 1.0), (4, 3.0), (7, 5.0)):
        score = score + importance * (p[..., k - 1] - (category >= k).float()).square()
    return (score * valid).sum() / valid.sum().clamp_min(1)


@torch.inference_mode()
def evaluate(net: EchoModel, x: np.ndarray, y: np.ndarray) -> float:
    """Check candidate weights on CPU, as used by the forecast publisher."""
    cpu = deepcopy(net).cpu().eval()
    losses = []
    for i in range(0, len(x), 16384):
        features = torch.from_numpy(x[i : i + 16384]).float()
        classes = torch.from_numpy(y[i : i + 16384]).long()
        loss = objective(cpu(features), classes, torch.ones(len(features)))
        losses.append((float(loss), len(features)))
    return sum(value * n for value, n in losses) / sum(n for _, n in losses)


def destination(smoke: bool, regularize: bool, expanded: bool = False) -> Path:
    name = "growth-smoke" if smoke else OUT.name
    if expanded:
        if regularize:
            raise ValueError("The expanded radar fit uses the original architecture")
        return OUT.with_name(name + "_expanded")
    return OUT.with_name(name + ("_regular" if regularize else ""))


def fit(smoke: bool = False, regularize: bool = False, expanded: bool = False) -> None:
    device = training_device()
    budget = TrainingBudget()
    steps = 8 if smoke else STEPS
    out = destination(smoke, regularize, expanded)
    out.mkdir(exist_ok=True, parents=True)
    x, y, train = expanded_training(smoke) if expanded else read_cases(False, smoke)
    vx, vy, dev = read_cases(True, smoke)
    if dev["context"] != train["context"]:
        raise ValueError("Training and selection use different contexts")
    LOG.info("Radar training %s, selection %s", train, dev)
    subset = x[
        np.random.default_rng(61022).choice(len(x), min(100000, len(x)), replace=False)
    ].astype("f")
    mu = subset.mean(0)
    scale = 1 / subset.std(0).clip(0.02)
    del subset
    score_file = out / "scores.jsonl"
    checkpoint = 0
    if score_file.exists():
        last = json.loads(score_file.read_text().splitlines()[-1])
        if (
            last["train"] != train
            or last["dev"] != dev
            or last["steps"] != steps * len(RECIPES)
        ):
            raise ValueError("New training archive requires a new job")
        checkpoint = last["step"] // steps
    for k, (width, dropout, seed) in enumerate(RECIPES):
        if k < checkpoint:
            continue
        torch.manual_seed(seed)
        net = EchoModel(width, dropout)
        net.offset.copy_(torch.from_numpy(mu))
        net.scale.copy_(torch.from_numpy(scale))
        if regularize:
            net.perturb = (0.35, 0.6)[k]
            # Remove the two absolute geographical labels from the weather input.
            net.scale[2 * RADAR_CHANNELS + 34 : 2 * RADAR_CHANNELS + 36] = 0
        net = net.to(device)
        net.train()
        shadow = deepcopy(net).requires_grad_(False).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.035)
        sampler = Sampler(y, seed)
        best = float("inf")
        for i in range(1, steps + 1):
            budget.yield_capacity()
            lr = (
                0.002
                * min(1.0, (i + 20) / 250)
                * (0.04 + 0.48 * (1 + math.cos(math.pi * i / steps)))
            )
            opt.param_groups[0]["lr"] = lr
            row, weight = sampler.draw()
            batch = torch.from_numpy(x[row]).to(device, dtype=torch.float32)
            classes = torch.from_numpy(y[row].astype("i8")).to(device)
            opt.zero_grad(set_to_none=True)
            loss = objective(net(batch), classes, torch.from_numpy(weight).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            step = k * steps + i
            total = len(RECIPES) * steps
            if i % 8 == 0:
                with torch.no_grad():
                    for a, b in zip(shadow.parameters(), net.parameters(), strict=True):
                        a.lerp_(b, min(1.0, 8 / min(240, 0.10 * i)))
            if i == 1 or not i % 100 or i == steps:
                LOG.info(
                    "step %d/%d lr %.7f loss %.6f",
                    step,
                    total,
                    lr,
                    float(loss.detach().cpu()),
                )
            if not i % 500 or i == steps:
                error = evaluate(shadow, vx, vy)
                if not np.isfinite(error):
                    raise ValueError("Non-finite development score")
                metadata = {
                    "version": VERSION,
                    "step": step,
                    "steps": total,
                    "device": device.type,
                    "train": train,
                    "dev": dev,
                    "score": error,
                    "member": k + 1,
                    "width": width,
                    "seed": seed,
                    "perturb": net.perturb,
                }
                if error < best:
                    best = error
                    tmp = out / "save.part"
                    torch.save(
                        {"model": portable(shadow.state_dict()), **metadata}, tmp
                    )
                    tmp.replace(out / f"network-{k + 1}.pt")
                with score_file.open("a") as stream:
                    stream.write(json.dumps(metadata, allow_nan=False) + "\n")
                LOG.info("Development step %d score %.6f best %.6f", step, error, best)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--regularize", action="store_true")
    parser.add_argument("--expanded", action="store_true")
    fit(**vars(parser.parse_args()))
