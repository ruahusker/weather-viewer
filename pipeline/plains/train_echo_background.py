"""Train the radar-independent part of the observation-only reflectivity forecast."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from copy import deepcopy

import numpy as np
import torch

from . import echo_environment as env
from .accelerator import portable, training_device
from .coverage import EXTENDED, ROOT
from .echo_background import STEPS, VERSION, WIDTHS, Background
from .echo_examples import COAST, STORE, section
from .storm_cases import CONTEXT, sha
from .storm_dates import schedule
from .storm_model import LEVELS
from .train_storm_growth import Sampler, objective
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
OUT = ROOT / "training" / "echo_continental_v3"
RECIPES = ((WIDTHS[0], 0.12, 0.13, 38142), (WIDTHS[1], 0.17, 0.22, 89772))


def read(split: str, pilot: bool) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit and select using disjoint dates and no reserved coastal site targets."""
    if split not in ("train", "development"):
        raise ValueError("Training cannot read independent verification")
    context = sha(CONTEXT)
    signature = hashlib.sha256()
    count = np.zeros(12, int)
    xlist, ylist = [], []
    sites = set()
    for day, issue, h in schedule():
        if section(day) != split:
            continue
        path = STORE / ("expanded" if split == "train" else split) / f"{day}.npz"
        if not path.is_file():
            continue
        with np.load(path) as z:
            if (
                int(z["version"]) != env.VERSION
                or int(z["day"]) != day
                or int(z["issue"]) != issue
                or int(z["lead"]) != h
                or str(z["context"]) != context
                or set(z["sites"]).intersection(COAST)
            ):
                raise ValueError(f"Unexpected predictor source {path}")
            x, y = z["x"], z["y"]
            if (
                x.shape != (len(y), env.CHANNELS)
                or not np.isfinite(x).all()
                or len(y) != sum(z["sizes"])
                or y.shape[1] != 3
            ):
                raise ValueError("Invalid background sample")
            # Limit development cost at the same dates without selecting on rain.
            if split == "development" and len(x) > 640:
                ids = np.random.default_rng(day + 4827).choice(len(x), 640, replace=False)
                x, y = x[ids], y[ids]
            valid = np.isfinite(y)
            selected = valid.any(1)
            classes = np.where(valid, np.searchsorted(LEVELS, y, side="right"), -1)
            xlist.append(x if selected.all() else x[selected])
            ylist.append(classes[selected].astype("i1"))
            sites.update(map(str, z["sites"]))
        count[h - 1] += 1
        signature.update(f"{day} {sha(path)}\n".encode())
    if not xlist or not pilot and count.min() < (95 if split == "train" else 18):
        raise ValueError(f"Too few usable dates in {split} {count}")
    info = {
        "context": context,
        "hash": signature.hexdigest(),
        "leads": count.tolist(),
        "days": int(count.sum()),
        "sites": len(sites),
        "rows": sum(map(len, xlist)),
    }
    return np.vstack(xlist), np.vstack(ylist), info


def joint_loss(
    net: Background, x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Give the air-only fallback an explicit proper loss on the same examples."""
    joint, air = net.components(x)
    return (
        0.45 * objective(joint, y, weight)
        + 0.15 * objective(air, y, weight)
        + 0.40 * objective(net.from_clouds(x), y, weight)
    )


@torch.inference_mode()
def evaluate(net: Background, x: np.ndarray, y: np.ndarray) -> float:
    cpu = deepcopy(net).cpu().eval()
    total = 0.0
    for i in range(0, len(x), 16384):
        batch = torch.from_numpy(x[i : i + 16384]).float()
        classes = torch.from_numpy(y[i : i + 16384]).long()
        total += float(joint_loss(cpu, batch, classes, torch.ones(len(batch)))) * len(batch)
    return total / len(x)


def fit(pilot: bool = False) -> None:
    """Select an exponential moving average on later dates, then freeze it."""
    if not EXTENDED:
        raise ValueError("The background must use the extended forecast grid")
    device = training_device()
    budget = TrainingBudget()
    steps = 1200 if pilot else STEPS
    recipes = RECIPES[:1] if pilot else RECIPES
    total = steps * len(recipes)
    out = OUT.with_name("echo_continental_v3_pilot") if pilot else OUT
    out.mkdir(exist_ok=True, parents=True)
    x, y, train = read("train", pilot)
    vx, vy, dev = read("development", pilot)
    if dev["context"] != train["context"]:
        raise ValueError("Training and selection use different contexts")
    LOG.info("Background training %s, selection %s", train, dev)
    subset = x[
        np.random.default_rng(38142).choice(len(x), min(100000, len(x)), replace=False), : env.AIR
    ].astype("f")
    mu = subset.mean(0)
    scale = 1 / subset.std(0).clip(0.02)
    del subset
    score_file = out / "scores.jsonl"
    scores = []
    if score_file.exists():
        scores = [json.loads(line) for line in score_file.read_text().splitlines()]
        if any(
            s["train"] != train
            or s["dev"] != dev
            or s["steps"] != total
            or s["version"] != VERSION
            or s.get("feature_version") != env.VERSION
            for s in scores
        ):
            raise ValueError("A changed set of cases requires a separate training directory")
    for k, (width, dropout, noise, seed) in enumerate(recipes):
        saved = out / f"network-{k + 1}.pt"
        if saved.is_file() and any(s["step"] == (k + 1) * steps for s in scores):
            continue
        # Retry an interrupted member from its initial seed.
        scores = [s for s in scores if s["member"] <= k]
        torch.manual_seed(seed)
        net = Background(width, dropout, noise)
        net.center.copy_(torch.from_numpy(mu))
        net.scale.copy_(torch.from_numpy(scale))
        if k:
            # Withhold the absolute elevation and latitude from the second member.
            net.scale[34:36] = 0
        net = net.to(device).train()
        shadow = deepcopy(net).requires_grad_(False).eval()
        opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.035)
        sampler = Sampler(y, seed)
        best = float("inf")
        for i in range(1, steps + 1):
            budget.yield_capacity()
            lr = (
                0.002
                * min(1.0, (i + 20) / 200)
                * (0.04 + 0.48 * (1 + math.cos(math.pi * i / steps)))
            )
            opt.param_groups[0]["lr"] = lr
            row, weight = sampler.draw()
            batch = torch.from_numpy(x[row]).to(device, dtype=torch.float32)
            classes = torch.from_numpy(y[row].astype("i8")).to(device)
            opt.zero_grad(set_to_none=True)
            loss = joint_loss(net, batch, classes, torch.from_numpy(weight).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            step = k * steps + i
            if not i % 8:
                with torch.no_grad():
                    for a, b in zip(shadow.parameters(), net.parameters(), strict=True):
                        a.lerp_(b, min(1.0, 8 / min(240, 0.10 * i)))
            if i == 1 or not i % 100 or i == steps:
                LOG.info(
                    "step %d/%d lr %.7f loss %.6f", step, total, lr, float(loss.detach().cpu())
                )
            if not i % (300 if pilot else 600) or i == steps:
                error = evaluate(shadow, vx, vy)
                if not np.isfinite(error):
                    raise ValueError("Non-finite development score")
                metadata = {
                    "version": VERSION,
                    "feature_version": env.VERSION,
                    "step": step,
                    "steps": total,
                    "device": device.type,
                    "train": train,
                    "dev": dev,
                    "score": error,
                    "member": k + 1,
                    "width": width,
                    "seed": seed,
                    "noise": noise,
                    "dropout": dropout,
                }
                if error < best:
                    best = error
                    tmp = saved.with_suffix(".part")
                    torch.save({"model": portable(shadow.state_dict()), **metadata}, tmp)
                    tmp.replace(saved)
                scores.append(metadata)
                tmp = score_file.with_suffix(".part")
                tmp.write_text("".join(json.dumps(s, allow_nan=False) + "\n" for s in scores))
                tmp.replace(score_file)
                LOG.info("Development step %d score %.6f best %.6f", step, error, best)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    fit(**vars(parser.parse_args()))
