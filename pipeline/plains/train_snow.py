"""Check snow-depth performance against persistence of the latest local depth."""

from __future__ import annotations

import argparse
import json
import logging
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from . import ground
from .accelerator import training_device
from .coverage import HORIZON, NATIONAL
from .evaluation import average, reliability
from .interpolation import SURFACE_PROJECTION
from .snow_cases import BLOCK, SAMPLE
from .snowpack import PRODUCTS, VERSION, Snow, SnowNet
from .training import TrainingBudget, site_signature
from .verification import binary_scores

LOG = logging.getLogger(__name__)
BANDS = ((0, 3), (4, 12), (13, 24), (25, 36), (37, 48)) + (((49, 60),) if NATIONAL else ())


class Cases:
    def __init__(self, path: Path, mode: str, selection: bool = False) -> None:
        meta = json.loads((path / "cases.json").read_text())
        if (
            meta["version"] != VERSION
            or meta["mode"] != mode
            or meta["selection"] != selection
            or meta["projection"] != SURFACE_PROJECTION
            or meta["inventory"] != site_signature()
            or meta["ground"] != ground.VERSION
            or meta["sites"] != ground.inventory()[2]
            or (not selection and meta["start"] < meta["trained_until"])
        ):
            raise ValueError("Incompatible snow depth samples")
        self.meta = meta
        self.blocks = []
        for first in range(meta["start"] + 48, meta["end"] - HORIZON, BLOCK):
            last = min(first + BLOCK, meta["end"] - HORIZON)
            if first + (meta["start"] + 48 - first) % meta["stride"] >= last:
                continue
            block = np.load(path / f"{first}.npy", allow_pickle=False, mmap_mode="r")
            if (
                block.ndim != 1
                or block.dtype != SAMPLE
                or not len(block)
                or block["start"].min() < first
                or block["start"].max() >= last
                or block["lead"].min() < 0
                or block["lead"].max() > HORIZON
            ):
                raise ValueError("Invalid snow depth verification period")
            self.blocks.append(block)
        self.count = sum(len(block) for block in self.blocks)
        if self.count < 10000:
            raise ValueError("Insufficient snow depth data")
        self.share = np.asarray([len(block) / self.count for block in self.blocks])

    def sample(self, rng: np.random.Generator, groups: int, size: int) -> np.ndarray:
        indices = rng.choice(len(self.share), groups, p=self.share)
        return np.concatenate(
            [self.blocks[i][rng.integers(len(self.blocks[i]), size=size)] for i in indices]
        )


def prepare(rows: np.ndarray) -> tuple[Tensor, Tensor]:
    return torch.from_numpy(rows["x"].astype(np.float32)), torch.from_numpy(rows["truth"].copy())


def loss(p: Tensor, observed: Tensor) -> Tensor:
    depth, prob = p.unbind(-1)
    target = observed.clamp_max(60)
    # Both the deviance and squared error target a conditional mean. The
    # extra event loss trains the probability of at least one inch.
    mean = depth.clamp_min(1e-5)
    dev = mean - target * mean.log()
    bce = F.binary_cross_entropy(prob.clamp(1e-6, 1 - 1e-6), (observed >= 1).float())
    return (
        dev.mean() + 0.08 * (depth - target).square().mean() + 1.2 * bce + torch.relu(prob - depth).mean()
    )


def optimize(training: Cases, dev: Cases, steps: int, seed: int) -> tuple[SnowNet, int]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x, _ = prepare(training.sample(rng, 640, 256))
    val, actual = prepare(dev.sample(rng, 640, 256))
    net = SnowNet(x.size(1))
    net.center.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(0.005))
    target_device = training_device()
    net.to(target_device)
    val, actual = val.to(target_device), actual.to(target_device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0019, weight_decay=0.025)
    best = float("inf")
    state = None
    budget = TrainingBudget()
    for i in range(1, steps + 1):
        budget.yield_capacity()
        data, y = prepare(training.sample(rng, 24, 80))
        data, y = data.to(target_device), y.to(target_device)
        opt.param_groups[0]["lr"] = (
            0.002 * min(1, (i + 10) / 125) * (0.55 + 0.45 * np.cos(i * np.pi / steps))
        )
        net.train()
        opt.zero_grad(set_to_none=True)
        score = loss(net(data), y)
        score.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if i == 1 or i == steps or i % max(100, steps // 20) == 0:
            net.eval()
            with torch.inference_mode():
                check = float(loss(net(val), actual))
            if check < best:
                best, at = check, i
                state = deepcopy(net.state_dict())
            LOG.info("%d/%d dev %.5f best %.5f at %d", i, steps, check, best, at)
    if state is None:
        raise ValueError("Missing snow parameters")
    net.load_state_dict(state)
    return net.cpu().eval(), at


def score(cases: Cases, net: Snow) -> dict:
    pieces = []
    for rows in cases.blocks:
        before = rows["x"][:, [0, 2]].astype(np.float32)
        after = net.predict(rows["x"])
        pieces.append(np.column_stack([rows["lead"], rows["truth"], before, after, rows["start"] // 168]))
    lead, truth, prior, area, depth, prob, weeks = np.concatenate(pieces).T
    result = {}
    for left, right in (*BANDS, (0, HORIZON)):
        keep = (lead >= left) & (lead <= right)
        if not keep.any():
            raise ValueError("No reports for snow-depth verification")
        obs, baseline, prediction = truth[keep], prior[keep], depth[keep]
        snow = obs >= 1
        storm = snow | (baseline >= 1)
        p = prob[keep]
        skill = binary_scores(p, snow)
        skill.update(cover_brier=average((area[keep] - snow) ** 2), reliability=reliability(p, snow))
        events = weeks[keep][snow]
        roll = (prediction - obs) ** 2 - (baseline - obs) ** 2
        _, idx = np.unique(weeks[keep], return_inverse=True)
        wins = np.bincount(idx, weights=roll) < 0
        active = np.bincount(idx, weights=snow) >= 25
        result[f"{left}-{right}"] = {
            "n": len(obs),
            "snow": int(snow.sum()),
            "snow_weeks": len(np.unique(events)),
            "active_weeks": int(active.sum()),
            "improved_weeks": int((wins & active).sum()),
            "observed": average(obs),
            "predicted": average(prediction),
            "previous": average(baseline),
            "mae": average(np.abs(prediction - obs)),
            "persistence": average(np.abs(baseline - obs)),
            "rmse": float(np.sqrt(np.mean((prediction - obs) ** 2))),
            "persistence_rmse": float(np.sqrt(np.mean((baseline - obs) ** 2))),
            "snow_or_initial_mae": average(np.abs(prediction[storm] - obs[storm])),
            "snow_or_initial_persistence": average(np.abs(baseline[storm] - obs[storm])),
            "inch": skill,
        }
        LOG.info(
            "%s hours %d-%d RMSE %.3f vs %.3f Brier %.5f vs %.5f",
            cases.meta["mode"],
            left,
            right,
            result[f"{left}-{right}"]["rmse"],
            result[f"{left}-{right}"]["persistence_rmse"],
            skill["brier"],
            skill["cover_brier"],
        )
    return result


def eligible(results: list[dict]) -> list[str]:
    """Require gains on both sampled networks before adding products to the viewer."""
    choice = []
    if not results:
        return choice
    for report in results:
        total = report[f"0-{HORIZON}"]
        if (
            total["active_weeks"] < 8
            or total["improved_weeks"] < 0.55 * total["active_weeks"]
            or total["snow_or_initial_mae"] >= total["snow_or_initial_persistence"]
            or any(r["snow"] < 200 or r["rmse"] >= 0.99 * r["persistence_rmse"] for r in report.values())
        ):
            return choice
    choice.append(PRODUCTS[0])
    if all(
        r["inch"]["brier"] < 0.99 * r["inch"]["cover_brier"] for report in results for r in report.values()
    ):
        choice.append(PRODUCTS[1])
    return choice


def compare(a: dict, b: dict) -> None:
    if any(
        a[k] != b[k]
        for k in ("members", "projection", "terrain", "calibration", "softness", "ground", "sites")
    ):
        raise ValueError("Mismatched snow model weights or inventory")


def run(
    sparse: Path, full: Path, weights: Path, source: Path | None, test: Path | None, steps: int, seed: int
) -> None:
    selection = test is None
    dev = [Cases(sparse, "sparse", selection), Cases(full, "full", selection)]
    first = dev[0].meta
    if any(dict(d.meta, mode="both") != dict(first, mode="both") for d in dev):
        raise ValueError("Snow networks must use matching periods")
    if selection:
        training = Cases(source, "train")
        if training.meta["end"] > first["start"]:
            raise ValueError("Overlapping snow periods")
        net, at = optimize(training, dev[0], steps, seed)
        model = Snow(net, {"train": training.meta, "selection": first, "step": at, "seed": seed})
    else:
        model = Snow.load(weights)
        previous = model.info["selection"]
        compare(previous, first)
        if previous["end"] > first["start"]:
            raise ValueError("Overlapping snow test")
    results = [score(cases, model) for cases in dev]
    if selection:
        model.info["products"] = eligible(results)
        model.save(weights)
        test = weights.with_suffix(".json")
    report = {"products": model.info["products"], "sparse": results[0], "full": results[1]}
    if not selection:
        from .release import digest

        report.update(model=digest(weights), first=first["start"], end=first["end"])
    test.write_text(json.dumps(report, allow_nan=False, indent=2))
    LOG.info("Eligible products %s", model.info["products"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sparse", type=Path)
    ap.add_argument("full", type=Path)
    ap.add_argument("weights", type=Path)
    opt = ap.add_mutually_exclusive_group(required=True)
    opt.add_argument("--source", type=Path)
    opt.add_argument("--test", type=Path)
    ap.add_argument("--steps", type=int, default=8500)
    ap.add_argument("--seed", type=int, default=89209)
    run(**vars(ap.parse_args()))
