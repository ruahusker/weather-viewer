"""Train and independently check the distribution of reported ASOS ceilings."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .accelerator import training_device
from .ceiling import CAP, HEIGHTS, SHAPES, Ceiling, category, features, median
from .ceiling_samples import FIELDS, ROWS, TARGET
from .training import TrainingBudget, site_signature

LOG = logging.getLogger(__name__)
LAGS = ((0, 0), (1, 3), (4, 12), (13, 24), (25, 48), (49, 60))


def load(path: Path, selection: bool = False) -> np.ndarray:
    meta = json.loads(path.with_suffix(".json").read_text())
    source = meta["source"]
    if (
        meta["version"] != 1
        or meta["inventory"] != site_signature()
        or tuple(meta["targets"]) != TARGET
        or tuple(meta["fields"]) != FIELDS
        or bool(source["selection"]) != selection
        or (not selection and source["trained_until"] > source["start"])
    ):
        raise ValueError("Invalid ceiling data provenance")
    data = np.load(path, allow_pickle=False)
    if (
        data.dtype != ROWS
        or len(data) != meta["count"]
        or not len(data)
        or np.any(data["valid"] - data["lead"] < source["start"])
        or np.any(data["valid"] >= source["end"])
        or not np.isfinite(data["base"]).all()
    ):
        raise ValueError("Invalid ceiling samples")
    return data[np.isfinite(data["truth"][:, 0])]


def inputs(rows: np.ndarray) -> np.ndarray:
    return features(rows["valid"], rows["lead"], rows["base"], rows["elevation"])


def truth(rows: np.ndarray) -> np.ndarray:
    return np.rint(rows["truth"][:, 0].astype(np.float32) * 10) * 100


def train(
    history: np.ndarray, selection: np.ndarray, steps: int, seed: int = 983113
) -> Ceiling:
    """Fit only historical cases. Choose the checkpoint by log loss on later reports."""
    if steps < 1 or history["valid"].max() >= np.min(
        selection["valid"] - selection["lead"]
    ):
        raise ValueError("Overlapping ceiling periods")
    device = training_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = inputs(history)
    center = x.mean(0, dtype=np.float64).astype(np.float32)
    scale = x.std(0, dtype=np.float64).astype(np.float32).clip(min=0.0001)

    def normalized(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.clip((x - center) / scale, -6, 6)).to(device)

    def values(rows: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(category(truth(rows)).astype(np.int64)).to(device)

    data, label = normalized(x), values(history)
    del x
    dev = selection[
        rng.choice(len(selection), min(len(selection), 60000), replace=False)
    ]
    dv, dy = normalized(inputs(dev)), values(dev)
    weights = []
    for shape in SHAPES:
        w = (
            torch.zeros(shape)
            if len(shape) == 1
            else torch.randn(shape) / shape[0] ** 0.5
        )
        weights.append(w.to(device).requires_grad_(True))
    a, b, c, d, e, f = weights

    def logits(v: torch.Tensor) -> torch.Tensor:
        return torch.tanh(torch.tanh(v @ a + b) @ c + d) @ e + f

    opt = torch.optim.AdamW(weights, lr=0.004, weight_decay=0.02)
    budget = TrainingBudget()
    best = np.inf
    snapshot = None
    cutoff = int(selection["valid"].max()) + 1
    for i in range(1, steps + 1):
        budget.yield_capacity()
        idx = torch.from_numpy(
            rng.integers(len(history), size=1536, dtype=np.int32)
        ).to(device)
        opt.param_groups[0]["lr"] = (
            0.004 * min(1, (i + 40) / 200) * (0.55 + 0.45 * np.cos(np.pi * i / steps))
        )
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(
            logits(data.index_select(0, idx)), label.index_select(0, idx)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 2.0, error_if_nonfinite=True)
        opt.step()
        if i == 1 or not i % 500 or i == steps:
            with torch.no_grad():
                score = float(F.cross_entropy(logits(dv), dy))
            if score < best:
                best = score
                snapshot = Ceiling(
                    center,
                    scale,
                    tuple(w.detach().cpu().numpy().copy() for w in weights),
                    cutoff,
                )
            LOG.info(
                "Ceiling %d/%d %s log loss %.4f best %.4f",
                i,
                steps,
                device,
                score,
                best,
            )
    if snapshot is None:
        raise ValueError("No finite ceiling network")
    snapshot.check()
    return snapshot


def evaluate(model: Ceiling, rows: np.ndarray, independent: bool = True) -> dict:
    """Compare capped absolute error with the same sites, valid times and ceilings."""
    if independent and np.min(rows["valid"] - rows["lead"]) < model.cutoff:
        raise ValueError("Ceiling verification overlaps selection")
    scores = []
    for start in range(0, len(rows), 32768):
        scores.append(model.predict(inputs(rows[start : start + 32768])))
    prob = np.concatenate(scores)
    observed = truth(rows)
    estimate = median(prob)
    persistence = 100 * np.rint(rows["initial"].astype(np.float32) * 10)
    low = prob[:, HEIGHTS < 1000].sum(1)
    target = observed < 1000
    out = {}
    for first, last in LAGS:
        use = (rows["lead"] >= first) & (rows["lead"] <= last)
        paired = use & np.isfinite(persistence)
        if not paired.any():
            raise ValueError("Missing persistence observations")
        err = np.abs(observed - estimate)
        mae = float(err[paired].mean())
        before = float(np.abs(observed[paired] - persistence[paired]).mean())
        clear = float(np.abs(observed[use] - CAP).mean())
        group = {
            "pairs": int(paired.sum()),
            "mae_ft": mae,
            "persistence_ft": before,
            "n": int(use.sum()),
            "all_mae_ft": float(err[use].mean()),
            "clear_only_ft": clear,
            "median_clear_fraction": float((estimate[use] >= CAP).mean()),
            "observed_clear_fraction": float((observed[use] >= CAP).mean()),
            "low_brier": float(((low[use] - target[use]) ** 2).mean()),
            "low_frequency": float(target[use].mean()),
            "low_prediction": float(low[use].mean()),
        }
        out[f"{first}-{last}"] = group
        LOG.info(
            "F%d-%d median MAE %.0f, persistence %.0f, clear-only %.0f, %d pairs",
            first,
            last,
            mae,
            before,
            clear,
            group["pairs"],
        )
    # Initial persistence is the observation itself. Publish forecast hours only.
    eligible = all(
        info["mae_ft"] < info["persistence_ft"]
        and info["all_mae_ft"] < info["clear_only_ft"]
        for key, info in out.items()
        if key != "0-0"
    )
    return {
        "cutoff": model.cutoff,
        "first": int(rows["valid"].min()),
        "last": int(rows["valid"].max()),
        "eligible": eligible,
        "independent": independent,
        "cap_ft": CAP,
        "groups": out,
    }


def verification(model: Path, training: Path, selection: Path, test: Path) -> dict:
    """Tie the exact checked weights to all three chronological sample sets."""
    sources = [
        json.loads(path.with_suffix(".json").read_text())["source"]
        for path in (training, selection, test)
    ]
    train_data, development, independent = sources
    if (
        train_data["end"] > development["start"]
        or development["end"] > independent["start"]
        or train_data["selection"]
        or not development["selection"]
        or independent["selection"]
    ):
        raise ValueError("Overlapping or mislabeled ceiling samples")
    candidate = Ceiling.load(model)
    dev = evaluate(candidate, load(selection, selection=True), False)
    check = evaluate(candidate, load(test))
    # Compare with the forecast core that was actually replayed. This also
    # permits independent checks on a previous generation without refitting.
    check.update(
        model=hashlib.sha256(model.read_bytes()).hexdigest(),
        history=train_data,
        selection=development,
        replay=independent,
        development_eligible=dev["eligible"],
        eligible=dev["eligible"] and check["eligible"],
    )
    return check


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--selection", type=Path)
    p.add_argument("--verify", nargs=2, type=Path, metavar=("HISTORY", "DEVELOPMENT"))
    p.add_argument("--steps", type=int, default=9000)
    args = p.parse_args()
    if args.verify:
        report = verification(args.model, *args.verify, args.source)
    elif args.selection:
        development = load(args.selection, selection=True)
        model = train(load(args.source), development, args.steps)
        model.save(args.model)
        report = evaluate(Ceiling.load(args.model), development, False)
    else:
        report = evaluate(Ceiling.load(args.model), load(args.source))
    args.report.write_text(json.dumps(report, allow_nan=False, indent=2))
    LOG.info("Ceiling eligible %s", report["eligible"])
