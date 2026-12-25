"""Calibrate the 24-hour rain distribution on past COOP and CoCoRaHS reports.

Only the six water logits can change. Corrections are folded into the last
linear layer, preserving the snowfall branch and the cost of the forward pass.
Use contiguous development folds with a gap for overlapping 24-hour windows.
The later independent evaluation is separate and cannot fit parameters.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .accelerator import training_device
from .daily import NCLASSES, WATER, Daily
from .release import digest
from .train_daily import Cases, choose, evaluate, labels, verify
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
THRESHOLDS = (0.5, 1.0)
FOLDS = 6
GAP = 72
SEED = 81239
STEPS = 620
KINDS = ("offset", "logit", "hidden")


def development_folds(times: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hold whole days out, with a three-day gap on either side."""
    days = np.unique(times // 24)
    if len(days) < FOLDS * 28:
        raise ValueError("Daily calibration needs at least six months of measurements")
    folds = []
    for block in np.array_split(days, FOLDS):
        first, last = block[0] * 24, (block[-1] + 1) * 24
        test = (times >= first) & (times < last)
        fit = (times < first - GAP) | (times >= last + GAP)
        folds.append((np.flatnonzero(fit), np.flatnonzero(test)))
    return folds


def examples(
    model: Daily, cases: Cases
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the frozen feature extractor, retaining only measured gauge outcomes."""
    cache, times, amounts, leads = [], [], [], []
    net = model.net
    layers = net.layers[:-1].eval()
    budget = TrainingBudget()
    with torch.no_grad():
        for rows in cases.files:
            budget.yield_capacity()
            valid = np.isfinite(rows["water"])
            amounts.append(rows["water"][valid])
            times.append(rows["end"][valid])
            leads.append(rows["lead"][valid])
            x = torch.from_numpy(rows["x"][valid].astype(np.float32))
            cache.append(layers(((x - net.center) / net.scale).clamp(-6, 6)).numpy())
    return (
        np.concatenate(cache),
        np.concatenate(times),
        np.concatenate(amounts),
        np.concatenate(leads),
    )


def weights(model: Daily) -> np.ndarray:
    layer = model.net.layers[-1]
    return np.column_stack(
        (layer.weight.detach().numpy(), layer.bias.detach().numpy())
    )[NCLASSES:].copy()


def install(model: Daily, matrix: np.ndarray) -> Daily:
    """Replace just the water rows. Preserve all other state byte for byte."""
    if matrix.shape != weights(model).shape or not np.isfinite(matrix).all():
        raise ValueError("Invalid daily rain correction")
    result = deepcopy(model)
    layer = result.net.layers[-1]
    with torch.no_grad():
        layer.weight[NCLASSES:].copy_(torch.from_numpy(matrix[:, :-1]))
        layer.bias[NCLASSES:].copy_(torch.from_numpy(matrix[:, -1]))
    return result


def probabilities(hidden: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """The two exceedances from the same distribution, always ordered."""
    logits = hidden @ matrix[:, :-1].T + matrix[:, -1]
    density = np.exp(logits - logits.max(1, keepdims=True))
    density /= density.sum(1, keepdims=True)
    return np.column_stack((density[:, 3:].sum(1), density[:, 4:].sum(1)))


def fit(
    hidden: np.ndarray,
    classes: np.ndarray,
    train: np.ndarray,
    base: np.ndarray,
    kind: str,
    seed: int,
) -> np.ndarray:
    """Minimize proper losses for both bins and exceedances, shrinking toward the original."""
    if kind not in KINDS:
        raise ValueError("Unknown correction")
    device = training_device()
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(hidden).to(device)
    label = torch.from_numpy(classes.astype(np.int64)).to(device)
    initial = torch.from_numpy(base).to(device)
    design = np.eye(base.shape[1], dtype=np.float32)
    if kind == "offset":
        design = design[-1:]
    elif kind == "logit":
        design = np.vstack((base / 6, design[-1]))
    features = torch.from_numpy(design).to(device)
    delta = torch.nn.Parameter(torch.zeros((NCLASSES, len(design)), device=device))
    optimizer = torch.optim.AdamW([delta], lr=0.01, weight_decay=0.01)
    budget = TrainingBudget()
    for step in range(STEPS):
        budget.yield_capacity()
        optimizer.param_groups[0]["lr"] = 0.006 * (
            1.05 + math.cos(math.pi * step / STEPS)
        )
        rows = torch.from_numpy(rng.choice(train, 4096)).to(device)
        y = label[rows]
        change = delta @ features
        matrix = initial + change
        logits = F.linear(x[rows], matrix[:, :-1], matrix[:, -1])
        p = logits.softmax(-1)
        score = (p[:, 3:].sum(1) - (y >= 3).float()).square().mean()
        score += 2 * (p[:, 4:].sum(1) - (y >= 4).float()).square().mean()
        loss = (
            F.cross_entropy(logits, y)
            + 2 * score
            + 0.003 * change[:, :-1].square().sum()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    out = (initial + delta.detach() @ features).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite daily calibration")
    return out


def compare(
    prior: np.ndarray,
    new: np.ndarray,
    water: np.ndarray,
    times: np.ndarray,
    leads: np.ndarray,
) -> dict:
    """Keep all locations, windows and forecast leads together within verification weeks."""
    truth = water[:, None] >= THRESHOLDS
    a = (prior.astype(float) - truth) ** 2
    b = (new.astype(float) - truth) ** 2
    week = (times - times.min()) // 168
    n = int(week.max()) + 1
    draw = np.random.default_rng(SEED).integers(n, size=(5000, n))
    result = {}
    for j, threshold in enumerate(THRESHOLDS):
        sums = [np.bincount(week, weights=err[:, j], minlength=n) for err in (a, b)]
        stats = 1 - sums[1][draw].sum(1) / sums[0][draw].sum(1)
        gain = 1 - b[:, j].sum() / a[:, j].sum()
        specific = {}
        for h in np.unique(leads):
            use = leads == h
            specific[str(h)] = float(1 - b[use, j].sum() / a[use, j].sum())
        result[str(threshold)] = {
            "pairs": len(water),
            "events": int(truth[:, j].sum()),
            "weeks": n,
            "observed": float(truth[:, j].mean()),
            "prior": float(prior[:, j].mean(dtype=float)),
            "new": float(new[:, j].mean(dtype=float)),
            "prior_brier": float(a[:, j].mean()),
            "new_brier": float(b[:, j].mean()),
            "relative_gain": float(gain),
            "interval": np.percentile(stats, [2.5, 97.5]).tolist(),
            "weekly_wins": int((sums[1] < sums[0]).sum()),
            "by_lead": specific,
        }
    return result


def passes(report: dict, *, independent: bool) -> bool:
    """Both thresholds must improve. No lead can lose more than 0.5% in Brier score."""
    for cutoff in THRESHOLDS:
        row = report[str(cutoff)]
        if row["weeks"] < 45 or row["events"] < 250 or row["relative_gain"] <= 0:
            return False
        if min(row["by_lead"].values()) < -0.005:
            return False
        if (
            abs(row["new"] - row["observed"])
            > abs(row["prior"] - row["observed"]) + 0.001
        ):
            return False
        if independent and row["interval"][0] <= 0:
            return False
    return True


def write(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False))


def develop(base: Path, data: Path, folder: Path) -> None:
    parent = Daily.load(base)
    cases = Cases(data)
    if cases.meta != parent.info["selection"] or not cases.meta["selection"]:
        raise ValueError("Calibration accepts only the original development partition")
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "validation.json").exists():
        raise ValueError("Use a separate folder for each experiment")
    x, times, amounts, leads = examples(parent, cases)
    classes = labels(amounts, WATER)
    before = weights(parent)
    prior = probabilities(x, before)
    reports = {}
    LOG.info(
        "Calibrating %d measured 24 h windows on %s", len(times), training_device()
    )
    for kind in KINDS:
        candidate = np.full_like(prior, np.nan)
        for j, (training, test) in enumerate(development_folds(times)):
            matrix = fit(x, classes, training, before, kind, SEED + j)
            candidate[test] = probabilities(x[test], matrix)
            LOG.info("Completed %s fold %d/%d", kind, j + 1, FOLDS)
        if not np.isfinite(candidate).all():
            raise ValueError("Incomplete development forecasts")
        reports[kind] = compare(prior, candidate, amounts, times, leads)
        LOG.info(
            "Out-of-fold gains %s %s",
            kind,
            [s["relative_gain"] for s in reports[kind].values()],
        )
    allowed = [k for k in KINDS if passes(reports[k], independent=False)]
    chosen = max(
        allowed,
        key=lambda k: sum(r["relative_gain"] for r in reports[k].values()),
        default=None,
    )
    record = {
        "parent": digest(base),
        "folds": FOLDS,
        "gap_hours": GAP,
        "choice": chosen,
        "scores": reports,
    }
    if chosen:
        tuned = install(
            parent, fit(x, classes, np.arange(len(times)), before, chosen, SEED + FOLDS)
        )
        tuned.info["water_calibration"] = {
            "parent": digest(base),
            "kind": chosen,
            "end": cases.meta["end"],
        }
        check = verify(cases, tuned)
        if choose(check) != parent.info["products"]:
            raise ValueError("Recalibration changed product eligibility")
        tuned.save(folder / "daily.pt")
        write(folder / "daily.json", check)
        record["frozen"] = digest(folder / "daily.pt")
    write(folder / "selection.json", record)
    LOG.info("Selected %s", chosen)


def validate(base: Path, data: Path, folder: Path) -> None:
    selection = json.loads((folder / "selection.json").read_text())
    if not selection["choice"] or digest(base) != selection["parent"]:
        raise ValueError("Missing or mismatched frozen calibration")
    path = folder / "daily.pt"
    if selection["frozen"] != digest(path):
        raise ValueError("Calibration changed after selection")
    parent, tuned = Daily.load(base), Daily.load(path)
    cases = Cases(data)
    if cases.meta["selection"] or cases.meta["start"] < parent.info["selection"]["end"]:
        raise ValueError("Validation period must follow calibration")
    evaluate(data, folder, folder / "independent.json")
    x, times, amounts, leads = examples(parent, cases)
    report = compare(
        probabilities(x, weights(parent)),
        probabilities(x, weights(tuned)),
        amounts,
        times,
        leads,
    )
    passed = passes(report, independent=True)
    write(
        folder / "validation.json",
        {"frozen": digest(path), "approved": passed, "scores": report},
    )
    LOG.info(
        "Independent validation passed %s, gains %s",
        passed,
        [r["relative_gain"] for r in report.values()],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("develop", "validate"))
    parser.add_argument("base", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (develop if args.task == "develop" else validate)(args.base, args.data, args.folder)
