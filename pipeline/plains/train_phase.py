"""Fit and verify falling precipitation type independently of hourly gauge totals."""

from __future__ import annotations

import argparse
import json
import logging
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

from . import freezing, phase_data, train_phase_radar
from .accelerator import training_device
from .archive import catalog
from .evaluation import brier
from .observations import instant
from .phase import NAMES, Phase, category, encode, probabilities
from .precip_cases import LEADS, Cases
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
CONTROL = 20


def reports(raw: Cases) -> np.ndarray:
    """Join labels by the verifying hour and the same station IDs as the forecast."""
    ids = raw.source["ids"]
    start, end = raw.source["start"], raw.source["end"]
    obs = np.full((end - start, len(ids)), -1, np.int8)
    stations = catalog()["surface"]
    names = [stations[i]["id"] for i in ids]
    for year in range(instant(start).year, instant(end - 1).year + 1):
        with np.load(phase_data.path(year), allow_pickle=False) as db:
            if names != list(db["names"]) or not np.array_equal(db["ids"], ids):
                raise ValueError("Station mismatch in phase reports")
            first = int(db["first"])
            values = db["labels"]
            fr, last = max(start, first), min(end, first + len(values))
            keep = obs[fr - start : last - start]
            known = values[fr - first : last - first]
            keep[known >= 0] = known[known >= 0]
    return obs


@dataclass
class Examples:
    x: np.ndarray
    target: np.ndarray
    lead: np.ndarray
    valid: np.ndarray
    site: np.ndarray

    @classmethod
    def load(cls, cases: Cases, fit: bool = False) -> Examples:
        rng = np.random.default_rng(3225)
        labels = reports(cases)
        n = labels.shape[1]
        features, truth, lead, valid, stations = [], [], [], [], []
        start = cases.source["start"]
        budget = TrainingBudget()
        for i in range(0, len(cases.rows), n * 180):
            budget.yield_capacity()
            chunk = cases.rows[i : i + n * 180]
            hour = (chunk["start"] + chunk["lead"]).reshape(-1, n)
            if (hour != hour[:, 0:1]).any() or hour.min() < start or hour.max() >= start + len(labels):
                raise ValueError("Unexpected replay layout or time span")
            y = labels[hour[:, 0] - start].ravel()
            use = y >= 0
            if fit:
                use &= (y > 0) | (rng.uniform(size=len(y)) < 1 / CONTROL)
            if not use.any():
                continue
            x = chunk["x"][use].astype(np.float32)
            features.append(freezing.design(x))
            truth.append(y[use])
            stations.append((np.flatnonzero(use) % n).astype(np.int16))
            lead.append(chunk["lead"][use])
            valid.append(hour.ravel()[use])
        result = cls(*(np.concatenate(field) for field in (features, truth, lead, valid, stations)))
        if not np.isfinite(result.x).all():
            raise ValueError("Invalid pressure or surface predictors")
        LOG.info("Reports by precipitation type %s", np.bincount(result.target))
        return result


def train(sample: Examples, seed: int = 11371, steps: int = 2400) -> Phase:
    """Model rain versus snow on pure reports, and ice or mix on all wet reports."""
    x, y = sample.x, sample.target
    if min(np.bincount(y, minlength=4)) < 1000:
        raise ValueError("Insufficient precipitation type reports")
    torch.manual_seed(seed)
    budget = TrainingBudget()
    wet = y > 0
    mix = y == 3
    pure = (y == 1) | (y == 2)
    rows = np.ones(len(y), bool)
    labels = np.column_stack((wet, mix, y == 2)).astype(np.float32)
    weights = np.column_stack((np.where(wet, 1, CONTROL), 10 * wet, 4 * pure)).astype(np.float32)
    regression = []
    for j, (ok, penalty) in enumerate(((rows, 0.001), (wet, 0.006), (pure, 0.001))):
        budget.yield_capacity()
        regression.append(freezing.coefficients(x[ok], labels[ok, j], penalty, CONTROL if j == 0 else 1))
    baseline = np.stack(regression)
    net = nn.Sequential(
        nn.Linear(freezing.WIDTH, 48),
        nn.SiLU(),
        nn.Dropout(0.12),
        nn.Linear(48, 32),
        nn.SiLU(),
        nn.Dropout(0.08),
        nn.Linear(32, 3),
    )
    target_device = training_device()
    net.to(target_device)
    avg = deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.04)
    inputs, offset, label, weight = map(
        torch.from_numpy, (x, x @ baseline[:, 1:].T + baseline[:, 0], labels, weights)
    )
    for i in range(steps):
        budget.yield_capacity()
        opt.param_groups[0]["lr"] = 0.003 * (0.16 + 0.84 * (1 + np.cos(np.pi * i / steps)) * 0.5)
        index = torch.randint(0, len(x), (1024,))
        opt.zero_grad(set_to_none=True)
        bx, prior, by, weights_batch = (t[index].to(target_device) for t in (inputs, offset, label, weight))
        change = net(bx).clamp(-3, 3)
        loss = (
            F.binary_cross_entropy_with_logits(prior + change, by, weight=weights_batch)
            + 0.002 * change.square().mean()
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for a, b in zip(avg.parameters(), net.parameters(), strict=True):
                a.lerp_(b, max(0.02, 4 / (i + 4)))
    arrays = (baseline, *(z.numpy().T.copy() for z in avg.cpu().parameters()), np.zeros(3, np.float32))
    return Phase(arrays, {"steps": steps, "seed": seed})


def calculate(model: Phase, sample: Examples) -> tuple[np.ndarray, np.ndarray]:
    pairs = [model.logits(sample.x[i : i + 8192]) for i in range(0, len(sample.x), 8192)]
    return np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs])


def choose(model: Phase, sample: Examples) -> None:
    """Retain neural changes where log and Brier losses improve across time blocks."""
    base, change = calculate(model, sample)
    y = sample.target
    labels = (y > 0, y == 3, y == 2)
    masks = (np.ones(len(y), bool), y > 0, (y == 1) | (y == 2))
    for i, (event, keep) in enumerate(zip(labels, masks, strict=True)):
        truth = event[keep].astype(float)
        blocks = sample.valid[keep] // (28 * 24)
        logits = base[keep, i]
        initial = np.logaddexp(0, logits) - truth * logits
        ref_brier = np.mean((expit(logits) - truth) ** 2)
        best = 0.0
        for gain in (0.25, 0.5, 0.75, 1.0):
            candidate = logits + gain * change[keep, i]
            delta = initial - (np.logaddexp(0, candidate) - truth * candidate)
            skill = delta.mean() / max(initial.mean(), 1e-6)
            brier = np.mean((expit(candidate) - truth) ** 2)
            improved = np.bincount(blocks - blocks.min(), weights=delta)
            objective = skill - 0.001 * gain
            if (
                objective > max(0.001, best)
                and brier < ref_brier
                and (improved > 0).sum() >= 0.55 * np.count_nonzero(improved)
            ):
                best = objective
                model.arrays[-1][i] = gain
    LOG.info("Neural weights for occurrence, mixed and pure snow %s", model.arrays[-1])


def months(times: np.ndarray) -> np.ndarray:
    return times.astype("datetime64[h]").astype("datetime64[M]").astype(np.int64) % 12


def seasonal(cases: Cases) -> list:
    """Training-only station frequencies per month, with shrinkage toward the region."""
    source = reports(cases)
    month = months(np.arange(cases.source["start"], cases.source["end"]))
    output = []
    for k in range(12):
        labels = source[month == k]
        n = (labels >= 0).sum(0)
        counts = np.stack([(labels == i).sum(0) for i in (1, 2, 3)], axis=1)
        freq = counts.sum(0) / n.sum()
        output.append((counts + 720 * freq) / (n[:, None] + 720))
    return np.stack(output).round(7).tolist()


def map_counts(y: np.ndarray, painted: np.ndarray) -> dict:
    """Count every displayed class against direct reports, including dry and unclear."""
    matrix = np.bincount(y * 5 + painted.astype(int), minlength=20).reshape(4, 5)
    return {
        "mapped": int(matrix[:, 1:].sum()),
        "dry_mapped": int(matrix[0, 1:].sum()),
        "blank_wet": int(matrix[1:, 0].sum()),
        "unclear_wet": int(matrix[1:, 4].sum()),
        "visible_reports": int(matrix[1:, 1:4].sum()),
        "visible_correct": int(matrix[1:, 1:4].trace()),
        "visible_mix": int(matrix[3, 3]),
        "mapped_mix": int(matrix[:, 3].sum()),
        "map_confusion": matrix.tolist(),
    }


def score(
    model: Phase,
    sample: Examples,
    radar: train_phase_radar.Observed | None = None,
    *,
    selection: bool = False,
) -> dict:
    """Score the actual stored probabilities, including below the map cutoff."""
    base, change = calculate(model, sample)
    predicted = probabilities(base + model.arrays[-1] * change)
    evidence = {}
    if model.echo is not None:
        if radar is None:
            raise ValueError("Radar verification is required")
        evidence = train_phase_radar.apply(model, sample, radar, predicted, selection=selection)
    packed = encode(predicted)
    p = packed.astype(np.float64) / 1000
    truth = sample.target
    reference = np.asarray(model.info["seasonal"])[months(sample.valid), sample.site]
    shown = category(packed)

    def stats(keep: np.ndarray) -> dict:
        prob = p[keep]
        prior = reference[keep]
        valid = sample.valid[keep]
        y = truth[keep]
        active = y > 0
        mode = prob.argmax(1) + 1
        painted = shown[keep]
        detail = {key: brier(prob[:, j], y == j + 1, prior[:, j], valid) for j, key in enumerate(NAMES)}
        return {
            **detail,
            "any": brier(prob.sum(1), active, prior.sum(1), valid),
            "reported": int(active.sum()),
            "correct": int((active & (mode == y)).sum()),
            "mix_detected": int(((mode == 3) & (y == 3)).sum()),
            **map_counts(y, painted),
            "confusion": np.bincount(y[active] * 4 + mode[active], minlength=16)
            .reshape(4, 4)[1:, 1:]
            .tolist(),
        }

    return {
        "by_hour": {str(h): stats(sample.lead == h) for h in LEADS},
        "pooled": stats(sample.lead > 0),
        "radar": evidence,
    }


def fit(source: Path, out: Path, selection: Path, images: list[Path] | None = None) -> None:
    historical = Cases(source)
    dev = Cases(selection, selection=True)
    if historical.source["end"] > dev.source["start"]:
        raise ValueError("Overlapping training and selection reports")
    model = train(Examples.load(historical, True))
    model.info.update(train=historical.source, selection=dev.source, seasonal=seasonal(historical))
    radar = None
    if images:
        earlier, later = images
        model.echo = train_phase_radar.train(
            train_phase_radar.Observed.load(earlier, historical.source, reports(historical))
        )
        radar = train_phase_radar.Observed.load(later, dev.source, reports(dev))
    sample = Examples.load(dev)
    choose(model, sample)
    report = score(model, sample, radar, selection=True)
    detail = report["pooled"]
    eligible = (
        all(detail[key]["skill"] > 0.02 for key in (*NAMES, "any"))
        and detail["reported"] > 5000
        and detail["correct"] > 0.85 * detail["reported"]
    )
    model.info["products"] = ["precip_phase"] if eligible else []
    out.parent.mkdir(exist_ok=True, parents=True)
    model.save(out)
    out.with_suffix(".json").write_text(json.dumps(report, allow_nan=False, indent=2))
    LOG.info("Development %s %s", model.info["products"], detail)


def evaluate(source: Path, out: Path, test: Path, images: list[Path] | None = None) -> None:
    from .release import digest

    cases = Cases(source)
    model = Phase.load(out)
    dev = model.info["selection"]
    if dev["end"] > cases.source["start"] or any(
        dev[k] != cases.source[k]
        for k in ("members", "calibration", "terrain", "softness", "projection", "ids")
    ):
        raise ValueError("Mismatched precipitation test")
    radar = None
    if images and model.echo:
        (later,) = images
        radar = train_phase_radar.Observed.load(later, cases.source, reports(cases))
    report = score(model, Examples.load(cases), radar)
    report.update(
        model=digest(out),
        products=model.info["products"],
        first=cases.source["start"],
        end=cases.source["end"],
    )
    test.write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("Independent verification %s", report["pooled"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--images",
        type=Path,
        nargs="+",
        help="Paired scan datasets for both fit periods or the test period",
    )
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selection", type=Path)
    mode.add_argument("--test", type=Path)
    a = ap.parse_args()
    torch.set_num_threads(1)
    if a.test:
        evaluate(a.source, a.out, a.test, a.images)
    else:
        fit(a.source, a.out, a.selection, a.images)
