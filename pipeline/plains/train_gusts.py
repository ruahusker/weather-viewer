"""Fit hourly maximum wind distributions from time-separated graph forecasts and ASOS minutes."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import seasonal
from .accelerator import training_device
from .calibration import logistic
from .coverage import HORIZON
from .evaluation import reliability
from .gust_archive import verified_maxima
from .gusts import (
    BINS,
    CUTOFFS,
    IDENTITY,
    PRODUCTS,
    THRESHOLDS,
    GustModel,
    GustNet,
    calibrated,
    fields,
)
from .observations import KT_MPH, instant
from .precip_cases import LEADS, WIDTH, Cases
from .training import TrainingBudget, parse_date

LOG = logging.getLogger(__name__)
SPLIT = parse_date("2025-01-01")
TEST = parse_date("2026-01-01")
BANDS = [(1, 3), (4, 12), (13, 24), (25, HORIZON), (1, HORIZON)]


@dataclass
class Observed:
    x: np.ndarray
    peak: np.ndarray
    valid: np.ndarray
    lead: np.ndarray
    station: np.ndarray
    source: dict


def examples(path: Path, selection: bool = False) -> tuple[Observed, np.ndarray]:
    """Match by hour and station. Only input features are shared with the precipitation trainer."""
    cases = Cases(path, selection)
    start, end = cases.source["start"], cases.source["end"]
    ids = np.asarray(cases.source["ids"])
    y = verified_maxima(start, end, ids)
    issue = np.arange(start, end - LEADS.max(), cases.meta["stride"])
    valid = issue[:, None] + LEADS
    if len(cases.rows) != valid.size * len(ids):
        raise ValueError("Mismatched forecast cases")
    rows = cases.rows.reshape(len(issue), len(LEADS), len(ids))
    labels = y[valid - start]
    batch, j, site = np.where(np.isfinite(labels))
    if len(batch) < 20000 or np.unique(site).size < 10:
        raise ValueError("Too few station hours with every minute present")
    x = np.empty((len(batch), WIDTH), np.float16)
    budget = TrainingBudget()
    for i in range(0, len(batch), 50000):
        budget.yield_capacity()
        sl = slice(i, i + 50000)
        a, b, c = batch[sl], j[sl], site[sl]
        block = rows[a, b, c]
        if not (
            np.array_equal(block["lead"], LEADS[b])
            and np.array_equal(block["x"][:, 25], LEADS[b])
            and np.array_equal(block["start"], issue[a])
            and np.isfinite(block["x"]).all()
        ):
            raise ValueError("Unaligned wind training features")
        x[sl] = block["x"]
    LOG.info(
        "%s to %s, %d wind cases at %d stations", instant(start), instant(end), len(x), len(np.unique(site))
    )
    data = Observed(x, labels[batch, j, site], valid[batch, j], LEADS[j], site, cases.source)
    return data, y


def reference(measured: np.ndarray, start: int) -> np.ndarray:
    """Station/month/three-hour frequencies shrunk towards regional observations from training."""
    counts = np.zeros((96, measured.shape[1], BINS), np.float32)
    t, station = np.where(np.isfinite(measured))
    periods = seasonal.slot(t + start)
    knots = np.rint(measured[t, station] / KT_MPH).astype(int).clip(0, BINS - 1)
    np.add.at(counts, (periods, station, knots), 1.0)
    region = counts.sum(1, keepdims=True)
    if (region.sum(-1) < 100).any():
        raise ValueError("Incomplete wind reference months")
    counts += 48 * region / region.sum(-1, keepdims=True)
    return fields((counts / counts.sum(-1, keepdims=True)).reshape(-1, BINS)).reshape(*counts.shape[:2], -1)


def optimize(data: Observed, steps: int, seed: int) -> GustModel:
    """Ordinal squared probability loss and likelihood, with whole knot labels."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = GustNet(WIDTH)
    sample = torch.from_numpy(data.x[rng.choice(len(data.x), size=50000)].astype(np.float32))
    net.center.copy_(sample.mean(0))
    net.scale.copy_(sample.std(0).clamp_min(0.01))
    target_device = training_device()
    net.to(target_device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0024, weight_decay=0.02)
    budget = TrainingBudget()
    y = np.rint(data.peak / KT_MPH).astype(np.int64).clip(0, BINS - 1)
    ordinal = torch.arange(BINS, device=target_device)
    losses = []
    for i in range(1, steps + 1):
        budget.yield_capacity()
        idx = rng.integers(len(data.x), size=960)
        x, truth = torch.from_numpy(data.x[idx].astype(np.float32)), torch.from_numpy(y[idx])
        x, truth = x.to(target_device), truth.to(target_device)
        opt.param_groups[0]["lr"] = (
            0.0024 * min((i + 10) / 160, 1) * (0.54 + 0.46 * np.cos(i * np.pi / steps))
        )
        opt.zero_grad(set_to_none=True)
        logits = net(x)
        cdf = logits.softmax(1).cumsum(1)
        error = cdf - (ordinal >= truth[:, None]).float()
        crps = error.square().sum(1).mean()
        tails = error[:, [i - 1 for i in CUTOFFS]].square().sum(1).mean()
        loss = F.cross_entropy(logits, truth) + 0.3 * crps + 1.5 * tails
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
        if i == 1 or not i % 500 or i == steps:
            LOG.info("Gust distribution %d/%d loss %.4f", i, steps, np.mean(losses))
            losses = []
    return GustModel(
        net.cpu().eval(),
        {
            "steps": steps,
            "seed": seed,
            "samples": len(data.x),
            "sites": len(np.unique(data.station)),
            "train": data.source,
        },
    )


def tune_tails(data: Observed, raw: np.ndarray) -> tuple[np.ndarray, dict]:
    """Gate a probability adjustment on disjoint 28-day blocks with a two-day purge.

    Use the same valid-weather blocks for every lead and nearby station.
    Retain the identity on inconsistent gains, including at the longer leads.
    """
    y = (data.peak[:, None] >= np.asarray(THRESHOLDS)).astype(np.float32)
    p = raw[:, 2:].copy()
    p[:, 1] /= p[:, 0].clip(1e-20)
    p = np.clip(p, 0, 1)

    def fit(keep: np.ndarray) -> np.ndarray:
        fit40 = logistic(p[keep, 0], y[keep, 0], 200.0)
        high = keep & (y[:, 0] > 0)
        fit50 = logistic(p[high, 1], y[high, 1], 200.0)
        return np.clip(np.stack([fit40, fit50]), [-1.5, 0.7], [1.5, 1.3]).astype(np.float32)

    folds = (data.valid // 672) % 4
    proposal = p.copy()
    for k in range(4):
        include = folds == k
        train = (
            (~include)
            & (((data.valid - HORIZON) // 672) % 4 != k)
            & (((data.valid + HORIZON) // 672) % 4 != k)
        )
        proposal[include] = calibrated(p[include], fit(train))
    original = (y - raw[:, 2:]) ** 2
    best, best_change = 0.0, (False, False)
    summary = {}
    for use in ((True, False), (False, True), (True, True)):
        estimates = np.where(use, proposal, p)
        estimates[:, 1] *= estimates[:, 0]
        errors = (estimates - y) ** 2
        gains = 1 - errors.sum(0, dtype=np.float64) / original.sum(0, dtype=np.float64).clip(1e-10)
        by_group = np.array(
            [
                (
                    errors[keep].sum(0, dtype=np.float64)
                    / original[keep].sum(0, dtype=np.float64).clip(1e-10)
                )
                for lo, hi in BANDS[:-1]
                if (keep := (data.lead >= lo) & (data.lead <= hi)).any()
            ]
        )
        blocked = np.stack(
            [
                (
                    errors[folds == k].sum(0, dtype=np.float64)
                    < original[folds == k].sum(0, dtype=np.float64)
                )
                for k in range(4)
            ]
        ).sum(0)
        move = np.array([use[0], True])
        if np.min(gains[move]) < 0.0005 or np.min(blocked[move]) < 3 or np.max(by_group[:, move]) > 1.015:
            continue
        if gains.sum() > best:
            best = float(gains.sum())
            best_change = use
            summary = {
                "relative_brier_gain": gains.tolist(),
                "improved_blocks": blocked.tolist(),
                "observed": y.mean(0, dtype=np.float64).tolist(),
                "uncorrected": raw[:, 2:].mean(0, dtype=np.float64).tolist(),
                "cross_validated": estimates.mean(0, dtype=np.float64).tolist(),
            }
    final = fit(np.ones(len(y), dtype=bool))
    selected = np.where(np.asarray(best_change)[:, None], final, IDENTITY)
    LOG.info("Tail adjustments %s, blocked development %s", selected.tolist(), summary)
    return selected, summary


def compare(data: Observed, prediction: np.ndarray, baseline: np.ndarray, include: np.ndarray) -> dict:
    """Score the forecast distribution against station-specific history on the same measured hours."""
    result = {}
    truth = data.peak[include]
    times = data.valid[include]
    f, ref = prediction[include], baseline[include]
    for j, q in enumerate((0.5, 0.9)):

        def pinball(value: np.ndarray, q: float = q) -> float:
            return float(np.maximum(q * (truth - value), (q - 1) * (truth - value)).mean())

        error, prior = pinball(f[:, j]), pinball(ref[:, j])
        result[PRODUCTS[j]] = {
            "n": len(truth),
            "pinball": round(error, 5),
            "prior": round(prior, 5),
            "skill": round(1 - error / prior, 5) if prior else None,
            "mae": round(float(np.mean(abs(f[:, j] - truth))), 4),
            "coverage": round(float(np.mean(truth <= f[:, j])), 5),
        }
    for j, threshold in enumerate(THRESHOLDS, 2):
        y = (truth >= threshold).astype(np.float32)
        item = seasonal.skill(times, y[:, None], f[:, j, None], ref[:, j, None])
        item["event_weeks"] = len(np.unique(times[y > 0] // 168))
        item["mean"] = round(float(f[:, j].mean()), 6)
        item["reliability"] = reliability(f[:, j], y)
        result[PRODUCTS[j]] = item
    return result


def scores(model: GustModel, data: Observed, history: np.ndarray) -> dict:
    f = model.predict(data.x)
    baseline = history[seasonal.slot(data.valid), data.station]
    groups = {}
    for start, end in BANDS:
        use = (data.lead >= start) & (data.lead <= end)
        groups[f"{start}-{end}"] = compare(data, f, baseline, use)
        row = groups[f"{start}-{end}"]
        LOG.info(
            "F%d-%d %d pairs, skills %s",
            start,
            end,
            use.sum(),
            [v.get("brier_skill", v.get("skill")) for v in row.values()],
        )
    hours = {str(h): compare(data, f, baseline, data.lead == h) for h in LEADS}
    return {
        "source": data.source,
        "by_hour": hours,
        "groups": groups,
        "sites": len(np.unique(data.station)),
        "first": data.source["start"],
        "end": data.source["end"],
        "earliest": instant(int(data.valid.min())).isoformat(),
        "last": instant(int(data.valid.max())).isoformat(),
    }


def eligible(groups: dict) -> list[str]:
    """Require gains at both short and long leads and enough opportunities for rare events."""
    names = []
    for key in PRODUCTS:
        rows = [groups[f"{low}-{high}"][key] for low, high in BANDS]
        if any(r["n"] < 2000 for r in rows):
            continue
        if key in PRODUCTS[:2]:
            ok = all((r.get("skill") or 0) >= 0.04 for r in rows)
            q = 0.5 if key == PRODUCTS[0] else 0.9
            ok = ok and abs(rows[-1]["coverage"] - q) <= 0.075
        else:
            ok = all((r.get("brier_skill") or 0) > 0.002 and r["events"] >= 25 for r in rows)
            ok = ok and rows[-1]["event_weeks"] >= 12
        if ok:
            names.append(key)
    return names


def fit(source: Path, selection: Path, output: Path, steps: int, seed: int) -> None:
    train, labels = examples(source)
    if train.source["end"] > SPLIT:
        raise ValueError("Training data overlap development")
    history = reference(labels, train.source["start"])
    model = optimize(train, steps, seed)
    del train, labels
    dev, _ = examples(selection, True)
    if (
        dev.source["start"] < SPLIT
        or dev.source["end"] > TEST
        or dev.source["ids"] != model.info["train"]["ids"]
    ):
        raise ValueError("Unexpected development sample")
    co, cv = tune_tails(dev, model.predict(dev.x))
    model.info.update(tails=co.tolist(), tail_development=cv)
    report = scores(model, dev, history)
    model.info.update(selection=dev.source, products=eligible(report["groups"]))
    report["products"] = model.info["products"]
    LOG.info("Selected %s", report["products"])
    model.save(output)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False))


def evaluate(source: Path, model_path: Path, destination: Path) -> None:
    from .release import digest

    model = GustModel.load(model_path)
    prior = model.info["train"]
    data, _ = examples(source)
    dev = model.info["selection"]
    if (
        data.source["start"] < TEST
        or prior["end"] > SPLIT
        or data.source["ids"] != prior["ids"]
        or dev["end"] > data.source["start"]
        or any(
            dev[k] != data.source[k]
            for k in ("members", "calibration", "terrain", "softness", "projection")
        )
    ):
        raise ValueError("Wrong independent verification period")
    history = reference(
        verified_maxima(prior["start"], prior["end"], np.array(prior["ids"])), prior["start"]
    )
    report = scores(model, data, history)
    report.update(products=model.info["products"], model=digest(model_path))
    destination.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selection", type=Path)
    mode.add_argument("--test", type=Path)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--seed", type=int, default=3907)
    args = parser.parse_args()
    if args.selection:
        fit(args.source, args.selection, args.output, args.steps, args.seed)
    else:
        evaluate(args.source, args.output, args.test)
