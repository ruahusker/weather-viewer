"""Calibrate StormUNet-v3 with nested echo thresholds and independent audit.

Use the same convex mixture at every intensity to preserve probability ordering.
Measure the resulting continuous intensity fields after optional cell tracking.
Only 2025 observations participate in selection. Hours 1–3 stay unchanged.
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from . import echo_metrics
from .accelerator import training_device
from .storm_cases import CONTEXT, sha
from .storm_detail import transport
from .storm_model import HEADS, LEVELS, forecast, read_cuts, read_models
from .storm_spatial import BASE as SPATIAL_BASE
from .storm_track import Tracked
from .storm_unet import load_checkpoint
from .storm_unet_track import (
    AUDIT_BASE,
    _index_cases,
    _load_audit_cohort,
    _mae_list,
    _precompute_from_store,
    _score_items,
    _summarize_counts,
)
from .train_storm_unet import TRACK_DIR, TileStore
from .train_storm_unet_v2 import _check_v2_gates
from .train_storm_unet_v3 import OUT, PARENT, TILES

LOG = logging.getLogger(__name__)
BANDS = {"4-6": (4, 6), "7-12": (7, 12)}
WEIGHTS = (0.2, 0.4, 0.6, 0.8, 1.0)
FREQUENCIES = (0.85, 1.0, 1.15)
SOURCE = Path(__file__).resolve()


def nested_cuts(probs: np.ndarray, truth: np.ndarray, frequency: float) -> np.ndarray:
    """Match observed event area, considering only cells that cross every prior level."""
    if not len(truth) or len(probs) != len(truth) or not np.isfinite(truth).all():
        raise ValueError("Empty or invalid calibration sample")
    if probs.shape != (len(truth), len(LEVELS)) or not np.isfinite(probs).all():
        raise ValueError("Invalid storm probability dimensions")
    eligible = np.ones(len(truth), bool)
    cuts = np.empty(len(LEVELS), np.float32)
    for j, level in enumerate(LEVELS):
        events = int((truth >= level).sum())
        p = probs[eligible, j]
        if events < 15 or not len(p):
            cuts[j] = cuts[j - 1] if j else 0.5
        else:
            want = min(len(p), max(1, round(events * frequency)))
            i = len(p) - want
            p.partition(i)
            cuts[j] = np.clip(p[i], 0.01, 0.98)
        eligible &= probs[:, j] >= cuts[j]
    return cuts


def estimate(items: list[dict], weight: float) -> dict[float, np.ndarray]:
    """Fit each layer using its own observation support and common locations."""
    result = {f: np.empty((HEADS, len(LEVELS)), np.float32) for f in FREQUENCIES}
    for k in range(HEADS):
        obs = np.concatenate([it["tgt"][it["common"][:, k], k] for it in items])
        p = np.concatenate([
            (1.0 - weight) * it["p_r12"][it["common"][:, k], k]
            + weight * it["p_unet"][it["common"][:, k], k]
            for it in items
        ], axis=0)
        for freq in FREQUENCIES:
            result[freq][k] = nested_cuts(p, obs, freq)
    return result


def combine(item: dict, params: dict, curve: Tracked) -> tuple[np.ndarray, np.ndarray]:
    """Apply issue-time inputs only. The trajectory uses observed launch structure."""
    if item["lead"] <= 3:
        return item["f_r12"], item["p_r12"]
    weight = params["weight"]
    if not 0 <= weight <= 1:
        raise ValueError("Invalid blend weight")
    probs = (1.0 - weight) * item["p_r12"] + weight * item["p_unet"]
    values = forecast(probs, np.asarray(params["cuts"], dtype=np.float32), item["init"])
    if params["tracked"]:
        if "trajectory" in item:
            values = curve.blend(values, *item["trajectory"], item["lead"])
        else:
            values = curve.apply(
                item["rows"], item["cols"], item["delta"], item["lead"], item["init"], item["motion"], values
            )
    return values, probs


def metrics(item: dict, field: np.ndarray, probability: np.ndarray) -> np.ndarray:
    valid = item["common"]
    if not np.isfinite(field[valid]).all():
        raise ValueError("Invalid output at a common measured cell")
    return echo_metrics.counts(
        item["rows"], item["cols"], np.where(valid, item["tgt"], np.nan),
        np.where(valid, field, np.nan), probability
    )


def select_band(items: list[dict], curve: Tracked) -> list[tuple[dict, np.ndarray]]:
    """Score actual postprocessed fields on the development split only."""
    if not items or not all(20250101 <= it["day"] < 20260101 for it in items):
        raise ValueError("Expected only 2025 development cases")
    for it in items:
        it["trajectory"] = transport(
            it["rows"], it["cols"], it["delta"], it["lead"], it["init"], it["motion"], curve.window
        )
    candidates = []
    for weight in WEIGHTS:
        choices = estimate(items, weight)
        for frequency, cuts in choices.items():
            totals = [[], []]
            params = dict(weight=weight, frequency=frequency, cuts=cuts.tolist(), tracked=False)
            for it in items:
                plain, prob = combine(it, params, curve)
                tracked = curve.blend(plain, *it["trajectory"], it["lead"])
                for i, output in enumerate((plain, tracked)):
                    totals[i].append(metrics(it, output, prob))
            for i, counts in enumerate(totals):
                candidates.append((dict(params, tracked=bool(i)), np.sum(counts, axis=0)))
        LOG.info("Scored %d development cases at blend %.2f", len(items), weight)
    return candidates


def objective(groups: dict) -> tuple[bool, float]:
    """Consider both event placement and neighborhood overlap at both thresholds."""
    score = 0.0
    for band, weight in (("4-6", 1.0), ("7-12", 1.0), ("1-12", 1.5)):
        for thr in ("20", "35"):
            ref = groups[band]["r12_track"]["reflectivity"][thr]
            cand = groups[band]["storm_unet_track"]["reflectivity"][thr]
            score += weight * (
                cand["csi"] - ref["csi"] + 1.2 * (cand["fss_33km"] - ref["fss_33km"])
                - 0.1 * abs(cand["bias"] - 1.0)
            )
    return _check_v2_gates(groups)["passed"], score


def select(items: list[dict], curve: Tracked) -> dict:
    if not all(20250101 <= it["day"] < 20260101 for it in items):
        raise ValueError("Cannot select on verification years")
    early = np.sum([metrics(it, it["f_r12"], it["p_r12"]) for it in items if it["lead"] <= 3], axis=0)
    options, base = {}, {}
    for key, (lo, hi) in BANDS.items():
        sub = [it for it in items if lo <= it["lead"] <= hi]
        base[key] = np.sum([metrics(it, it["f_r12"], it["p_r12"]) for it in sub], axis=0)
        options[key] = select_band(sub, curve)
    base["1-12"] = early + base["4-6"] + base["7-12"]
    refs = {key: echo_metrics.summarize(val) for key, val in base.items()}
    best, answer = (False, -np.inf), {}
    for (a, ac), (b, bc) in itertools.product(options["4-6"], options["7-12"]):
        counts = {"4-6": ac, "7-12": bc, "1-12": early + ac + bc}
        groups = {
            k: {"r12_track": refs[k], "storm_unet_track": echo_metrics.summarize(val)}
            for k, val in counts.items()
        }
        score = objective(groups)
        if score > best:
            best = score
            answer = dict(bands={"4-6": a, "7-12": b}, dev=groups, objective=score, cases=len(items))
    if not answer:
        raise ValueError("No valid storm candidates")
    return answer


def audit(items: list[dict], bands: dict, curve: Tracked) -> tuple[np.ndarray, ...]:
    """Pair every eligible pixel. The Brier score uses the actual mixed probabilities."""
    if not items or any(it["day"] < 20260101 for it in items):
        raise ValueError("Unexpected storm verification period")
    mixed = []
    for it in items:
        config = bands["4-6" if it["lead"] <= 6 else "7-12"]
        values, probs = combine(it, config, curve)
        if not np.isfinite(values[it["common"]]).all():
            raise ValueError("Missing new pixels on shared radar support")
        mixed.append(dict(it, f_unet=values, p_unet=probs))
    return (*_score_items(mixed, curve=None, use_hybrid=True), _mae_list(items, "f_r12"),
            _mae_list(items, "motion"), np.array([i["lead"] for i in items]), np.array([i["week"] for i in items]))


def summarize(stats: tuple[np.ndarray, ...]) -> dict:
    groups = _summarize_counts(*stats, with_ci=True)
    return dict(cases=len(stats[-1]), weeks=len(np.unique(stats[-1])), groups=groups, gate=_check_v2_gates(groups))


def frozen() -> dict:
    return {
        "source": sha(SOURCE),
        "train": sha(SOURCE.with_name("train_storm_unet_v3.py")),
        "inference": sha(SOURCE.with_name("storm_unet.py")),
        "readers": sha(SOURCE.with_name("storm_unet_track.py")),
        "decoder": sha(SOURCE.with_name("storm_model.py")),
        "tracking": sha(SOURCE.with_name("storm_track.py")),
        "weights": [sha(OUT / f"network-{i}.pt") for i in (1, 2)],
        "base": [sha(TRACK_DIR / name) for name in ("selection.json", "network-1.pt", "network-2.pt", "cutoffs.npy")],
        "train_tiles": sha(TILES / "train_f4_12/meta.json"),
        "development_tiles": sha(TILES / "development/meta.json"),
    }


def run(mode: str) -> None:
    device = training_device()
    selection = OUT / "selection.json"
    report = OUT / "verification.json"
    if (selection if mode == "select" else report).exists():
        raise FileExistsError("Refusing to replace a frozen result")
    if mode == "verify":
        receipt = json.loads(selection.read_bytes())
        if receipt["frozen"] != frozen():
            raise ValueError("Changed weights, inference or selection")
    models = [load_checkpoint(OUT / f"network-{i}.pt", device)[0] for i in (1, 2)]
    curve = Tracked.load(json.loads((TRACK_DIR / "selection.json").read_text())["detail"])
    args = (models, np.load(PARENT / "cutoffs.npy"), read_models(TRACK_DIR), read_cuts(TRACK_DIR), curve, device)

    def spatial(split: str, ranks: tuple[int, ...]) -> list[dict]:
        store = TileStore(TILES / split)
        cases = _index_cases(SPATIAL_BASE / split, ranks)
        return _precompute_from_store(store, cases, *args)

    if mode == "select":
        result = select(spatial("development", (1, 2, 3, 4)), curve)
        selection.write_text(json.dumps(dict(
            frozen=frozen(), model="StormUNet-v3", selected_utc=datetime.now(UTC).isoformat(), **result
        ), indent=2, allow_nan=False))
        LOG.info("2025 selection %s, digest %s", result["objective"], sha(selection))
        return

    from . import train_storm_unet as training
    training.CACHE_DIR = TILES
    training.build_split("check", [1, 2, 3, 4, 5, 6])
    bands = receipt["bands"]
    cohorts = {}
    def record(name: str, stats: tuple[np.ndarray, ...]) -> None:
        cohorts[name] = summarize(stats)
        summary = cohorts[name]
        LOG.info("%s %d cases. Failed checks %s", name, summary["cases"],
                 [k for k, ok in summary["gate"]["checks"].items() if not ok])
        np.savez_compressed(OUT / f"{name}.npz", *stats)

    record("spatial_check", audit(spatial("check", (1, 2, 3, 4, 5, 6)), bands, curve))
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    with np.load(CONTEXT, allow_pickle=False) as ctx:
        loc = ctx["xyz"].astype(np.float32)
    tests = []
    for key in ("echo-audit-v2a", "echo-audit-v2b"):
        stats = audit(_load_audit_cohort(AUDIT_BASE / key, loc, *args), bands, curve)
        tests.append(stats)
        record(key, stats)
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
    record("pooled", tuple(np.concatenate(v, axis=0) for v in zip(*tests, strict=True)))
    passed = all(cohorts[k]["gate"]["passed"] for k in ("spatial_check", "pooled"))
    report.write_text(json.dumps(dict(
        verified_utc=datetime.now(UTC).isoformat(), cohorts=cohorts, selection_sha256=sha(selection),
        passes_tile_checks=passed, production_approved=False,
    ), indent=2, allow_nan=False))
    LOG.info("Tile checks passed %s. Continental verification is separate.", passed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["select", "verify"])
    run(parser.parse_args().mode)
