"""Research-only intensity calibration after tracking for StormUNet.

Keep the learned trajectories, original F01–03 forecasts and original pass
criteria. Use a continuous monotone mapping to match measured areas separately
at 20 and 35 dBZ. Select only on 2025. Evaluate frozen settings on three
separate 2026 site samples before considering any full-domain deployment.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from . import storm_ensemble_v3 as ensemble
from .storm_cases import CONTEXT, sha
from .storm_model import read_cuts, read_models
from .storm_track import Tracked
from .storm_unet import load_checkpoint
from .storm_unet_track import (
    AUDIT_BASE,
    _index_cases,
    _load_audit_cohort,
    _mae_list,
    _precompute_from_store,
    _score_items,
)
from .train_storm_unet import TRACK_DIR, TileStore

LOG = logging.getLogger(__name__)
OUT = ensemble.OUT.parent / "storm_v4"
RATES = (0.70, 0.85, 1.0, 1.15, 1.30)
WEIGHTS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def remap(values: np.ndarray, anchors: tuple[float, float]) -> np.ndarray:
    """Adjust intensity only. Preserve echo footprints and missing samples."""
    lo, hi = anchors
    if values.ndim != 2 or values.shape[1] != 3 or not 10 <= lo <= 27 or not 29 <= hi <= 45:
        raise ValueError("Invalid intensity calibration")
    result = values.copy()
    observed = result[:, 0] >= 5
    source = values[observed, 0]
    corrected = np.round(np.interp(source, [5, lo, hi, 75], [5, 20, 35, 75]), 2)
    # Quantization must not move a sample just below a knot into an event.
    result[observed, 0] = np.minimum(corrected, np.where(source < lo, 19.99, np.where(source < hi, 34.99, 75)))
    both = np.isfinite(result[:, :2]).all(axis=1)
    result[both, 1] = np.minimum(result[both, 1], result[both, 0])
    return result


def thresholds(field: np.ndarray, obs: np.ndarray) -> dict[float, tuple[float, float]]:
    """Estimate knots from the tracked composite, including the motion update."""
    if (field.ndim != 1 or field.shape != obs.shape or not np.isfinite(field).all()
            or not np.isfinite(obs).all() or (obs >= 35).sum() < 15):
        raise ValueError("Insufficient calibration support")
    ordered = np.sort(field)

    def knot(dbz: int, rate: float, lower: float, upper: float) -> float:
        count = min(len(field), max(1, round(rate * int((obs >= dbz).sum()))))
        return float(ordered[-count].clip(lower, upper))

    return {r: (knot(20, r, 10, 27), knot(35, r, 29, 45)) for r in RATES}


def raw(item: dict, settings: dict, curve: Tracked) -> tuple[np.ndarray, np.ndarray]:
    """Use the deployed tracker directly when the learned contribution is zero."""
    if item["lead"] <= 3 or settings["weight"] == 0:
        return item["f_r12"], item["p_r12"]
    return ensemble.combine(item, settings, curve)


def predict(item: dict, settings: dict, curve: Tracked) -> tuple[np.ndarray, np.ndarray]:
    field, probs = raw(item, settings, curve)
    if item["lead"] <= 3:
        return field, probs
    return remap(field, settings["anchors"]), probs


def _tally(items: list[dict], fields: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    # The first row is the entire sample. Each remaining row removes one
    # successive calendar quarter from scoring, with settings held fixed.
    counts = np.stack([
        ensemble.metrics(item, field, probs)[0, 1:3, :]
        for item, (field, probs) in zip(items, fields, strict=True)
    ])
    quarter = np.array([(item["day"] // 100 % 100 - 1) // 3 for item in items])
    return np.stack([counts[quarter != i].sum(axis=0) for i in range(-1, 4)])


def candidates(items: list[dict], curve: Tracked) -> list[tuple[dict, np.ndarray]]:
    """Select two intensity knots independently for a single common probability blend."""
    if not items or any(not 20250101 <= item["day"] < 20260101 for item in items):
        raise ValueError("Only development cases can select intensity knots")
    for it in items:
        it["trajectory"] = ensemble.transport(
            it["rows"], it["cols"], it["delta"], it["lead"], it["init"], it["motion"], curve.window
        )
    truth = np.concatenate([it["tgt"][it["common"][:, 0], 0] for it in items])
    result = []
    for weight in WEIGHTS:
        cuts = ensemble.estimate(items, weight)[1.0].tolist() if weight else []
        conf = dict(weight=weight, cuts=cuts, tracked=True)
        initial = [raw(it, conf, curve) for it in items]
        sample = np.concatenate([
            field[it["common"][:, 0], 0] for it, (field, _) in zip(items, initial, strict=True)
        ])
        knots = thresholds(sample, truth)
        # Include identity and tie each count to the intensity threshold it
        # represents. Monotone linear interpolation cannot cross the other
        # anchor, including after rounding to the 0.01 dBZ published grid.
        knots[0.0] = (20.0, 35.0)
        table = {
            rate: _tally(items, [(remap(a, anchors), p) for a, p in initial])
            for rate, anchors in knots.items()
        }
        for r1 in knots:
            for r2 in knots:
                anchors = [knots[r1][0], knots[r2][1]]
                totals = np.stack([table[r1][:, 0], table[r2][:, 1]], axis=1)
                result.append((dict(conf, anchors=anchors, rates=[r1, r2]), totals))
        LOG.info("Scored %d cases, probability blend %.1f", len(items), weight)
    return result


def skill(counts: np.ndarray) -> np.ndarray:
    """CSI, neighborhood skill and frequency bias, with shared support."""
    obs, pred, hit, num, den = (counts[..., i] for i in (1, 2, 3, 9, 10))
    return np.stack([
        hit / np.maximum(1, obs + pred - hit), num / np.maximum(1.0e-10, den), pred / np.maximum(1, obs)
    ], axis=-1)


def select(items: list[dict], curve: Tracked) -> dict:
    if not items or any(not 20250101 <= it["day"] < 20260101 for it in items):
        raise ValueError("Expected only 2025 development data")
    groups = [[it for it in items if lo <= it["lead"] <= hi] for lo, hi in ((1, 3), (4, 6), (7, 12))]
    earlier, middle, later = [_tally(g, [(i["f_r12"], i["p_r12"]) for i in g]) for g in groups]
    a, b = (candidates(g, curve) for g in groups[1:])
    x, y = (np.stack([c for _, c in choices]) for choices in (a, b))
    # Score the full time window from pooled counts. Averaging the band
    # scores directly can select a candidate that degrades overall FSS.
    sa = skill(x)[:, None]
    sb = skill(y)[None, :]
    overall = skill(earlier + x[:, None] + y[None, :])
    da, db, total = sa - skill(middle), sb - skill(later), overall - skill(earlier + middle + later)
    valid = (
        (da[:, :, 0, :, :2] >= -0.005).all(axis=(-1, -2))
        & (db[:, :, 0, :, :2] > 0).all(axis=(-1, -2))
        & (total[:, :, 0, :, :2] > 0).all(axis=(-1, -2))
    )
    penalty = 0.
    for metric in (sa, sb):
        freq = metric[..., 2]
        valid &= ((freq[:, :, 0] >= 0.65) & (freq[:, :, 0] <= 1.35)).all(axis=-1)
        penalty = penalty + np.abs(np.log(np.maximum(0.01, freq))).mean(axis=(-2, -1))
    # Balance pooled gain with performance when scoring without any one
    # season. Penalize over- and under-forecast area symmetrically.
    gains = (da + db + 2 * total)[..., :2]
    score = (gains * [1.0, 1.8]).mean(axis=(-1, -2))
    value = 0.6 * score[:, :, 0] + 0.4 * score[:, :, 1:].min(axis=-1) - 0.09 * penalty
    if valid.any():
        value[~valid] = -np.inf
    ia, ib = np.unravel_index(int(np.argmax(value)), value.shape)
    return dict(
        bands={"4-6": a[ia][0], "7-12": b[ib][0]}, objective=float(value[ia, ib]),
        cases=len(items), combinations=int(value.size), passing=int(valid.sum()),
    )


def audit(items: list[dict], bands: dict, curve: Tracked, *, development: bool = False) -> tuple[np.ndarray, ...]:
    """Use shared support and compare the exact quantized predictions."""
    if not items or not all(
        (20250101 <= it["day"] < 20260101) if development else (20260101 <= it["day"] < 20270101)
        for it in items
    ):
        raise ValueError("Unexpected calibration or verification year")
    forecasts = []
    for item in items:
        cfg = bands["4-6" if item["lead"] <= 6 else "7-12"]
        field, probs = predict(item, cfg, curve)
        if not np.isfinite(field[item["common"]]).all():
            raise ValueError("Missing echo over shared coverage")
        forecasts.append(dict(item, f_unet=field, p_unet=probs))
    return (
        *_score_items(forecasts, curve=None, use_hybrid=True),
        _mae_list(items, "f_r12"), _mae_list(items, "motion"),
        np.array([i["lead"] for i in items]), np.array([i["week"] for i in items]),
    )


def frozen() -> dict:
    here = Path(__file__)
    return dict(
        training=ensemble.frozen(), source=sha(here),
        scoring=[sha(here.with_name(f)) for f in (
            "echo_metrics.py", "train_storm_unet_v2.py", "storm_detail.py", "train_storm_unet.py"
        )],
        initial_cuts=sha(ensemble.PARENT / "cutoffs.npy"),
    )


def run(mode: str) -> None:
    """Freeze a 2025 candidate before accessing any verification inputs."""
    OUT.mkdir(exist_ok=True, parents=True)
    selection, report = OUT / "selection.json", OUT / "verification.json"
    if mode not in ("select", "verify") or (selection if mode == "select" else report).exists():
        raise ValueError("Unexpected mode or existing frozen result")
    if mode == "verify":
        receipt = json.loads(selection.read_bytes())
        if receipt["frozen"] != frozen():
            raise ValueError("The frozen candidate has changed")
    device = ensemble.training_device()
    models = [load_checkpoint(ensemble.OUT / f"network-{i}.pt", device)[0] for i in (1, 2)]
    curve = Tracked.load(json.loads((TRACK_DIR / "selection.json").read_bytes())["detail"])
    args = (models, np.load(ensemble.PARENT / "cutoffs.npy"), read_models(TRACK_DIR), read_cuts(TRACK_DIR), curve, device)

    def spatial(split: str, ranks: tuple[int, ...]) -> list[dict]:
        store = TileStore(ensemble.TILES / split)
        cases = _index_cases(ensemble.SPATIAL_BASE / split, ranks)
        return _precompute_from_store(store, cases, *args)

    if mode == "select":
        dev = spatial("development", (1, 2, 3, 4))
        params = select(dev, curve)
        info = ensemble.summarize(audit(dev, params["bands"], curve, development=True))
        if bool(params["passing"]) != info["gate"]["passed"]:
            raise ValueError("Development scores do not reproduce the selected gates")
        selection.write_text(json.dumps(dict(
            model="StormUNet-v4-calibration", development=info, frozen=frozen(),
            selected_utc=datetime.now(UTC).isoformat(), **params,
        ), indent=2, allow_nan=False))
        LOG.info("Frozen %d development cases, %d passing settings, SHA256 %s",
                 len(dev), params["passing"], sha(selection))
        return

    cohorts = {}

    def record(key: str, stats: tuple[np.ndarray, ...]) -> None:
        cohorts[key] = ensemble.summarize(stats)
        failed = [k for k, ok in cohorts[key]["gate"]["checks"].items() if not ok]
        np.savez_compressed(OUT / f"{key}.npz", *stats)
        LOG.info("%s %d cases, failed checks %s", key, cohorts[key]["cases"], failed)
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    bands = receipt["bands"]
    record("spatial_check", audit(spatial("check", (1, 2, 3, 4, 5, 6)), bands, curve))
    with np.load(CONTEXT, allow_pickle=False) as ctx:
        loc = ctx["xyz"].astype(np.float32)
    pool = []
    for key in ("echo-audit-v2a", "echo-audit-v2b", "echo-audit-v1"):
        stats = audit(_load_audit_cohort(AUDIT_BASE / key, loc, *args), bands, curve)
        record(key, stats)
        if key != "echo-audit-v1":
            pool.append(stats)
    record("pooled", tuple(np.concatenate(v, axis=0) for v in zip(*pool, strict=True)))
    passed = all(cohorts[k]["gate"]["passed"] for k in ("spatial_check", "pooled", "echo-audit-v1"))
    report.write_text(json.dumps(dict(
        verified_utc=datetime.now(UTC).isoformat(), cohorts=cohorts, selection_sha256=sha(selection),
        passes_tile_checks=passed, production_approved=False,
    ), indent=2, allow_nan=False))
    LOG.info("All three tile samples passed %s. Separate national verification still required.", passed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("select", "verify"))
    run(parser.parse_args().mode)
