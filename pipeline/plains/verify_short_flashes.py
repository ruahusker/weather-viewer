"""Score a frozen 1–3 hour flash intensity forecast against new GLM windows.

Keep the longer-range decision independent. Both alternatives use exactly the
same locations and times, including their observed zeroes. Whole three-day
blocks stay together when resampling the difference in squared error.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .flash_potential import FIELD, Potential
from .fusion import Module
from .fusion_data import pair_block
from .observations import hour
from .reforecast import Replay
from .release import digest
from .short_flashes import ARCHIVE, LEADS, REGISTRATION, cases, eligible, plan
from .train_flash_potential import counts, forecasts

LOG = logging.getLogger(__name__)


def pairs(replay: Replay) -> np.ndarray:
    """Reject secondary starts at the verification times of earlier forecasts."""
    hours = cases()
    files = {hour(t): ARCHIVE / t.strftime("%Y%m%d%H.npz") for t in hours}
    existing = {t: p for t, p in files.items() if p.is_file()}
    starts = np.array([hour(t) for t in hours[::4]])
    if starts.min() < replay.start or starts.max() + 3 >= replay.end:
        raise ValueError("Confirmation windows outside reserved period")
    groups = []
    for first, last, data in replay.blocks():
        use = [p for t, p in existing.items() if first <= t < last + 3]
        if not use:
            continue
        block = pair_block(replay, "glm", first, last, data, use)
        groups.append(block[np.isin(block["start"], starts)])
    if not groups:
        raise ValueError("No matching observations")
    rows = np.concatenate(groups)
    if not len(rows) or not np.isin(rows["lead"], LEADS).all():
        raise ValueError("Expected hours 1 through 3")
    expected = {
        (s, h) for s in starts if s in existing for h in LEADS if s + h in existing
    }
    matched, sizes = np.unique(
        np.stack((rows["start"], rows["lead"]), axis=1), axis=0, return_counts=True
    )
    if set(map(tuple, matched)) != expected or len(set(sizes)) != 1:
        raise ValueError("Incomplete sample of registered forecasts")
    return rows


def score(
    starts: np.ndarray,
    leads: np.ndarray,
    truth: np.ndarray,
    activity: np.ndarray,
    reference: np.ndarray,
    climate: float,
) -> dict:
    """Compare an intensity network with the same probability times a constant."""
    if (
        not len(starts)
        or not np.isin(leads, LEADS).all()
        or not np.isfinite(climate)
        or climate < 0
        or any(
            a.shape != starts.shape or not np.isfinite(a).all() or (a < 0).any()
            for a in (leads, truth, activity, reference)
        )
    ):
        raise ValueError("Invalid GLM forecast pairs")
    y = truth.astype(np.float64)
    trained = (activity - y) ** 2
    fixed = (reference - y) ** 2
    flat = (climate - y) ** 2

    def metrics(mask: np.ndarray) -> dict:
        if not mask.any() or not fixed[mask].sum() or not flat[mask].sum():
            raise ValueError("No verification or undefined reference skill")
        return {
            "rows": int(mask.sum()),
            "days": len(np.unique(starts[mask] // 24)),
            "positive": int((y[mask] > 0).sum()),
            "observed": float(y[mask].mean()),
            "predicted": float(activity[mask].mean()),
            "mse": float(trained[mask].mean()),
            "occurrence_mse": float(fixed[mask].mean()),
            "constant_mse": float(flat[mask].mean()),
            "gain": float(1 - trained[mask].sum() / fixed[mask].sum()),
            "constant_skill": float(1 - trained[mask].sum() / flat[mask].sum()),
        }

    # Undo the reserved 36-hour offset to group by original 3-day sampling block.
    blocks, idx = np.unique((starts - 36) // 72, return_inverse=True)
    losses = np.bincount(idx, weights=trained)
    baseline = np.bincount(idx, weights=fixed)
    draws = np.random.default_rng(5226).integers(len(blocks), size=(5000, len(blocks)))
    denom = baseline[draws].sum(1)
    if (denom <= 0).any():
        raise ValueError("Insufficient blocks with measured flash activity")
    improvement = 1 - losses[draws].sum(1) / denom
    return {
        "all": metrics(np.ones(len(y), bool)),
        "leads": {str(h): metrics(leads == h) for h in LEADS},
        "blocks": len(blocks),
        "interval95": np.percentile(improvement, [2.5, 97.5]).tolist(),
    }


def run(source: Path, models: Path, destination: Path) -> None:
    rules = plan(models)
    descriptor = ARCHIVE / "plan.json"
    if (
        digest(descriptor) != REGISTRATION
        or json.loads(descriptor.read_bytes()) != rules
    ):
        raise ValueError("Changed forecast models, scoring plan or observation windows")
    replay = Replay(source, independent=True)
    net = Potential.load(models / "flash_potential.pt")
    prior = net.info["selection"]
    if (
        prior["end"] > replay.start
        or net.info.get("products") != [FIELD]
        or net.info["weights"] != {k: rules["models"][k] for k in ("flash", "glm")}
        or any(
            prior[k] != replay.meta[k]
            for k in ("members", "terrain", "calibration", "softness", "projection")
        )
    ):
        raise ValueError("Incompatible or overlapping training and verification data")
    flash = Module.load(models / "flash.pt", "flash")
    glm = Module.load(models / "glm.pt", "glm")
    rows = pairs(replay)
    truth, intervals = counts(rows, ARCHIVE)
    results = {}
    for mode, correction in (("direct", None), ("adjusted", glm)):
        activity, fixed = forecasts(net, rows, flash, correction)
        results[mode] = score(
            rows["start"], rows["lead"], truth, activity, fixed, net.info["mean"]
        )
        LOG.info(
            "%s gain %.4f, interval %s",
            mode,
            results[mode]["all"]["gain"],
            results[mode]["interval95"],
        )
    passed = eligible(results, rules)
    report = {
        "version": 1,
        "approved": passed,
        "registration": REGISTRATION,
        "models": rules["models"],
        "leads": list(LEADS),
        "intervals": intervals,
        "files": sum(
            (ARCHIVE / (key + ".npz")).is_file() for key in rules["intervals"]
        ),
        "planned": len(rules["intervals"]),
        "scores": results,
    }
    temp = destination.with_suffix(".partial")
    temp.write_text(json.dumps(report, allow_nan=False, indent=2))
    temp.replace(destination)
    LOG.info("Approved hours 1 to 3 only: %s", passed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("destination", type=Path)
    run(**vars(parser.parse_args()))
