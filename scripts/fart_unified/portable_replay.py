"""Compare a complete private replay with the signed development maps.

Use the original stored two-scan radar features, independently reconstruct
surface and ABI features and compare both to the M5 input where present.
After issuing the paired map, check classification and intensity drift.
This tool accepts only the earlier development calendars.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    arrays,
    dry_diagnosis,
    history_maps,
    local,
    portable_model,
    satellite,
    trio_score,
    window_maps,
)
from scripts.fart_unified import portable_weather as weather

LOG = logging.getLogger(__name__)


def direct(root: Path, g: str, case: weather.Issued) -> dict:
    """Match earlier launch radar. Reject any mismatch where both pairs exist."""
    row = case.row
    keys = (row.s, row.h)
    folder = root / "unified" / g
    ref = arrays.receipt(root, g, "radar", arrays.PAIRED[g])
    _, old = arrays.read_file(folder / "radar", ref, row.t, "features", keys)
    with np.load(folder / "radar" / f"{row.t}.npz", allow_pickle=False) as z:
        src = z["sources"]
    n = len(local.CHANNELS)
    current = case.atmospheric[..., -n:]
    if old.shape != current.shape or len(src) != len(old) or not np.isfinite(old).all():
        raise ValueError("Incomplete two-scan forecast")
    both = np.array(
        [
            bool(case.inputs["radar"][k]) and bool(v)
            for k, v in zip(row.s, src, strict=True)
        ]
    )
    for k, v in zip(row.s[both], src[both], strict=True):
        if case.inputs["radar"][k] != str(v):
            raise ValueError("Different radar archive")
    case.inputs["radar"] = {str(k): str(v) for k, v in zip(row.s, src, strict=True)}
    result = {
        "two_scan_cases": int(np.sum(src != "")),
        "compared": int(both.sum()),
        "max": float(
            np.abs(current[both].astype("f") - old[both].astype("f")).max(initial=0)
        ),
    }
    current[:] = old
    if (folder / "inputs" / f"{row.t}.npz").is_file():
        rec = arrays.receipt(root, g, "inputs", arrays.INPUTS[g])
        _, features = arrays.read_file(folder / "inputs", rec, row.t, "features", keys)
        with np.load(folder / "inputs" / f"{row.t}.npz", allow_pickle=False) as z:
            if (
                str(z["station"]) != case.inputs["reports"]
                or str(z["abi"]) != case.inputs["abi"]
            ):
                raise ValueError("Different image or station archive")
        delta = np.abs(features.astype("f") - case.atmospheric[..., :-n].astype("f"))
        result["atmosphere"] = {
            "max": float(delta.max()),
            "changed": int((delta > 0).sum()),
            "count": int(delta.size),
            "mean": float(delta.mean()),
        }
    return result


def validate_reference(
    case: weather.Issued,
    original: np.ndarray,
    trial: np.ndarray,
    current: np.ndarray,
    past: np.ndarray,
) -> dict:
    """Preserve the number of changed cells separately from the net area."""
    row = case.row
    row.validate(trial)
    if not np.array_equal(row.mask, past) or not np.array_equal(row.h, current):
        raise ValueError("Wrong replay geometry or hours")
    result = {}
    for low, high in [(13, 15), (16, 35), (36, 60), (13, 60)]:
        valid = (
            row.mask & (row.h[:, None, None] >= low) & (row.h[:, None, None] <= high)
        )
        if not valid.any():
            continue
        check = weather.differences(original, trial, valid)
        near = valid & (trial >= 5) & (original >= 5)
        check["active_max"] = float(
            np.max(np.abs(trial[near] - original[near]), initial=0)
        )
        result[f"{low}-{high}"] = check
    return result


def run(root: Path, g: str, offset: int, use_saved: bool) -> str:
    if g not in satellite.PLANS:
        raise ValueError("Development only")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    plan = satellite.PLANS[g]
    info = cases.load(root, g, plan)
    roster = sorted(cases.launches(info))
    if not 0 <= offset < len(roster):
        raise ValueError("Unknown development launch")
    t = roster[offset]
    target = root / "unified" / "portable" / g
    target.mkdir(exist_ok=True, parents=True)
    name = "stored-v3" if use_saved else "rebuilt-v3"
    policy = {
        "forecast": portable_model.design(),
        "source": digest(Path(__file__)),
        "plan": plan,
        "radar": arrays.PAIRED[g],
        "choice": name,
        "inputs": arrays.INPUTS[g],
        "comparison": dry_diagnosis.PINS[g],
    }
    sig = freeze(target / f"{name}-method.json", policy)
    start = time.monotonic()
    m = portable_model.Model(root)
    case = m.inputs(root, info, t, root / "unified", check=True)
    sensor = direct(root, g, case)
    if use_saved:
        if not sensor.get("atmosphere"):
            raise ValueError("Need original atmospheric predictors")
        case.atmospheric = arrays.Forecasts(root, g).get(t).data
    mid = time.monotonic()
    LOG.info("Original %d %.1fs, %s", t, mid - start, sensor)
    trial = m.forecast(case)
    end = time.monotonic()
    LOG.info("Comparison %d %.1fs", t, end - mid)
    control = weather.parity(root, g, case)
    folder = window_maps.folder(root, g, portable_model.NAME)
    rec = archive.read(folder / "receipt.json", policy["comparison"])
    reader = history_maps.Forecasts(root, g)
    x, _ = reader.get(t)
    earlier = trio_score.additional(folder, rec, t, x)
    check = validate_reference(case, earlier, trial, x.h, x.mask)
    LOG.info(
        "Control %s, trial %s",
        control["base"]["thresholds"],
        check["13-60"]["thresholds"],
    )
    return freeze(
        target / f"{t}-{name}.json",
        {
            "method": sig,
            "issue": t,
            "group": g,
            "sensors": sensor,
            "base": control,
            "candidate": check,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=satellite.PLANS)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--saved", action="store_true")
    a = p.parse_args()
    LOG.info("Reproduction %s", run(a.root, a.group, a.offset, a.saved))
