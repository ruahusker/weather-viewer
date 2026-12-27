"""Audit frozen forecast weights, independent periods and paired FSS intervals."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.fart_moisture.metrics import THRESHOLDS, TOTALS, paired
from scripts.fart_moisture.samples import PLAN_HASH

LOCK = "812b82885672b56931514d77bd4aa7557aff1204d4e9d45709c545663ce3e1e4"


def analyze(path: Path, lock: dict, split: str) -> tuple[dict, set[int]]:
    expected = {"test": (11560, 343), "replication": (2520, 653)}
    with np.load(path, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        methods = list(f["methods"])
        t = f["valid"]
        h = f["leads"]
        totals = f["scores"]
        if (
            list(f["levels"]) != list(THRESHOLDS)
            or list(f["columns"]) != list(TOTALS)
            or meta["split"] != split
            or meta["seed"] != lock["seed"]
            or meta["rosters"] != PLAN_HASH
            or lock["rosters"] != PLAN_HASH
            or meta["conditions"] != lock["test"]
            or methods != [lock["reference"], *lock["test"]]
            or {k: v["sha256"] for k, v in lock["fits"].items()} != meta["calibration"]
            or expected[split] != (len(t), len(set(t)))
        ):
            raise ValueError("Scores do not match the preregistered trial")
        if len(
            {(a, int(b), int(c)) for a, b, c in zip(f["sites"], t, h, strict=True)}
        ) != len(t):
            raise ValueError("Duplicate cases")
        error, cfl, low = f["budget"].T
    out = {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cases": len(t),
        "hours": len(set(t)),
        "max_residual": float(error.max()),
        "largest_cfl": float(cfl.max()),
        "min_water": float(low.min()),
    }
    for group, sel in {"late": h >= 36, "short": h < 36, "all": h > 0}.items():
        scalar, samples = paired(totals[sel], t[sel], draws=10000)
        out[group] = sec = {"cases": int(sel.sum()), "hours": len(set(t[sel]))}
        for level in (20, 35):
            k = THRESHOLDS.index(level)
            sec[level] = row = {}
            for key in ("primary", "simple"):
                i = methods.index(lock[key])
                target = methods[i]
                row[target] = entry = {"fss33": float(scalar[i, k, 0])}
                for reference in (
                    lock["reference"],
                    lock["simple"],
                    lock["matched"],
                    "area_fixed",
                    "area_moving",
                ):
                    if target == reference:
                        continue
                    j = methods.index(reference)
                    delta = samples[:, i, k, 0] - samples[:, j, k, 0]
                    entry[reference] = [
                        float(scalar[i, k, 0] - scalar[j, k, 0]),
                        *np.quantile(delta, [0.0125, 0.9875]).tolist(),
                    ]
    return out, set(t.tolist())


def study(root: Path, lock_file: Path) -> dict:
    if hashlib.sha256(lock_file.read_bytes()).hexdigest() != LOCK:
        raise ValueError("Unexpected selection")
    lock = json.loads(lock_file.read_bytes())
    a, ta = analyze(root / "main.npz", lock, "test")
    b, tb = analyze(root / "repeat.npz", lock, "replication")
    if ta & tb:
        raise ValueError("Held-out hours overlap")
    return {"lock": LOCK, "main": a, "replication": b}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lock_file", type=Path)
    args = parser.parse_args()
    (args.root / "audit.json").write_text(
        json.dumps(study(args.root, args.lock_file), indent=1, allow_nan=False) + "\n"
    )
