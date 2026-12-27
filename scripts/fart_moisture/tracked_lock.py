"""Pre-register the short-range recovery rule without opening radar outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_moisture import tracked_blend, tracked_score
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
FORECASTS = {
    "v2a": ("c97b9980219495dac8613e5583745f0874030b96290e48643fc67e35e244ad3d", 996),
    "v2b": ("9e031ecc8bef64a5516475cdb86fd8634b15452baf3cdd2a2cbfe6d0736ef172", 983),
}
CODE = (
    "tracked_blend",
    "tracked_score",
    "tracked_lock",
    "tracked_grid",
    "tracked_cases",
    "tracked_weather",
    "tracked_labels",
    "metrics",
    "placement",
)
SEED = tracked_score.SEED
CHOICE = "light"


def arms() -> dict[str, tracked_blend.Detail]:
    methods = tracked_blend.fringes()
    return {k: methods[k] for k in dict.fromkeys(("band", CHOICE))}


def design() -> dict:
    return {
        "version": 1,
        "code": {k: sha(Path(__file__).with_name(k + ".py")) for k in CODE},
        "development": tracked_score.DEV,
        "seed": SEED,
        "controls": list(tracked_score.CONTROLS),
        "candidates": {k: asdict(v) for k, v in arms().items()},
        "choice": CHOICE,
        "primary": "paired composite FSS at 20 dBZ on 33 km squares over F04-09",
        "inference": "aggregate counts by valid UTC week, all interior valid cells and sites, 3000 paired draws, 95 percent two-sided interval",
        "expect": "lower interval above zero for primary, better CSI, FAR and equal-area FSS point estimates, no loss at 35 or 45 dBZ, inspect 5 dBZ, 1 km, lead, cohort, season, motion and morphology before any decision",
        "stamp_range": ["2026122707", "2026122719"],
    }


def prediction(row: dict) -> tuple[np.ndarray, str]:
    h = int(row["lead"])
    if not 4 <= h <= 12 or instant(int(row["issue"]) + h).year != 2026:
        raise ValueError("Outside the test cohort")
    fields = tracked_score.predict(row, arms())
    public = fields[0]
    chosen = fields[-1]
    if (
        not np.isfinite(fields).all()
        or np.any((chosen >= 34) != (public >= 34))
        or np.any(chosen[public >= 34] != public[public >= 34])
    ):
        raise ValueError("Unexpected outcome of the strong-echo guard")
    if h >= 10 and not np.array_equal(chosen >= 20, public >= 20):
        raise ValueError("Correction outlived its 20 dBZ window")
    return fields, hashlib.sha256(
        np.rint(fields * 100).astype("<i2").tobytes()
    ).hexdigest()


def write(path: Path, record: dict) -> None:
    content = json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"{path} differs from this design")
    else:
        with path.open("x") as fp:
            fp.write(content)


def seal(root: Path, output: Path) -> None:
    lock = design()
    cohorts = {}
    seen = set()
    for name, (sig, total) in FORECASTS.items():
        src = root / name / f"sharpen-{SEED}"
        index = src / "receipt.json"
        if sha(index) != sig:
            raise ValueError("Wrong inputs")
        files = json.loads(index.read_bytes())["files"]
        if len(files) != total:
            raise ValueError("Incomplete test")
        final = {}
        for file, key in sorted(files.items()):
            if sha(src / file) != key:
                raise ValueError("Changed forecast")
            with np.load(src / file, allow_pickle=False) as z:
                row = {k: z[k] for k in z.files}
            event = (str(row["site"]), int(row["issue"]) + int(row["lead"]))
            if event in seen:
                raise ValueError("Repeated station and valid time")
            seen.add(event)
            _, final[file] = prediction(row)
        dest = root / name / "chosen.json"
        write(dest, final)
        cohorts[name] = {"inputs": sig, "forecasts": sha(dest), "count": len(files)}
        LOG.info("Sealed %s %d %s", name, len(files), sha(dest))
    write(output, {**lock, "cohorts": cohorts})
    LOG.info("Decision %s", sha(output))


def check(lock: Path, signature: str) -> dict:
    if sha(lock) != signature:
        raise ValueError("Wrong decision")
    record = json.loads(lock.read_bytes())
    cohorts = record.pop("cohorts")
    if record != design() or set(cohorts) != set(FORECASTS):
        raise ValueError("Unrecognized design")
    for name, (sig, total) in FORECASTS.items():
        if cohorts[name]["inputs"] != sig or cohorts[name]["count"] != total:
            raise ValueError("Unknown cohort")
    return cohorts


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    seal(args.folder, args.output)
