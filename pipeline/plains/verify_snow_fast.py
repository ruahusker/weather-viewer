"""Replay the deployed snow inference path on the frozen observation archive."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .companions import digest
from .coverage import ROOT
from .snow_fast import SnowFast
from .snowpack import Snow
from .train_snow import BANDS, Cases
from .train_snow_v2 import _bootstrap_ci, _score

LOG = logging.getLogger(__name__)


def verify(source: Path, teacher: Path, cases: Path, parent: Path, out: Path) -> None:
    """Audit only. Predictions remain fixed across all weeks and lead bands."""
    if out.exists():
        raise FileExistsError(out)
    original = json.loads((source / "verification_2026.json").read_bytes())
    meta = json.loads((source / "metadata.json").read_bytes())
    files = {k: digest(source / k) for k in ("metadata.json", "snow_student.npz")}
    teacher_sha = digest(teacher / "selection.json")
    if (
        not original["approved"]
        or not all(original["checks"].values())
        or meta["parent"] != digest(parent / "snow.pt")
        or meta["teacher_selection_sha256"] != teacher_sha
        or original["teacher_selection_sha256"] != teacher_sha
        or original["student_sha256"] != files["snow_student.npz"]
        or meta["student_sha256"] != files["snow_student.npz"]
    ):
        raise ValueError("Snowpack archive does not match selection")
    reference = Snow.load(parent / "snow.pt")
    candidate = SnowFast(source)
    archive = Cases(cases, mode="full", selection=False)
    base, fast, truth, valid, leads = [], [], [], [], []
    for block in archive.blocks:
        for i in range(0, len(block), 65536):
            obs = block[i:i+65536]
            x = obs["x"].astype(np.float32)
            base.append(reference.predict(x))
            fast.append(candidate.predict(x))
            truth.append(obs["truth"].astype(np.float32))
            leads.append(obs["lead"].astype(np.int64))
            valid.append(obs["start"].astype(np.int64) + leads[-1])
    b, f, y, times, hours = map(np.concatenate, (base, fast, truth, valid, leads))
    if times.max() >= archive.meta["end"] or times.min() < archive.meta["trained_until"]:
        raise ValueError("Invalid verification window")
    weeks = times // 168
    event = (y >= 1).astype(np.float64)
    mae = _bootstrap_ci(np.abs(f[:, 0] - y) - np.abs(b[:, 0] - y), weeks)
    brier = _bootstrap_ci((f[:, 1] - event) ** 2 - (b[:, 1] - event) ** 2, weeks)
    scores = {"v2a": _score(b, y), "fast": _score(f, y)}
    bands = {}
    for lo, hi in BANDS:
        m = (hours >= lo) & (hours <= hi)
        bands[f"{lo}-{hi}"] = {"v2a": _score(b[m], y[m]), "fast": _score(f[m], y[m])}
    for key in scores:
        for metric, val in scores[key].items():
            if abs(val - original[key][metric]) > 0.00002:
                raise ValueError(f"Could not reproduce {key} {metric}")
    checks = {
        "lower_errors": all(scores["fast"][k] < scores["v2a"][k] for k in ("depth_mae", "depth_rmse", "brier")),
        "paired_weeks": mae[2] < 0 and brier[2] < 0,
        "parity": meta["torch_numpy_max_abs_diff"] < 1e-4,
        "all_bands": all(
            row["fast"][k] <= row["v2a"][k] * 1.005
            for row in bands.values() for k in ("depth_mae", "brier")
        ),
    }
    report = dict(
        verified_utc=datetime.now(UTC).isoformat(), approved=all(checks.values()), checks=checks,
        parent=digest(parent / "manifest.json"), files=files, teacher_selection_sha256=teacher_sha,
        cases_sha256=digest(cases / "cases.json"), first_valid=int(times.min()), last_valid=int(times.max()),
        weeks=len(np.unique(weeks)), ci95_fast_minus_v2a={"depth_mae": mae, "brier": brier},
        by_band=bands, **scores,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    LOG.info("Verified %d observations, %s, %s", len(y), scores, checks)
    if not report["approved"]:
        raise ValueError("Snowpack inference failed verification")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases", type=Path, default=ROOT / "training/blend/test_pack-full")
    parser.add_argument("--parent", type=Path, default=ROOT / "releases/fart-conus-v2a")
    args = parser.parse_args()
    verify(args.source, args.teacher, args.cases, args.parent, args.out)
