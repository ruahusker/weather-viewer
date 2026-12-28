"""Fixed clock and location inventory for the post-decision 2026 scorecard.

This inventory was computed from the launch roster and previous exposure
list before the verifying observations were opened. Never drop a quiet scene.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

CHOICE = "b3b83dcafab462d9878bec28279109050940ab99ed310d3e7cf56c9649f13487"
RECIPE = "307fd7e49a3ce7d92bb39ed1ff993b0396f4f212d09b514acc69f9fa1dcb9f96"
SCHEDULE = "869a3a825346287b2f9c212845ed37d8785f3c1bdb8abe065b91b83d1803ba69"
NAME = "survival-constant"
NOMINAL = {"main": [976, 1984, 2016], "sensitivity": [924, 1874, 1931]}


def check_path(out: Path) -> None:
    if (
        out.absolute() != out.resolve()
        or out.name != "independent"
        or out.parent.name != "fart-scorecard-20261228"
        or any(
            (out / k).is_symlink()
            for k in (
                "cases",
                "cases/receipt.json",
                "scores",
                "selection.json",
                "protocol.json",
                "results.json",
                "summary.json",
            )
        )
    ):
        raise ValueError("Use the dedicated independent scorecard directory")


def summarize(rows: list) -> tuple[dict, dict]:
    """Account for every exposure including missing measurements and prior exposure flags."""
    rows = sorted(rows)
    if any(
        len(r) != 5 or type(r[3]) is not bool or type(r[4]) is not bool for r in rows
    ):
        raise ValueError("Invalid exposure flags")
    raw = json.dumps([r[:4] for r in rows], separators=(",", ":")).encode("ascii")
    if hashlib.sha256(raw).hexdigest() != SCHEDULE:
        raise ValueError("Unrecognized verification calendar")
    measured = {key: [0, 0, 0] for key in NOMINAL}
    hours = defaultdict(dict)
    for s, t, h, kept, available in rows:
        if not available:
            continue
        k = int(h >= 19) + int(h >= 36)
        measured["main"][k] += 1
        measured["sensitivity"][k] += int(kept)
        hours[f"{t}-{h:02d}.npz"][s] = kept
    if any(min(v) <= 0 for v in measured.values()):
        raise ValueError("Missing entire comparison band")
    return measured, dict(hours)
