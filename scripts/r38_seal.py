"""Audit the independent issue-only workspace before releasing any held-out labels.

Run on the machine that generated the predictions. Fail if a verification scan
is present, a launch was dropped, an input fallback changed or the operating
point differs from the frozen development choice. Verify the resulting digest
file on the scoring machine before joining its corresponding radar observations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)
FREEZE = "838c78d15f189e379400e1bba638679cb590433a57d80023d35787419a989250"
ABSENT = {f"202612{d}00" for d in (24, 26, 28, 30)}
UNAVAILABLE = {"2026061500", "2026081400", "2026082000"}


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def clock(stamp: str) -> int:
    return (
        int(datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC).timestamp())
        // 3600
    )


def seal(root: Path) -> None:
    """Only the controls, sealed forecasts and declarations cross to scoring."""
    dest = root / "confirmation"
    freeze = root / "confidence/freeze.json"
    if digest(freeze) != FREEZE:
        raise ValueError("Unexpected fixed settings")
    frozen = json.loads(freeze.read_text())
    folder = dest / "fixed" / frozen.pop("candidate")
    calendar = dest / "obs/origins-2026.json"
    if digest(calendar) != frozen.pop("calendar"):
        raise ValueError("Unexpected calendar")
    if json.loads((folder / "run.json").read_text()) != frozen:
        raise ValueError("Run differs from calibration")
    cases = {r["stamp"] for r in json.loads(calendar.read_text())}
    expected = cases - ABSENT
    if len(cases) != 85 or len(expected) != 81:
        raise ValueError("Unexpected case count")
    pairs = list((dest / "ncr").glob("*/*.npz"))
    for path in pairs:
        stamp = path.parent.name
        with np.load(path, allow_pickle=False) as a:
            if (
                stamp not in cases
                or int(a["issue"]) != clock(stamp)
                or int(a["last"]) != 0
                or tuple(a["leads"]) != (-1, 0)
                or a["dbz"].shape != (2, 128, 128)
                or any(
                    len(a[key]) != 2 for key in ("starts", "ends", "keys", "ceiling")
                )
                or np.max(a["ends"]) > clock(stamp) * 3600
            ):
                raise ValueError(f"Unclean radar input at {path}")
    files = [folder / "run.json"]
    for src in (dest / "controls", folder):
        paths = sorted(src.glob("*.npz"))
        if {p.stem for p in paths} != expected:
            raise ValueError(f"Incomplete outputs in {src}")
        files.extend(paths)
    substitutions = set()
    for stamp in sorted(expected):
        name = stamp + ".npz"
        with np.load(dest / "controls" / name) as c, np.load(folder / name) as f:
            if (
                int(f["issue"]) != clock(stamp)
                or int(c["issue"]) != clock(stamp)
                or tuple(c["arms"]) != ("r36c", "r37")
                or not np.array_equal(f["t0"], c["t0"])
                or f["dbz"].shape != (18, 5, 128, 128)
                or c["dbz"].shape != (18, 2, 5, 128, 128)
            ):
                raise ValueError(f"Wrong controls for {stamp}")
            if "fallback" in f:
                np.testing.assert_array_equal(c["dbz"][:, 1], f["dbz"])
                substitutions.add(stamp)
    if substitutions != UNAVAILABLE:
        raise ValueError(f"Unexpected substitutions: {substitutions}")
    result = "".join(f"{digest(p)}  {p.relative_to(dest)}\n" for p in files)
    path = dest / "issue.sha256"
    if path.exists() and path.read_text() != result:
        raise ValueError("Issued predictions have changed")
    if not path.exists():
        with path.open("x") as handle:
            handle.write(result)
    LOG.info(
        "%d cases / %d substitutions / %d radar pairs / %s",
        len(expected),
        len(substitutions),
        len(pairs),
        digest(path),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    logging.basicConfig(level=logging.INFO)
    seal(p.parse_args().root)
