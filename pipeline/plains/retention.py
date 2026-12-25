"""Prune pairs of FART maps and numerical grids after a successful publication."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

from pipeline.config import RETENTION

LOG = logging.getLogger(__name__)


def limit() -> int:
    return max(2, int(RETENTION["full_rendered"]))


def runs(folder: Path, marker: str) -> set[str]:
    """Read run names only. Never walk through a symlink or a work directory."""
    result: set[str] = set()
    if folder.is_symlink() or not folder.is_dir():
        return result
    for path in folder.iterdir():
        if (
            not re.fullmatch(r"[0-9]{10}", path.name)
            or path.is_symlink()
            or not path.is_dir()
        ):
            continue
        try:
            datetime.strptime(path.name, "%Y%m%d%H")
        except ValueError:
            continue
        tag = path / marker
        if not tag.is_symlink() and tag.is_file():
            result.add(path.name)
    return result


def _published(path: Path) -> bool:
    try:
        meta = json.loads((path / "run_meta.json").read_bytes())
        return (
            isinstance(meta, dict)
            and meta.get("model") == "plains"
            and meta.get("run_id") == path.name
            and meta.get("is_complete") is True
        )
    except (OSError, ValueError):
        return False


def _retire(path: Path, stage: Path) -> None:
    # Hide the whole directory first. Interrupted build-* removals are retried
    # by the normal staging cleanup on the same filesystem at the next issue.
    if path.is_symlink() or not path.is_dir():
        return
    stage.mkdir(mode=0o700, exist_ok=True)
    if stage.is_symlink():
        raise OSError("Refusing symlinked FART staging directory")
    with tempfile.TemporaryDirectory(dir=stage, prefix="build-retired-") as tmp:
        path.rename(Path(tmp) / path.name)


def prune(public: Path, grids: Path, stamp: str) -> dict:
    """Keep the configured number of complete pairs, even across missed cycles."""
    maps = {
        s
        for s in runs(public, "run_meta.json")
        if s <= stamp and _published(public / s)
    }
    numerical = runs(grids, "index.json")
    paired = sorted(maps & numerical, reverse=True)
    keep = limit()
    report = {"stamp": stamp, "removed": [], "orphan_grids": [], "failures": 0}
    if len(paired) < keep or paired[0] != stamp:
        return report
    oldest = paired[keep - 1]
    for run in sorted(maps | numerical):
        if run >= oldest:
            continue
        try:
            if run in maps:
                _retire(public / run, public / ".staging")
            # A different cleanup may have removed the maps earlier. A
            # partial directory or broken symlink still protects its grids.
            if os.path.lexists(public / run):
                continue
            if run in numerical:
                _retire(grids / run, grids.parent / "staging")
            report["removed" if run in maps else "orphan_grids"].append(run)
            LOG.info(
                "Retired FART %s (maps=%s, grids=%s)",
                run,
                run in maps,
                run in numerical,
            )
        except OSError:
            report["failures"] += 1
            LOG.exception("Could not finish pruning FART %s", run)
    return report
