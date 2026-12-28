"""Retain a compact, read-only r29a comparator after the independent run has closed."""

from __future__ import annotations

import argparse
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

from pipeline.plains import grids
from scripts.fart_agent import files as f
from scripts.fart_astra import audit

LOG = logging.getLogger(__name__)
GATE = "0acd194ada855d05068857a0a00c99423e507f01a7b66d0e07e240dd960f7d8d"
R29 = "2ecbcfc25f034b7bd19e6a85e87bc00ba45e9f10f98fcc39732505cbf10ea742"
R29A = "9ef280c7bd81b3769af742d161588aace04a8dd779cb82436a0be9dd7b8f2af2"
MET = {
    "temp": "temp_2m",
    "dew": "dewpoint_2m",
    "speed": "wind_speed",
    "direction": "wind_speed_dir",
    "gust": "wind_gusts",
    "mslp": "mslp",
    "rain": "precip",
    "qpf": "precip_total",
    "snow10": "snow_10to1_total",
    "kuchera": "kuchera_total",
}
ECHO = {"refl": "reflectivity", "refl1": "refl_1km"}


def proof(dest: Path) -> dict:
    item = f.check(dest / "sealed.json", GATE)
    if (
        item["issue"] != audit.ISSUE
        or item["delivery"] != f.hash_file(dest / "sha256")
        or item["audit"] != f.hash_file(Path(audit.__file__))
    ):
        raise ValueError("Different delivery or audit")
    return item


def capture(dest: Path, root: Path = Path("data/plains")) -> str:
    item = proof(dest)
    if not datetime.fromisoformat(item["checked"]) < datetime.now(UTC):
        raise ValueError("Unverified forecast")
    return store(dest, root, audit.ISSUE, GATE)


def store(dest: Path, root: Path, issue: str, seal: str) -> str:
    """A matching control may be read only after a verified forecast delivery."""
    receipt = f.check(dest / "sealed.json", seal)
    if (
        receipt["issue"] != issue
        or receipt["delivery"] != f.hash_file(dest / "sha256")
        or datetime.fromisoformat(receipt["checked"]) >= datetime.now(UTC)
    ):
        raise ValueError("Wrong forecast for r29a pairing")
    release = root / "conus/promotion"
    if (
        f.hash_file(release / "r29/snapshot.sha256") != R29
        or f.hash_file(release / "r29a/snapshot.sha256") != R29A
    ):
        raise ValueError("Reference release changed")

    def inventory(folder: Path) -> dict:
        return {
            str(p.relative_to(folder)): f.hash_file(p)
            for p in sorted(folder.rglob("*.py"))
        }

    a, b = (inventory(release / k / "plains") for k in ("r29", "r29a"))
    if set(a) != set(b) or {k for k in a if a[k] != b[k]} != {
        "conditions.py",
        "publish.py",
    }:
        raise ValueError("Different r29 numerical package")
    for k in (
        "publish.py",
        "refl_gen.py",
        "echo_blend.py",
        "storm_model.py",
        "winter.py",
        "precip.py",
        "products.py",
        "conditions.py",
    ):
        if b[k] != f.hash_file(Path("pipeline/plains") / k):
            raise ValueError("Unrecognized pipeline source")
    r = grids.Reader(root / "grids", issue)
    if not r.extended or r.cells != audit.N or r.ready != 84:
        raise ValueError("Incomplete site forecast")
    paths = [r.folder / "index.json"]
    for k, name in (MET | ECHO).items():
        last = {"refl": 60, "refl1": 12}.get(k, 84)
        first = int(k in {"rain", "qpf", "snow10", "kuchera"})
        if sorted(r.hours[name]) != list(range(first, last + 1)):
            raise ValueError(f"Unpaired hour {name}")
        paths.append(r.storage.path(name))
    folder = dest / "reference" / issue
    folder.mkdir(parents=True, exist_ok=True)
    saved = {}
    for src in paths:
        goal = folder / src.name
        sig = f.hash_file(src)
        if not goal.exists():
            tmp = goal.with_suffix(".part")
            shutil.copyfile(src, tmp)
            if f.hash_file(tmp) != sig:
                raise ValueError("Changed numerical field")
            tmp.replace(goal)
        if f.hash_file(goal) != sig:
            raise ValueError("Incorrect frozen reference")
        saved[src.name] = sig
    return f.record(
        dest / "reference.json",
        {
            "issue": issue,
            "seal": seal,
            "reference": "r29a",
            "release": R29A,
            "same_echo_source_as": R29,
            "time": datetime.now(UTC).isoformat(),
            "files": saved,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    LOG.info("Archived control %s", capture(**vars(p.parse_args())))
