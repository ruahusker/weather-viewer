"""Verify FART rows against hashes recorded before the first valid time.

This is an audit of the operational comparator, run after both forecasts are
locked. The early reference came from the operational 20Z reader while the
remaining hours were still being rendered. Never import either forecast.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from datetime import datetime, timedelta
from pathlib import Path

from pipeline.plains import grids
from scripts.fart_agent import files as f
from scripts.fart_astra import prospective, reference

LOG = logging.getLogger(__name__)
EARLY = "4cb1b31c5f9f29cc7af6ad669f6515bf3cb9663be8e08f175e1da01f28694646"
SEALED = "84f40991a249a58c8ad697e93c6a365b37b4ba98a335c2385e510fe64a7043f2"
FIELDS = {**reference.MET, **reference.ECHO}


def check_rows(reader: grids.Reader, rows: dict) -> dict:
    """The stored rows contain the original unconverted grid codes."""
    if set(rows) != set(FIELDS.values()):
        raise ValueError("Early control fields missing")
    checked = {}
    for name, group in rows.items():
        stop = 12 if name == reference.ECHO["refl1"] else 24
        if set(group) != {str(i) for i in range(1, stop + 1)}:
            raise ValueError("Early control hours missing")
        for h in range(1, stop + 1):
            raw = reader.storage.read(name, h)
            if hashlib.sha256(raw.tobytes()).hexdigest() != group[str(h)]:
                raise ValueError(f"Early control mismatch {name} F{h:02}")
        checked[name] = stop
    return checked


def run(home: Path, proof: str) -> str:
    before = f.check(home / "prevalid.json", EARLY)
    seal = f.check(home / "sealed.json", SEALED)
    control = f.check(home / "reference.json", proof)
    at = datetime.fromisoformat(before["at"])
    if (
        not datetime.fromisoformat(seal["checked"])
        <= at
        < prospective.START + timedelta(hours=1)
        or not before["seal"] == control["seal"] == SEALED
        or not before["issue"] == control["issue"] == seal["issue"] == prospective.ISSUE
        or not before["release"] == control["release"] == reference.R29A
        or control["same_echo_source_as"] != reference.R29
        or datetime.fromisoformat(control["time"]) < at
        or any(datetime.fromisoformat(v[0]) > at for v in before["f01"].values())
    ):
        raise ValueError("Wrong clock or release")
    folder = home / "reference"
    reader = grids.Reader(folder, prospective.ISSUE)
    files = [
        reader.folder / "index.json",
        *[reader.storage.path(name) for name in FIELDS.values()],
    ]
    if any(f.hash_file(p) != control["files"][p.name] for p in files):
        raise ValueError("Control changed")
    tally = check_rows(reader, before["rows"])
    return f.record(
        home / "prevalid-check.json",
        {
            "early": EARLY,
            "sealed": SEALED,
            "control": proof,
            "rows": tally,
            "matched": sum(tally.values()),
            "early_at": before["at"],
            "captured_at": control["time"],
            "code": f.hash_file(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("proof")
    LOG.info("Prevalid check %s", run(**vars(p.parse_args())))
