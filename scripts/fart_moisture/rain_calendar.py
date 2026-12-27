"""Choose daily station cells and launches without reading precipitation amounts.

Cooperative observer and CoCoRaHS archives use the original national grid.
Use the aligned offsets for the wider map. Keep forecast selection independent
of reported rain and snow, including reports that were subsequently missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import extended_grid, national_grid
from pipeline.plains.daily_reports import FIELDS
from pipeline.plains.observations import instant
from scripts.fart_moisture.bridge import bridging
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.rain_samples import timestamp

LOG = logging.getLogger(__name__)
LEADS = (24, 42, 60)
SOURCES = ("cooperative", "daily")
DAILY_LIMIT = 512


def hour_of_day(day: int) -> int:
    """Vary the UTC sample across the morning gauge-reporting hours."""
    key = hashlib.sha256(f"rain-v1:{day}".encode()).digest()
    return 11 + int.from_bytes(key[:4], "big") % 6


def choose(rows: np.ndarray, valid: int, limit: int = DAILY_LIMIT) -> np.ndarray:
    """Use an independent draw each day, keeping repeated station IDs out."""
    if rows.dtype != FIELDS or len(rows) == 0 or limit < 1:
        raise ValueError("Invalid observation array or limit")
    i, j = np.searchsorted(rows["valid"], (valid, valid + 1))
    ids = rows["id"][i:j]
    _, indices, counts = np.unique(ids, return_index=True, return_counts=True)
    eligible = indices[counts == 1]
    if len(eligible) > limit:
        eligible = np.random.default_rng(60209 + valid).choice(
            eligible, limit, replace=False
        )
    return np.sort(eligible + i)


def adjusted(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r, c = (obs[k].astype(np.int64) for k in ("y", "x"))
    if (
        np.any(
            (r < 0) | (r >= national_grid.HEIGHT) | (c < 0) | (c >= national_grid.WIDTH)
        )
        or not national_grid.mask()[r, c].all()
    ):
        raise ValueError("Archive is not in the original national mask")
    rows, cols = r + extended_grid.Y0, c + extended_grid.X0
    if not extended_grid.mask()[rows, cols].all():
        raise ValueError("Outside the output domain")
    return rows, cols


def path(root: Path, year: int, source: str) -> Path:
    return root / "observations" / f"{source}-{year}.npy"


def generate(root: Path, year: int, source: str) -> None:
    if year not in (2025, 2026) or source not in SOURCES:
        raise ValueError("Unsupported period")
    src = path(root, year, source)
    rows = np.load(src, allow_pickle=False, mmap_mode="r")
    if rows.dtype != FIELDS or np.any(np.diff(rows["valid"]) < 0):
        raise ValueError("Bad station file or order")
    selected = []
    # A uniform start and stop by calendar year. Even the longest lead has
    # its complete lookback after the previous year's training boundary.
    first = timestamp(year) // 24 + 6
    last = timestamp(year + 1) // 24 - 17
    for day in range(first, last):
        end = day * 24 + hour_of_day(day)
        idx = choose(rows, end)
        if not len(idx):
            continue
        obs = rows[idx]
        y, x = adjusted(obs)
        selected.append(
            {
                "valid": end,
                "indices": idx.tolist(),
                "rows": y.tolist(),
                "cols": x.tolist(),
            }
        )
    dest = root / f"{source}-{year}"
    dest.mkdir(parents=True, exist_ok=True)
    plan = {
        "sha256": sha(src),
        "end_leads": LEADS,
        "days": selected,
        "year": year,
        "source": source,
    }
    out = dest / "selection.json"
    payload = json.dumps(plan, sort_keys=True)
    if out.exists() and out.read_text() != payload:
        raise ValueError("Calendar mismatch")
    if not out.exists():
        out.write_text(payload)
    todo = []
    for day in selected:
        lead = max(LEADS)
        job = {"issue": day["valid"] - lead, "lead": lead, "year": year}
        if bridging(job):
            todo.append(job)
    for name, cases in {"main": todo, "replication": []}.items():
        target = dest / f"{name}.json"
        value = json.dumps({"cases": cases})
        if target.exists() and target.read_text() != value:
            raise ValueError("Long-range join changed")
        if not target.exists():
            target.write_text(value)
    LOG.info(
        "%d days %s to %s, %d reports, %d extension joins. Calendar %s",
        len(selected),
        instant(selected[0]["valid"]),
        instant(selected[-1]["valid"]),
        sum(len(d["indices"]) for d in selected),
        len(todo),
        sha(out),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("year", type=int)
    p.add_argument("source", choices=SOURCES)
    a = p.parse_args()
    generate(a.root, a.year, a.source)
