"""Evaluate the actual public 0–12 h echo grids on consecutive Level II volumes.

Keep the existing forecast hour separate from a frozen copy of the launch
radar. A clear initial cell is different from a cell outside radar coverage.
The zero-hour comparison is an analysis check, not forecast performance.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains.grids import Reader
from pipeline.plains.observations import instant
from scripts.fart_moisture import metrics, truth
from scripts.fart_moisture.handover import stamp
from scripts.fart_moisture.score_live import image, utc_hour
from scripts.fart_moisture.sequence_verify import within20
from scripts.fart_moisture.short_archive import EDGE, FIELDS

LOG = logging.getLogger(__name__)
KEYS = ("composite", "km")
ZONES = ("domestic", "west", "central", "east")
EVENTS = (
    "both",
    "hits",
    "confirmed_onset",
    "predicted_onset",
    "onset_hits",
    "confirmed_end",
    "predicted_end",
    "end_hits",
    "previous_hits_that_ended",
    "stale",
    "previous_hits_that_remained",
    "lost",
    "still_dry",
    "false_to_false",
)
VERSION = 1


@lru_cache(maxsize=1)
def regions() -> list:
    y, x = np.indices(grid.core.mask().shape, dtype="f")
    lon, _ = grid.core.transform().transform(
        grid.core.LEFT + grid.SPACING * (x + 0.5),
        grid.core.TOP - grid.SPACING * (y + 0.5),
        direction="INVERSE",
    )
    return [grid.core.mask(), lon < -105, (lon >= -105) & (lon < -90), lon >= -90]


def movement(
    y0: np.ndarray, y1: np.ndarray, p0: np.ndarray, p1: np.ndarray, zones: list
) -> np.ndarray:
    common = np.isfinite(y0) & np.isfinite(y1) & np.isfinite(p0) & np.isfinite(p1)
    if not common.any():
        raise ValueError("No consecutive observation support")
    a, b = y0 >= 20, y1 >= 20
    c, d = p0 >= 20, p1 >= 20
    items = (
        common,
        b & d,
        ~a & b,
        ~c & d,
        ~a & b & ~c & d,
        a & ~b,
        c & ~d,
        a & ~b & c & ~d,
        a & c & ~b,
        a & c & ~b & d,
        a & c & b,
        a & c & b & ~d,
        ~a & ~b,
        ~a & ~b & c & d,
    )
    return np.asarray(
        [
            [np.count_nonzero(event & zone & common) for event in items]
            for zone in zones
        ],
        np.int64,
    )


def observation(path: Path) -> list:
    with np.load(path, allow_pickle=False) as f:
        marker = str(f["stamp"])
        if path.stem != "radar-" + marker or len(json.loads(str(f["sites"]))) < 65:
            raise ValueError("Bad observation")
        return [image(f[k]) for k in KEYS]


def score(y: np.ndarray, forecast: np.ndarray, origin: np.ndarray) -> tuple:
    ok = np.isfinite(forecast) & np.isfinite(y)
    common = ok & np.isfinite(origin)
    if not common.any():
        raise ValueError("Missing shared support")
    direct = metrics.Match(np.where(ok, y, np.nan), forecast).score(forecast)
    shared = metrics.Match(np.where(common, y, np.nan), forecast)
    return direct, np.stack([shared.score(a) for a in (forecast, origin)])


def compute(root: Path, start: str, stop: str) -> None:
    issue = utc_hour(start)
    directory = root / "short" / start
    rd = Reader(root / "short", start)
    out = root / "short-observed" / start
    out.mkdir(exist_ok=True, parents=True)
    path = directory / "receipt.json"
    receipt = json.loads(path.read_bytes())
    if receipt["issued"] != start or set(receipt["grids"]) != {
        "index.json",
        "run_meta.json",
        *[k + ".z16" for k in FIELDS],
    }:
        raise ValueError("Unrecognized public issue")
    for name, sig in receipt["grids"].items():
        if truth.digest(directory / name) != sig:
            raise ValueError("Changed archived forecast")
    origin = [image(rd._row(k, 0)) for k in EDGE]
    previous = None
    for h in range(min(12, utc_hour(stop) - issue) + 1):
        valid = stamp(start, h)
        now = instant(issue + h)
        src = root / "truth" / f"radar-{valid}.npz"
        if not src.exists():
            previous = None
            continue
        dest = out / f"{valid}.npz"
        if h and any(
            datetime.fromisoformat(receipt["rendered"][k][h]["render"]) >= now
            for k in EDGE
        ):
            raise ValueError("Forecast made after target")
        current = origin if h == 0 else [image(rd._row(k, h)) for k in EDGE]
        y = observation(src)
        signature = {
            "version": VERSION,
            "start": start,
            "h": h,
            "valid": valid,
            "obs": truth.digest(src),
            "archive": truth.digest(path),
            "earlier": previous[0] if previous is not None else None,
            "completed_before_valid": datetime.fromisoformat(receipt["complete"]) < now,
        }
        if dest.exists():
            with np.load(dest, allow_pickle=False) as f:
                if json.loads(str(f["meta"])) != signature:
                    raise ValueError("Previously scored inputs differ")
        else:
            results = [score(*args) for args in zip(y, current, origin, strict=True)]
            pair = {}
            if previous is not None:
                _, last, forecasts = previous
                pair["steps"] = np.stack(
                    [
                        movement(*parts, regions())
                        for parts in zip(last, y, forecasts, current, strict=True)
                    ]
                )
            if h:
                probs = np.stack(
                    [image(rd._row(k, h)) / 100 for k in ("echo_20dbz", "echo_35dbz")],
                    axis=-1,
                )
                if not np.isfinite(probs[np.isfinite(y[0])]).all():
                    raise ValueError("Missing probabilities over measured cells")
                pair["event"] = within20(y[0], np.nan_to_num(probs))
            direct, shared = zip(*results, strict=True)
            truth.save(
                dest,
                meta=json.dumps(signature, sort_keys=True),
                actual=direct,
                paired=shared,
                **pair,
            )
        previous = (signature["obs"], y, current)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("through")
    p.add_argument("issues", nargs="+")
    a = p.parse_args()
    for s in a.issues:
        compute(a.root, s, a.through)
