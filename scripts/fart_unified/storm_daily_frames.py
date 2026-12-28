"""Read only the already scored, paired 2025 development frames.

The per-launch evaluator is the source of truth. Check its provenance,
observed extent, threshold counts, and timing metadata before yielding a frame.
Keep all three time steps of a window in one verification block.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    arrays,
    daily,
    polar_daily,
    region_preds,
    satellite,
    trio,
    trio_driver,
    trio_maps,
    trio_score,
    window_maps,
)

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    issue: int
    lead: int
    site: str
    endpoint: int
    separate: bool
    y: np.ndarray
    maps: np.ndarray
    counts: np.ndarray


def select(
    instant: int, first: int, offset: int, previous: np.ndarray
) -> tuple[int, bool]:
    if offset not in (0, 1, 2) or not 13 <= first <= 58:
        raise ValueError("Incomplete time window")
    t = instant + first
    return t + 2, bool(daily.distant(t + np.arange(3), previous).all())


def checked(label: np.ndarray, maps: np.ndarray, counts: np.ndarray) -> None:
    if (
        label.shape != (128, 128)
        or maps.shape != (2, 128, 128)
        or not np.isfinite(maps).all()
        or not np.isfinite(label).any()
        or np.isinf(label).any()
    ):
        raise ValueError("Need paired maps and measured cells")
    good = np.isfinite(label)
    event = label >= 20
    hit = (maps >= 20) & good
    expected = np.array(
        [[good.sum(), event.sum(), v.sum(), (v & event).sum()] for v in hit]
    )
    if not np.array_equal(expected, counts):
        raise ValueError("Unmatched daily scores")


def frames(root: Path, name: str, pin: str, signed: str) -> Iterator[Frame]:
    if name not in polar_daily.ARMS:
        raise ValueError("Existing daily development comparisons only")
    folder = window_maps.folder(root, "triplets", name)
    report = archive.read(folder / "timing/report.json", signed)
    spec = archive.read(folder / "timing/method.json", report["signature"])
    if (
        spec["name"] != name
        or spec["maps"] != pin
        or spec["controls"] != region_preds.TRIPLETS
        or spec["plan"] != trio_driver.PLAN
        or spec["radar"] != polar_daily.RADAR
        or spec["known"] != arrays.OUTCOMES["development"]
        or spec["gap"] != daily.GAP
        or spec["distant"] != satellite.PLANS["fit"]
        or spec["code"] != digest(Path(trio_score.__file__))
    ):
        raise ValueError("Wrong timing report")
    control = archive.read(folder.parent / "receipt.json", spec["controls"])
    rec = archive.read(folder / "receipt.json", pin)
    days = trio.read(root, spec["plan"])
    if any(set(map(int, r["files"])) != set(days) for r in (control, rec, report)):
        raise ValueError("Incomplete timing set")
    scans = archive.read(root / "unified/triplets/radar/receipt.json", spec["radar"])
    prior = arrays.receipt(root, "development", "outcomes", spec["known"])
    prev = np.asarray(cases.launches(cases.load(root, "fit", spec["distant"])))
    used = {}
    records = np.zeros((2, 2), "i8")
    for j, (t, pairs) in enumerate(sorted(days.items()), 1):
        file = folder.parent / f"{t}.npz"
        scores = folder / "timing" / file.name
        if (
            digest(file) != control["files"][str(t)]
            or digest(scores) != report["files"][str(t)]["sha"]
        ):
            raise ValueError("Changed daily forecasts or scores")
        with np.load(file, allow_pickle=False) as z:
            row = trio_maps.validate(z, t, control["method"], pairs)
        alt = trio_score.additional(folder, rec, t, row)
        y, ids, _ = trio_score.retrieve(root, pairs, t, scans["files"], prior, row.mask)
        for k, v in ids.items():
            if used.setdefault(k, v) != v:
                raise ValueError("Conflicting scan identity")
        ix = np.flatnonzero(np.isfinite(y).any((1, 2)))
        with np.load(scores, allow_pickle=False) as z:
            times = z["start"]
            if (
                not np.array_equal(row.h[ix], z["base"])
                or not np.array_equal(row.s[ix], z["site"])
                or not np.array_equal(t + row.h[ix], z["valid"])
                or not np.all(z["issue"] == t)
            ):
                raise ValueError("Unmatched station clocks")
            counts = z["scores"][:, :, 1, :4]
        for i, stamp, summary in zip(ix, times, counts, strict=True):
            s, h = pairs[i // 3]
            end, apart = select(t, h, i % 3, prev)
            lead = int(row.h[i])
            if end != stamp or lead != h + i % 3 or row.s[i] != s:
                raise ValueError("Changed three-hour groups")
            x = np.stack([row.b[i], alt[i]])
            checked(y[i], x, summary)
            records[0, int(lead >= 36)] += 1
            records[1, int(lead >= 36)] += int(apart)
            yield Frame(t, lead, s, end, apart, y[i], x, summary)
        if j in (1, len(days)) or not j % 60:
            LOG.info("Verified %d/%d daily launches", j, len(days))
    expected = [
        [r[q]["frames"] for q in ("earlier", "late")]
        for r in (report, report["separate"])
    ]
    if set(used) != set(scans["files"]) or not np.array_equal(records, expected):
        raise ValueError("Missing daily comparison")
