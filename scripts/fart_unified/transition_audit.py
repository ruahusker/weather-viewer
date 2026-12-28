"""Audit paired Level II labels and avoid giving repeated volumes extra votes.

Run on the signed training calendar only. A section verifies a machine's
partial receipt. The full audit checks the sealed inventory, scan clocks
and geometry, then counts physical changes once per site and valid hour.
There is no forecast selection or network input in this diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.following_inputs import center
from scripts.fart_moisture.following_verify import observed
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, transition_part
from scripts.fart_unified import transition_archive as tr
from scripts.fart_unified import transition_inputs as src

LOG = logging.getLogger(__name__)
VIBE = "2402c9e0423051202417682db5177457d63a5ec982d4ac82f6dfcf05e329ab2d"
ROWS = ("both_clear", "just_appeared", "just_cleared", "both_wet")


def plan(root: Path) -> dict:
    p = archive.read(tr.base(root) / "plan.json", src.PLAN)
    series = {int(t): [(s, int(k)) for s, k in a] for t, a in p["series"].items()}
    if (
        tr.description(series)
        != {
            **p,
            "series": {str(t): v for t, v in series.items()},
            "scans": [tuple(v) for v in p["scans"]],
        }
        or p["triples"] != 24513
    ):
        raise ValueError("The label schedule has changed")
    return series


def recorded(series: dict) -> dict:
    """Minimum lead among forecasts that use an earlier volume as a label."""
    out = {}
    for t, rows in series.items():
        for s, h in rows:
            if (
                h < 2
                or h > 58
                or not 2020 <= tr.instant(t).year == tr.instant(t + h + 2).year <= 2024
            ):
                raise ValueError("Not a training sequence")
            for j in (0, 1):
                key = (s, t + h + j)
                out[key] = min(h + j, out.get(key, h + j))
    return out


def entries(folder: Path, keys: list, files: dict, partial: bool) -> dict:
    """Construct paths from the frozen schedule. Never open paths from receipt values."""
    mapped = {}
    for s, h in keys:
        file = tr.radar.target(folder, s, h)
        name = str(file.relative_to(folder)) if partial else f"{s}-{h}"
        if name in files:
            mapped[(s, h)] = files[name]
        elif not partial and (file.exists() or file.is_symlink()):
            raise ValueError("Unregistered volume")
    if len(mapped) != len(files) or len(mapped) < 0.90 * len(keys):
        raise ValueError("Incomplete or outside assigned range")
    return mapped


def labels(root: Path, series: dict, pin: str, subset: tuple[int, int] | None) -> dict:
    folder = tr.base(root) / "radar"
    keys = tr.trio.requested(series)
    if len(keys) != 19588:
        raise ValueError("Only the fixed training inventory is supported")
    source = digest(Path(tr.__file__))
    radar = digest(Path(tr.radar.__file__))
    volume = digest(Path(tr.radar.storm_archive.__file__))
    if subset:
        start, stop = subset
        keys = transition_part.section(keys, start, stop)
        d = folder / "sections" / f"{start}-{stop}"
        recipe = {
            "plan": src.PLAN,
            "range": [start, stop],
            "source": VIBE
            if (start, stop) == (4500, 11000)
            else digest(Path(transition_part.__file__)),
            "reader": source,
            "collector": radar,
            "archive": volume,
            "decoder": digest(Path(tr.winds.__file__)),
        }
    else:
        d = folder
        recipe = {
            "plan": src.PLAN,
            "source": source,
            "observations": radar,
            "volume": volume,
        }
    row = archive.read(d / "receipt.json", pin)
    if archive.read(d / "method.json", row["method"]) != recipe:
        raise ValueError("Collector changed")
    if not subset and (row["requests"] != len(keys) or row["plan"] != src.PLAN):
        raise ValueError("Wrong observation plan")
    return entries(folder, keys, row["files"], subset is not None)


def state(dbz: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if dbz.shape != mask.shape or mask.dtype != bool or np.isinf(dbz).any():
        raise ValueError("Inconsistent label support")
    return np.where(np.isfinite(dbz) & mask, 1 + (dbz >= 20).astype("u1"), 0).astype(
        "u1"
    )


def counts(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Four history states, then dry, wet. Unknown times never imply dry air."""
    if (
        x.shape != y.shape
        or x.shape != z.shape
        or any(a.dtype != np.uint8 or (a > 2).any() for a in (x, y, z))
    ):
        raise ValueError("Use three aligned measured states")
    ok = (x > 0) & (y > 0) & (z > 0)
    key = 4 * (x[ok] - 1) + 2 * (y[ok] - 1) + (z[ok] - 1)
    return np.bincount(key, minlength=8).reshape(4, 2)


def check_volumes(root: Path, series: dict, files: dict) -> dict:
    radar = tr.base(root) / "radar"
    leads = recorded(series)
    total = Counter()
    order = {}
    for i, ((site, t), sha) in enumerate(
        sorted(files.items(), key=lambda item: item[0][1]), 1
    ):
        sample = observed(radar, site, t, center(site), leads[(site, t)])
        if sample is None or sample[1] != sha or sample[0] in order:
            raise ValueError("Unverified or reused scan")
        order[sample[0]] = (site, t)
        code = state(sample[2], src.geography(site))
        if not code.any():
            raise ValueError("No measured cells in domain")
        total[str(tr.instant(t).year)] += 1
        if i % 3000 == 0:
            LOG.info("Volumes %d/%d", i, len(files))
    return dict(total)


def endpoints(root: Path, series: dict, files: dict | None = None) -> dict:
    """Count each unique observed endpoint once. Check all its redundant copies."""
    lead = recorded(series)
    base = tr.base(root) / "radar"
    meta = arrays.receipt(root, "train", "outcomes", arrays.OUTCOMES["train"])
    seen = {}
    n = 0
    yearly = defaultdict(lambda: np.zeros((4, 2), np.int64))
    frames = Counter()
    coverage = Counter()
    for i, (t, rows) in enumerate(series.items(), 1):
        (sites, h), y = arrays.read_file(root / "unified/train/outcomes", meta, t, "y")
        use = arrays.same_year(t, h) & (h >= 4)
        if list(zip(sites[use], h[use], strict=True)) != [
            (site, k + 2) for site, k in rows
        ]:
            raise ValueError("Training endpoint issue or site changed")
        for (s, k), field in zip(rows, y[use], strict=True):
            n += 1
            time = t + k + 2
            mask = src.geography(s)
            last = state(field, mask)
            if not last.any():
                raise ValueError("Training endpoint is empty")
            key = s, time
            sha = hashlib.sha256(last.tobytes()).digest()
            if key in seen:
                if seen[key] != sha:
                    raise ValueError("Unequal copies of the same radar states")
                continue
            seen[key] = sha
            year = str(tr.instant(time).year)
            frames[year] += 1
            old = [(s, time - 2), (s, time - 1)]
            if files is None or any(v not in files for v in old):
                continue
            fields = []
            for pair in old:
                ref = observed(base, s, pair[1], center(s), lead[pair])
                if ref is None or ref[1] != files[pair]:
                    raise ValueError("Earlier target changed")
                fields.append(state(ref[2], mask))
            joint = counts(*fields, last)
            if joint.sum():
                yearly[year] += joint
                coverage[year] += 1
        if i % 400 == 0:
            LOG.info("Endpoint files %d/%d", i, len(series))
    if n != 24513:
        raise ValueError("Missing training endpoints")
    return {
        "checks": n,
        "distinct": len(seen),
        "endpoints": dict(frames),
        "complete": dict(coverage),
        "order": list(ROWS),
        "columns": ["dry", "wet"],
        "states": {key: v.tolist() for key, v in yearly.items()},
    }


def run(root: Path, pin: str | None, section: tuple[int, int] | None) -> None:
    if section and not pin:
        raise ValueError("Section receipt required")
    series = plan(root)
    result = {
        "plan": src.PLAN,
        "labels": pin,
        "section": section,
        "source": digest(Path(__file__)),
        "outcomes": arrays.OUTCOMES["train"],
    }
    files = None
    if pin:
        files = labels(root, series, pin, section)
        result["volumes"] = check_volumes(root, series, files)
    if section is None:
        result["paired"] = endpoints(root, series, files)
    d = tr.base(root) / "audit"
    d.mkdir(exist_ok=True)
    name = (
        f"{section[0]}-{section[1]}" if section else "complete" if pin else "endpoints"
    )
    sig = freeze(d / f"{name}.json", result)
    LOG.info("Verified %s %s", name, sig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--receipt")
    ap.add_argument("--section", nargs=2, type=int)
    a = ap.parse_args()
    run(a.root, a.receipt, tuple(a.section) if a.section else None)
