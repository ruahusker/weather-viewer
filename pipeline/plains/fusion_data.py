"""Pair forecasts with measured gauge, sky, temperature and NEXRAD outcomes.

A row has separate issue time, lead, model fields, optional image descriptors
at issue, and verification at issue+lead. The long-range echo model uses no
imagery from the verification hour as a predictor.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from . import lightning
from .calibration import event_truth
from .fusion import CHANNELS, DIRECT, INITIAL, KINDS, MAX_LEAD, WIDTH
from .observations import hour, instant
from .pack_sensors import FEATURES, context
from .records import surface_history
from .reforecast import HOURS, Replay

LOG = logging.getLogger(__name__)
SURFACE_COLS = {0: 0, 1: 1, 4: 4, 5: 5, 7: 9, 8: 10, 11: 8}


def schema(kind: str) -> np.dtype:
    return np.dtype(
        [
            ("start", "<i4"),
            ("lead", "<i2"),
            ("id", "<i2"),
            ("weather", "<f2", 18),
            ("init", "<f2", len(INITIAL) if kind not in DIRECT else 0),
            ("image", "<f2", WIDTH[kind]),
            ("target", "<f2", len(CHANNELS[kind])),
            *([("dbz", "<f2")] if kind in ("echo", "radar") else []),
        ]
    )


def labels(kind: str, surface: np.ndarray, echo: np.ndarray | None) -> np.ndarray:
    columns = []
    for channel in CHANNELS[kind]:
        if channel >= 18:
            columns.append(echo[..., channel - 18])
        elif channel in SURFACE_COLS:
            columns.append(surface[..., SURFACE_COLS[channel]])
        else:
            columns.append(event_truth(surface, None, channel))
    return np.stack(columns, axis=-1)


def flash_inputs(kind: str, files: list[Path], first: int, last: int, end: int):
    """Pair archived GLM outcomes with earlier forecasts, matching exact hours."""
    ids, sites, _ = context()
    observed, initial = {}, {}
    for path in files:
        valid = datetime.strptime(path.stem, "%Y%m%d%H").replace(tzinfo=UTC)
        t = hour(valid)
        if t < first or t >= min(last + MAX_LEAD[kind], end):
            continue
        points, _ = lightning.load(path, valid)
        observed[t] = lightning.nearby(points, sites)
        if kind == "glm" and t < last:
            initial[t] = lightning.features(points, sites)
    for j, h in enumerate(HOURS):
        if not 0 < h <= MAX_LEAD[kind]:
            continue
        issue = np.array(
            [v - h for v in observed if first <= v - h < last and (kind == "flash" or v - h in initial)],
            np.int64,
        )
        if not len(issue):
            continue
        image = np.stack([initial[t] for t in issue]) if kind == "glm" else None
        target = np.stack([observed[t + h] for t in issue])[..., None]
        yield j, issue, ids, image, target


def inputs(kind: str, files: list[Path], first: int, last: int, end: int):
    """Yield leads and station subsets with the appropriate observation at each end."""
    if kind in {"flash", "glm"}:
        yield from flash_inputs(kind, files, first, last, end)
        return
    for path in files:
        with np.load(path, allow_pickle=False) as src:
            if "ids" not in src or (kind != "echo" and "starts" not in src):
                continue
            ids = src["ids"]
            echo = src["labels"].astype(np.float32) if kind != "satellite" else None
            times = src["at"] if kind != "satellite" else None
            starts = src["starts"] if kind != "echo" else None
            features = src["features"] if kind != "echo" else None
            for j, h in enumerate(HOURS):
                if not 0 < h <= MAX_LEAD[kind]:
                    continue
                issue = times - h if kind == "echo" else starts
                eligible = (issue >= first) & (issue < last) & (issue + h < end)
                if not eligible.any():
                    continue
                t, img, outcomes = issue[eligible], None, None
                if kind == "echo":
                    outcomes = echo[eligible]
                elif kind == "radar":
                    img = features[eligible, h - 1]
                    outcomes = np.full((len(t), len(ids), 3), np.nan, np.float32)
                    # Never substitute a next-day radar with a different site.
                    a, b = np.nonzero(t[:, None] + h == times)
                    outcomes[a] = echo[b]
                else:
                    img = features[None]
                yield j, t, ids, img, outcomes


def pair_block(
    replay: Replay, kind: str, first: int, last: int, data: np.ndarray, files: list[Path]
) -> np.ndarray:
    obs = None
    if kind in {"radar", "satellite"}:
        obs = surface_history(first, min(last - 1 + MAX_LEAD[kind], replay.end - 1))
    rows = []
    for j, t, ids, image, echoes in inputs(kind, files, first, last, replay.end):
        h = HOURS[j]
        loc = replay.index[ids]
        if loc.min() < 0:
            raise ValueError("Image location is not in forecast inventory")
        weather = data[t[:, None] - first, j, loc]
        row = np.empty(weather.shape[:2], schema(kind))
        row["weather"] = weather
        row["id"] = ids
        row["start"] = t[:, None]
        row["lead"] = h
        if kind in ("echo", "radar"):
            row["dbz"] = echoes[..., 2]
            echoes = echoes[..., :2]
        if kind not in DIRECT:
            row["image"] = image
            row["init"] = data[t[:, None] - first, 0, loc][..., INITIAL]
        if kind in DIRECT or kind == "glm":
            row["target"] = echoes
        else:
            row["target"] = labels(kind, obs[t[:, None] + h - first, ids].astype(np.float32), echoes)
        known = np.isfinite(row["target"]).any(-1) & np.isfinite(row["image"]).all(-1)
        if known.any():
            rows.append(row[known])
    return np.concatenate(rows) if rows else np.empty(0, schema(kind))


def build(source: Path, kind: str, destination: Path, selection: bool = False) -> None:
    """Construct small, memory-mappable blocks, strictly within one period."""
    replay = Replay(source, independent=not selection)
    if selection != replay.meta["selection"]:
        raise ValueError("Selection flag differs from the original replay")
    out = destination / kind
    out.mkdir(exist_ok=True, parents=True)
    directory = FEATURES / ("satellite" if kind == "satellite" else "radar")
    if kind in {"flash", "glm"}:
        directory = lightning.FLASHES
    files = sorted(directory.glob("*.npz"))
    blocks = []
    total = 0
    used = set()
    for first, last, data in replay.blocks():
        # Midnight UTC targets come from the preceding radar archive day.
        lower = (instant(first) - timedelta(days=1)).strftime("%Y%m%d")
        upper = instant(last + MAX_LEAD[kind]).strftime("%Y%m%d")
        current = [file for file in files if lower <= file.name[:8] <= upper]
        rows = pair_block(replay, kind, first, last, data, current)
        if not len(rows):
            continue
        total += len(rows)
        used.update(p.name for p in current)
        path = out / f"{first}.npy"
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.save(file, rows)
        tmp.replace(path)
        blocks.append(path.name)
        LOG.info("%s %s %d cases, %d total", kind, instant(first).date(), len(rows), total)
    if not total:
        raise ValueError(f"No matched {kind} observations")
    meta = {
        "replay": replay.meta,
        "kind": kind,
        "columns": CHANNELS[kind],
        "created": datetime.now(UTC).isoformat(),
        "rows": total,
        "blocks": blocks,
        "files": len(used),
    }
    tmp = out / "index.tmp"
    tmp.write_text(json.dumps(meta))
    tmp.replace(out / "index.json")


class Examples:
    """Rows in chronological slabs. No per-example Python object allocations."""

    def __init__(self, path: Path, kind: str, selection: bool = False) -> None:
        folder = path / kind
        self.kind = kind
        self.index = json.loads((folder / "index.json").read_text())
        self.meta = self.index["replay"]
        if (
            self.meta["selection"] != selection
            or self.index["kind"] != kind
            or self.index["columns"] != list(CHANNELS[kind])
        ):
            raise ValueError("Ineligible fusion cases")
        self.data = np.empty(self.index["rows"], schema(kind))
        n = 0
        for file in self.index["blocks"]:
            block = np.load(folder / file, allow_pickle=False, mmap_mode="r")
            if (
                block.dtype != self.data.dtype
                or block["start"].min() < self.meta["start"]
                or (block["start"] + block["lead"]).max() >= self.meta["end"]
            ):
                raise ValueError("Inconsistent sensor cases")
            self.data[n : n + len(block)] = block
            n += len(block)
        if n != len(self.data):
            raise ValueError("Missing case block")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--kind", choices=KINDS)
    ap.add_argument("--selection", action="store_true")
    args = ap.parse_args()
    for item in [args.kind] if args.kind else KINDS:
        build(args.source, item, args.destination, args.selection)
