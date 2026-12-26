"""Redraw archived 850 and 925 mb maps using only their original FART anchors.

Run from the repository root in the national extended environment. Default
mode stages a preview. Publication is restricted to completed runs and uses
atomic file replacements. No forecast grids or raw station records are edited.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pipeline.config import DATA_DIR, RENDERED_DIR
from pipeline.plains.coverage import EXTENDED
from pipeline.plains.grids import Reader
from pipeline.plains.pressure_display import FIELDS, PRESSURES, PressureDisplay, marker
from pipeline.plains.products import LEVELS, Hour
from pipeline.plains.profiles import SURFACE, _calibration
from pipeline.plains.render import Maps
from pipeline.plains.streaming import assets

LOG = logging.getLogger(__name__)


class ArchivedValues:
    """The saved rows are already quantized. Supply them to the renderer unchanged."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def add(self, name: str, h: int, values: np.ndarray) -> np.ndarray:
        return values


def recover(reader: Reader, h: int, fields: dict[str, np.ndarray]) -> PressureDisplay:
    """Project the original pressure forecasts only at cells masked by terrain."""
    folder = reader.folder
    sy = reader.profile_components
    for name in ("layers.npz", "velocity.npy", "velocity_gain.npy"):
        file = folder / name
        if (file.stat().st_size if file.is_file() else None) != sy.get(name):
            raise ValueError(f"Inconsistent pressure-level correction {file.name}")
    layer = _calibration(folder, reader.horizon) if "layers.npz" in sy else None
    left, right = layer.info.get("profile_join", (60, 61)) if layer else (60, 61)
    origin = int(datetime.strptime(reader.run, "%Y%m%d%H").replace(tzinfo=UTC).timestamp()) // 3600
    projection = np.load(folder / "projection.npy", mmap_mode="r", allow_pickle=False)
    sounding = np.load(folder / "aloft.npy", mmap_mode="r", allow_pickle=False)
    surface = np.memmap(
        folder / SURFACE, dtype="<f4", mode="r", shape=(reader.horizon + 1, reader.cells, 6)
    )
    gains = shifts = None
    if "velocity.npy" in sy:
        gains = np.load(folder / "velocity_gain.npy", allow_pickle=False)
        shifts = np.load(folder / "velocity.npy", mmap_mode="r", allow_pickle=False)
    rows = np.flatnonzero(np.isnan(fields["gh_925mb"]) | np.isnan(fields["gh_850mb"]))
    anchors = np.empty((len(rows), len(LEVELS), 5), np.float32)
    for start in range(0, len(rows), 8192):
        part = slice(start, start + 8192)
        idx = rows[part]
        loc = projection[idx]
        n = len(idx)
        weights = loc[:, 13:, None, None]
        sites = loc[:, :13].astype(int)
        values = (sounding[h, sites] * weights).sum(1)
        if layer and h <= left:
            layer.reconcile(surface[h, idx], values, np.full(n, origin + h), np.full(n, h))
        elif layer and h < right:
            earlier = (sounding[left, sites] * weights).sum(1)
            base = earlier.copy()
            layer.reconcile(surface[left, idx], earlier, np.full(n, origin + left), np.full(n, left))
            values += (earlier - base) * ((right - h) / (right - left))
        if gains is not None and h < len(gains):
            values[:, :3, 2:4] += shifts[idx] * gains[h, :, None]
        anchors[part] = values
    # The original full-precision height comparison sets the mask. Rebuilding
    # from saved float32 projections can move the boundary by millimeters.
    layers = {}
    for level in PRESSURES:
        missing = np.isnan(fields[f"gh_{level}mb"][rows])
        z = anchors[missing, LEVELS.index(level)]
        if not np.isfinite(z).all() or np.any(z[:, 4] > surface[h, rows[missing], 5] + 0.01):
            raise ValueError(f"Non-terrain gap at {level} mb")
        layers[level] = rows[missing], z
    return PressureDisplay(layers)


def draw(reader: Reader, h: int, output: Path) -> None:
    """Use the same chart renderer as a new run, with a private output directory."""
    fields = {k: reader._row(k, h) for k in FIELDS}
    angles = {k: reader._row(k + "_dir", h) for k in FIELDS if k.startswith("wind_")}
    display = recover(reader, h, fields)
    maps = Maps(output, ArchivedValues(output))
    for k, v in fields.items():
        if not np.isfinite(display.fill(k, v)).all():
            raise ValueError(f"Remaining pressure gap for {k}")
    maps.render(h, Hour(fields, angles), display)
    maps.cities.write(output, reader.run)


def publish(reader: Reader, h: int, output: Path, live: Path, backup: Path) -> None:
    """Only replace chart assets. Retain original numeric city rows and forecast data."""
    changes = []
    for name in FIELDS:
        for path in assets(output, name, h):
            changes.append(path.relative_to(output))
        filename = Path(name) / "cities.json"
        table = json.loads((live / filename).read_bytes())
        added = json.loads((output / filename).read_bytes())
        for key in ("run", "cities", "parameter", "unit"):
            if table[key] != added[key]:
                raise ValueError(f"Incompatible city table for {name}")
        if table["frames"][str(h)] != added["frames"][str(h)]:
            raise ValueError(f"Unexpected change to physical city values on {name}")
        if "terrain_estimates" in added:
            table.setdefault("terrain_estimates", {}).update(added["terrain_estimates"])
            (output / filename).write_text(json.dumps(table, separators=(",", ":"), allow_nan=False))
            changes.append(filename)
    meta = json.loads((live / "run_meta.json").read_bytes())
    if not meta["is_complete"] or meta["run_id"] != reader.run:
        raise ValueError("Refusing to replace an in-progress issue")
    for rel in changes:
        current, prior = live / rel, backup / rel
        if not current.is_file() or current.is_symlink():
            raise ValueError(f"Missing source {current}")
        if not prior.exists():
            prior.parent.mkdir(parents=True, exist_ok=True)
            prior.hardlink_to(current)
    for rel in changes:
        staged = output / rel
        staged.chmod(0o644)
        staged.replace(live / rel)
    marker(reader.folder, h).touch()


def refresh(run: str, hours: list[int], work: Path, write: bool) -> None:
    if not EXTENDED or not re.fullmatch(r"\d{10}", run):
        raise ValueError("Expected a continental forecast and a UTC issue")
    reader = Reader(DATA_DIR / "plains/grids", run)
    live = RENDERED_DIR / "plains" / run
    if not reader.extended or reader.ready != reader.horizon or reader.horizon != 84:
        raise ValueError("Need an 84-hour completed extended forecast")
    work.mkdir(parents=True, exist_ok=True)
    if work.stat().st_dev != live.stat().st_dev or work.resolve().is_relative_to(RENDERED_DIR.resolve()):
        raise ValueError("Use a private staging location on the weather volume")
    for h in hours or range(reader.horizon + 1):
        if h < 0 or h > reader.horizon:
            raise ValueError("Invalid forecast lead")
        if write and marker(reader.folder, h).is_file():
            continue
        start = time.monotonic()
        if write:
            with tempfile.TemporaryDirectory(dir=work) as folder:
                draw(reader, h, Path(folder))
                publish(reader, h, Path(folder), live, work / "original-maps" / run)
        else:
            preview = work / run / f"f{h:02d}"
            preview.mkdir(parents=True, exist_ok=True)
            draw(reader, h, preview)
        LOG.info("%s F%02d %s in %.2f s", run, h, "published" if write else "preview", time.monotonic() - start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("hours", nargs="*", type=int)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    refresh(args.run, args.hours, args.work, args.publish)
