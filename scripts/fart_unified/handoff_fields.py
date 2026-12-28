"""Capture only F01–12 from completed Dec 28 issues for the F03–04 diagnosis.

Read archived forecasts before examining verifying observations. Keep a small
lossless copy of the two native reflectivity products, not the entire issue.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from pipeline.plains import grids
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive

LOG = logging.getLogger(__name__)
PARAMS = ("reflectivity", "refl_1km")
DAY = "20261228"
HOURS = tuple(range(1, 13))
ISSUES = tuple(DAY + str(t) for t in range(10, 16))


def folder(root: Path) -> Path:
    return root / "unified/qc/handoff-20261228"


def save(p: Path, values: dict) -> str:
    tmp = p.with_suffix(".part")
    if p.is_symlink() or tmp.is_symlink():
        raise ValueError("Unexpected linked snapshot")
    if not p.exists():
        with tmp.open("wb") as f:
            np.savez_compressed(f, **values)
        tmp.replace(p)
    with np.load(p, allow_pickle=False) as z:
        if set(z) != set(values) or any(
            not np.array_equal(z[k], v) for k, v in values.items()
        ):
            raise ValueError("Replayed field has changed")
    return digest(p)


def capture(data: Path, stamp: str, path: Path) -> dict:
    if stamp not in (*ISSUES, DAY + "16"):
        raise ValueError("Unregistered launch")
    when = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    grids_dir = data / "plains/grids"
    render = data / "rendered/plains" / stamp
    meta = archive.read(render / "run_meta.json")
    if (
        meta["run_id"] != stamp
        or not meta["is_complete"]
        or meta["completed_fxx"] != list(range(85))
        or datetime.fromisoformat(meta["init_time"]) != when
    ):
        raise ValueError("Unfinished or different issue")
    reader = grids.Reader(grids_dir, stamp)
    if not reader.extended:
        raise ValueError("Expected the extended national grid")
    records = {}
    for k in PARAMS:
        items = {}
        for h in HOURS:
            file = render / k / f"f{h:02d}.webp"
            rendered = datetime.fromtimestamp(file.stat().st_mtime, UTC)
            if not when <= rendered < when + timedelta(hours=h):
                raise ValueError("Map not rendered before its valid time")
            field = reader._row(k, h)
            packed = grids.pack(k, field)
            if not np.isfinite(field).all() or not np.array_equal(
                grids.unpack(k, packed), field
            ):
                raise ValueError("Missing or altered forecast")
            values = {"stamp": stamp, "hour": h, "name": k, "codes": packed}
            dest = path / f"{stamp}-{k}-{h:02d}.npz"
            items[str(h)] = {
                "sha": save(dest, values),
                "webp": digest(file),
                "render": rendered.isoformat(),
            }
        records[k] = {
            "hours": items,
            "source": digest(grids_dir / stamp / (k + ".z16")),
        }
    return {
        "fields": records,
        "index": digest(grids_dir / stamp / "index.json"),
        "metadata": digest(render / "run_meta.json"),
        "published": meta["published_at"],
    }


def load(path: Path, items: dict, stamp: str, k: str, h: int) -> np.ndarray:
    if stamp not in items or k not in PARAMS or h not in HOURS:
        raise ValueError("Unregistered map")
    p = path / f"{stamp}-{k}-{h:02d}.npz"
    if p.is_symlink() or digest(p) != items[stamp]["fields"][k]["hours"][str(h)]["sha"]:
        raise ValueError("Changed observation study forecast")
    with np.load(p, allow_pickle=False) as z:
        if str(z["stamp"]) != stamp or str(z["name"]) != k or int(z["hour"]) != h:
            raise ValueError("Different lead or field")
        return grids.unpack(k, z["codes"])


def run(root: Path, data: Path, additional: bool) -> str:
    dest = folder(root) / "issued"
    dest.mkdir(parents=True, exist_ok=True)
    stamps = (DAY + "16",) if additional else ISSUES
    records = {}
    for stamp in stamps:
        records[stamp] = capture(data, stamp, dest)
        LOG.info("Checked %s", stamp)
    receipt = dest / ("followup.json" if additional else "six.json")
    return freeze(
        receipt,
        {
            "source": digest(Path(__file__)),
            "reader": digest(Path(grids.__file__)),
            "issues": records,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--additional", action="store_true")
    LOG.info("Issue receipts %s", run(**vars(p.parse_args())))
