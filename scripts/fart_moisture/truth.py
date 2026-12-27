"""Capture independent radar and gauge observations for issued-map checks.

Only read the raw Level II and ASOS archives. A temporary snapshot prevents
normal cache rotation partway through decoding. Retain the verified composite,
low-level corroboration, coverage, scan metadata and source hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.ndimage import uniform_filter

from pipeline.plains import doppler, sensors
from pipeline.plains import extended_grid as grid
from pipeline.plains.archive import ROOT, catalog
from pipeline.plains.radar_columns import at_km, linear_z
from pipeline.plains.records import target_ids
from pipeline.plains.verification import station_pixels
from pipeline.plains.volume import NO_ECHO, Volumes

LOG = logging.getLogger(__name__)


def digest(path: Path) -> str:
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def save(path: Path, **fields: np.ndarray) -> None:
    with path.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **fields)
    path.with_suffix(".part").replace(path)
    LOG.info("%s %s", path, digest(path))


def radar(output: Path, stamp: str) -> None:
    valid = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    path = output / f"radar-{stamp}.npz"
    if path.is_file():
        LOG.info("Already measured %s %s", stamp, digest(path))
        return
    now = datetime.now(UTC)
    if now < valid + timedelta(minutes=20):
        raise ValueError("Too early for complete radar volumes")
    cutoff = valid + timedelta(minutes=10)
    meta = {}
    with tempfile.TemporaryDirectory(dir=output) as temporary:
        cache = Path(temporary)
        for site in doppler.SITES:
            for src in sensors.radar_files(site, cutoff):
                (cache / site).mkdir(exist_ok=True)
                (cache / site / src.name).hardlink_to(src)
        seen = Volumes(cutoff)
        with patch.object(sensors, "RADAR_CACHE", cache):
            doppler.observe(cutoff, seen, velocity_data=False)
        full = grid.mask()
        terrain = grid.terrain()[full]
        result = np.full((2, len(terrain)), np.nan, np.float32)
        for site, volume in seen.sites.items():
            a, b = [datetime.fromisoformat(volume.meta[k]) for k in ("start", "end")]
            delta = (a + (b - a) / 2 - valid).total_seconds()
            if not (
                cutoff - timedelta(minutes=20) <= a < b <= cutoff and abs(delta) <= 420
            ):
                continue
            p = cache / site / volume.meta["file"]
            ids = volume.ids
            z = volume.z - terrain[ids]
            good = (z > 0) & np.isfinite(volume.dbz)
            use = (good.sum(0) >= 2) & (
                np.min(np.where(good, z, np.inf), axis=0) <= 4500.0
            )
            peak = np.max(np.where(good, volume.dbz, -np.inf), axis=0)
            result[0, ids] = np.fmax(result[0, ids], np.where(use, peak, np.nan))
            result[1, ids] = np.fmax(
                result[1, ids], at_km(volume, z, linear_z(volume.dbz))
            )
            meta[site] = {**volume.meta, "sha256": digest(p), "dt_seconds": delta}
        del seen
    if len(meta) < 65:
        raise ValueError(f"Insufficient radar coverage at {stamp} ({len(meta)} sites)")
    for z in result:
        support = np.zeros(full.shape, np.float32)
        support[full] = z >= 5.0
        speckle = uniform_filter(support, 3, mode="constant")[full] < 2.5 / 9
        z[speckle & np.isfinite(z)] = NO_ECHO
    domestic = grid.domestic_cells()
    cell_count = np.isfinite(result[:, domestic]).sum(axis=1)
    LOG.info(
        "%s measured %d radars, %d composite and %d 1 km cells",
        stamp,
        len(meta),
        *cell_count,
    )
    save(
        path,
        stamp=stamp,
        measured=now.isoformat(),
        composite=result[0],
        km=result[1],
        sites=json.dumps(meta, sort_keys=True, allow_nan=False),
    )


def gauges(output: Path, stamp: str) -> None:
    valid = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    dest = output / f"gauge-{stamp}.npz"
    if dest.is_file():
        return
    now = datetime.now(UTC)
    if now < valid + timedelta(minutes=73):
        raise ValueError("Too early for finalized ASOS reports")
    path = ROOT / "live" / "surface" / f"{stamp}.npy"
    before = digest(path)
    sites = catalog()["surface"]
    ids = target_ids(sites, in_state=True)
    obs = np.load(path, allow_pickle=False)[ids, 8].astype(np.float64)
    if digest(path) != before:
        raise ValueError("Surface archive was updated during scoring")
    ok = np.array([sites[i]["asos"] and sites[i]["gauge"] for i in ids]) & np.isfinite(
        obs
    )
    if ok.sum() < 250:
        raise ValueError("Insufficient gauge coverage")
    ids = ids[ok]
    rows, cols = station_pixels(sites, ids)
    save(
        dest,
        stamp=stamp,
        measured=now.isoformat(),
        ids=ids,
        rows=rows,
        cols=cols,
        amount=np.round(obs[ok], 2),
        source=before,
    )
    LOG.info(
        "%s %d gauge reports %d wet",
        stamp,
        len(ids),
        int((np.round(obs[ok], 2) >= 0.01).sum()),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--radar", nargs="+", default=[])
    p.add_argument("--gauge", nargs="+", default=[])
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    for when in args.radar:
        radar(args.folder, when)
    for when in args.gauge:
        gauges(args.folder, when)
