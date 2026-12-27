"""Project FART's frozen historical forecasts onto sensor locations.

This module reads model predictors and instrument coordinates only. Actual
thermometer, gauge and wind observations are joined later in a separate step.
The precipitation, terrain and layer companions are identical to the research
raster. Real-time corrections cannot be reconstructed from these archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.archive import ROOT, STATES, catalog
from pipeline.plains.domain import pixel
from pipeline.plains.records import target_ids
from pipeline.plains.verification import station_pixels
from scripts.fart_moisture.archive import WINDOW, cases
from scripts.fart_moisture.environment import Grid, Weights, station_launch
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.samples import PLAN_HASH, PLANS

LOG = logging.getLogger(__name__)
VERSION = 1


def reference_positions(directory: Path) -> list[dict]:
    """Get station metadata only from the first record of the annual file."""
    entries = []
    for file in sorted(directory.glob("CRNH0203-2026-*.txt")):
        if file.name.split("-")[2].split("_")[0] not in STATES:
            continue
        with file.open("rb") as stream:
            row = stream.readline().split()
        point = {
            "file": file.name,
            "wban": row[0].decode().zfill(5),
            "lon": float(row[6]),
            "lat": float(row[7]),
        }
        pos = pixel(point["lat"], point["lon"])
        if pos is not None:
            entries.append(dict(point, row=int(pos[0]), col=int(pos[1])))
    if len(entries) < 80 or len({s["wban"] for s in entries}) != len(entries):
        raise ValueError("Insufficient or repeated reference positions")
    return entries


def locations(extra: bool) -> dict:
    sites = catalog()["surface"]
    ids = target_ids(sites, in_state=True)
    rows, cols = station_pixels(sites, ids)
    references = reference_positions(ROOT / "crn_archive") if extra else []
    return {
        "version": VERSION,
        "rows": rows.tolist() + [t["row"] for t in references],
        "cols": cols.tolist() + [t["col"] for t in references],
        "site_ids": ids.tolist(),
        "coordinates": [[sites[i][k] for k in ("lon", "lat", "z")] for i in ids],
        "reference": references,
    }


def digest(meta: dict) -> str:
    return hashlib.sha256(
        json.dumps(meta, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class SiteGrid(Grid):
    def __init__(self, w: Weights, meta: dict) -> None:
        self.meta = meta
        self.fingerprint = digest(meta)
        self.setup(w, (np.asarray(meta["rows"]), np.asarray(meta["cols"])))
        if not self.mask.all() or self.geometry is not None:
            raise ValueError("Invalid scattered forecast grid")

    def forecast(self, root: Path, job: dict) -> dict:
        st, init, times, surface, raw, air = station_launch(root, job)
        if init != job["issue"] or int(times[-1]) + init != job["valid"]:
            raise ValueError("Wrong valid time")
        w0 = self.begin(st.surface[:, 0], init, times, surface, raw, air)
        sequence, pressure, upper, weather = [], [], [], []
        for i in range(-WINDOW, 0):
            h = int(times[i])
            s, u, (f, rate, _echo) = self.prepare(
                w0, init, h, surface[i], raw[i], air[i], True
            )
            sequence.append(np.column_stack((np.clip(rate, 0, 8), f[:, 10], f[:, 13])))
            if i in (-4, -1):
                pressure.append(s)
                upper.append(u)
                weather.append(f)
        data = {
            "hourly": np.stack(sequence),
            "ground": np.stack(pressure),
            "upper": np.stack(upper),
            "field": np.stack(weather),
        }
        if any(not np.isfinite(v).all() for v in data.values()):
            raise ValueError(f"Invalid weather at {job['key']}")
        return dict(
            data,
            issue=init,
            lead=job["lead"],
            valid=job["valid"],
            fingerprint=self.fingerprint,
        )


def roster(root: Path, split: str) -> list[dict]:
    group, years = PLANS[split]
    if sha(root / f"{group}.json") != PLAN_HASH[group]:
        raise ValueError("Unknown weather sampling plan")
    return [j for year in years for j in cases(root, group, year)]


def generate(root: Path, split: str, shard: int, shards: int, limit: int) -> None:
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    jobs = roster(root, split)[shard::shards]
    if limit:
        jobs = jobs[:limit]
    folder = root / "points" / split
    folder.mkdir(exist_ok=True, parents=True)
    meta = locations(split in ("test", "replication"))
    file = folder / "network.json"
    if file.exists():
        if digest(json.loads(file.read_bytes())) != digest(meta):
            raise ValueError("Station network changed")
    else:
        part = folder / f"network-{shard}.part"
        part.write_text(json.dumps(meta, allow_nan=False))
        part.replace(file)
    model = SiteGrid(Weights(), meta)
    elapsed = time.monotonic()
    done = 0
    LOG.info(
        "%s %d jobs, %d sites plus %d references",
        split,
        len(jobs),
        len(meta["site_ids"]),
        len(meta["reference"]),
    )
    for j in jobs:
        dest = folder / f"{j['key']}.npz"
        if dest.exists():
            continue
        out = model.forecast(root, j)
        with dest.with_suffix(".part").open("wb") as fp:
            np.savez(fp, **out)
        dest.with_suffix(".part").replace(dest)
        done += 1
        if done == 1 or done % 100 == 0:
            LOG.info(
                "%s %s %d saved, %.3fs each",
                split,
                j["key"],
                done,
                (time.monotonic() - elapsed) / done,
            )
    LOG.info(
        "Finished %s %d of %d in %.1fs",
        split,
        done,
        len(jobs),
        time.monotonic() - elapsed,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--split", choices=PLANS, nargs="+", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    for group in a.split:
        generate(a.root, group, a.shard, a.shards, a.limit)
