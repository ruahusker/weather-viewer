"""Forecast the 46-date replication from the frozen FART observation archive.

Record only predictors and unmodified fields. The balloon observations used
for verification stay closed until the separate scoring program runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix

from pipeline.plains.forecast import interpolate_profiles
from pipeline.plains.layer_calibration import LayerCalibration
from pipeline.plains.observations import BALLOON_LAG
from scripts.fart_moisture.environment import Weights
from scripts.fart_moisture.forecasts import BASE, Frozen, Inputs, sha
from scripts.fart_moisture.humidity_dates import times
from scripts.fart_moisture.orbit_projection import Air
from scripts.fart_moisture.orbit_weather import RecordPressure, sites
from scripts.fart_moisture.points import SiteGrid

LOG = logging.getLogger(__name__)


def load(path: Path) -> Air:
    t, h = times()
    with np.load(path, allow_pickle=False) as f:
        if (
            not np.array_equal(f["issue"], t)
            or not np.array_equal(f["lead"], h)
            or str(f["code"]) != sha(Path(__file__))
        ):
            raise ValueError("Unrecognized weather calendar")
        info = json.loads(str(f["sites"]))
        if info != sites():
            raise ValueError("Station network changed")
        ids = np.array(info["ids"])
        positions = np.array(info["coordinates"])
        weights = csr_matrix(
            (f["coefficients"], f["indices"], f["indptr"]),
            shape=(len(ids), len(positions)),
        )
        if (
            not np.allclose(weights.sum(axis=1), 1, atol=2.0e-6)
            or weights.data.min() < -0.040001
        ):
            raise ValueError("Bad projection weights")
        air = Air(
            2026,
            t,
            h,
            positions,
            ids,
            f["air"],
            f["spread"],
            f["ground"],
            f["pressure"],
            f["projection"],
            weights,
            LayerCalibration.load(BASE / "layers.npz"),
            sha(path),
        )
    air.verify()
    return air


def run(root: Path, device: str, batch: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "weather.npz"
    if dest.exists() or BALLOON_LAG != 2:
        raise ValueError("Existing data or unknown flight lag")
    start = time.monotonic()
    t, h = times()
    k = (t[:, None] + h) // 12 - (t[:, None] - BALLOON_LAG) // 12 - 1
    if (k.min(), k.max()) != (0, 1) or np.any((t[:, None] + h) % 12):
        raise ValueError("Invalid balloon pairing")
    model = Frozen(device)
    grid = SiteGrid(Weights(), sites())
    recorder = RecordPressure(grid.release.layers)
    grid.release.layers = recorder
    data = Inputs(int(t.min()), int(t.max()))
    shape = (len(t), 1, len(grid.meta["coordinates"]), 8)
    anchors = np.empty((*shape, 5), "f")
    spread = np.empty((*shape, 2), "f")
    ground = np.empty((len(t), 1, grid.n, 6), "f")
    pressure = np.full(ground.shape[:3], np.nan, "f")
    original = np.empty((len(t), 1, grid.n, 8, 5), "f")
    for off in range(12):
        ix = np.arange(off, len(t), 12)
        lead = int(h[off, 0])
        hours = np.array([0, lead])
        for a in range(0, len(ix), batch):
            pos = ix[a : a + batch]
            issue = t[pos]
            fields, base, profiles = model.predict(data, issue, hours)
            window = data.hist.inputs(issue)
            # FART publishes hourly interpolation. Recover the exact matching
            # profile for these 00 and 12 UTC verification times.
            actual = interpolate_profiles(window, profiles)[:, lead]
            for b, i in enumerate(pos):
                slot = int(k[i, 0])
                anchors[i, 0] = profiles[b, slot]
                np.testing.assert_array_equal(anchors[i, 0], actual[b])
                spread[i, 0] = model.spread[b, slot]
                w0 = grid.env.initial(window.surface[b : b + 1, 0])
                recorder.pressure = None
                ground[i, 0], original[i, 0], _ = grid.prepare(
                    w0, int(t[i]), lead, fields[b, 1], base[b, slot], actual[b], False
                )
                if recorder.pressure is None:
                    raise ValueError("Missing ground pressure")
                pressure[i, 0] = recorder.pressure
        LOG.info(
            "%02d and %02d UTC F%02d %.1fs",
            off,
            off + 12,
            lead,
            time.monotonic() - start,
        )
    if any(
        not np.isfinite(v).all() for v in (anchors, spread, ground, original, pressure)
    ):
        raise ValueError("Missing predicted fields")
    w = grid.patch.aloft[: grid.n]
    part = dest.with_suffix(".part")
    with part.open("wb") as f:
        np.savez(
            f,
            issue=t,
            lead=h,
            sites=json.dumps(grid.meta, allow_nan=False),
            indices=w.indices,
            indptr=w.indptr,
            coefficients=w.data,
            air=anchors,
            spread=spread,
            ground=ground,
            projection=original,
            pressure=pressure,
            code=sha(Path(__file__)),
            device=device,
        )
    load(part)
    part.replace(dest)
    LOG.info("Saved %s %s", dest, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--batch", type=int, choices=range(1, 13), default=6)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.root, a.device, a.batch)
