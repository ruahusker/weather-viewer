"""Reconstruct the existing FART humidity forecast for all 24 issue hours.

Keep pre-projection forecast anchors plus the real projection and ground
needed to repeat the operational layer correction. No outcomes or satellite
observations are used in this step.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.archive import catalog
from pipeline.plains.domain import pixel
from pipeline.plains.layer_calibration import LayerCalibration
from pipeline.plains.observations import BALLOON_LAG, hour
from pipeline.plains.records import coordinates
from scripts.fart_moisture.environment import Weights
from scripts.fart_moisture.forecasts import Frozen, Inputs
from scripts.fart_moisture.orbits import YEARS, days
from scripts.fart_moisture.points import SiteGrid

LOG = logging.getLogger(__name__)


class RecordPressure:
    """Save ground pressure before a corrected 925 hPa surface crosses terrain."""

    def __init__(self, layers: LayerCalibration) -> None:
        self.layers = layers
        self.pressure: np.ndarray | None = None

    def reconcile(
        self, ground: np.ndarray, upper: np.ndarray, valid: np.ndarray, lead: np.ndarray
    ) -> None:
        self.pressure = ground[:, 0].copy()
        self.layers.reconcile(ground, upper, valid, lead)


def sites() -> dict:
    positions = coordinates(catalog()["balloons"])
    ids = []
    cells = []
    for i, (lon, lat, z) in enumerate(positions):
        pos = pixel(float(lat), float(lon))
        if pos is not None:
            ids.append(i)
            cells.append(pos)
    rc = np.array(cells)
    if len(ids) < 40 or len(np.unique(rc, axis=0)) != len(ids):
        raise ValueError("Unexpected balloon projection")
    return {
        "rows": rc[:, 0].tolist(),
        "cols": rc[:, 1].tolist(),
        "ids": ids,
        "coordinates": positions.tolist(),
    }


def schedule(year: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.array([hour(day) + i for day in days(year) for i in range(24)], np.int64)
    # First nominal launch 2–13 hours after issue, then two more.
    lead = ((-t - 2) % 12 + 2)[:, None] + np.arange(3) * 12
    slot = (t[:, None] + lead) // 12 - (t[:, None] - BALLOON_LAG) // 12 - 1
    if np.any((t[:, None] + lead) % 12) or slot.min() < 0 or slot.max() > 3:
        raise ValueError("Invalid FART schedule")
    return t, lead, slot


def run(model: Frozen, grid: SiteGrid, year: int, out: Path) -> None:
    dest = out / f"air-{year}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    t, lead, slot = schedule(year)
    data = Inputs(int(t.min()), int(t.max()))
    n = len(grid.meta["coordinates"])
    air = np.empty((len(t), 3, n, 8, 5), "f")
    spread = np.empty((*air.shape[:-1], 2), "f")
    ground = np.empty((len(t), 3, grid.n, 6), "f")
    pressure = np.full(ground.shape[:3], np.nan, "f")
    if not isinstance(grid.release.layers, RecordPressure):
        grid.release.layers = RecordPressure(grid.release.layers)
    capture = grid.release.layers
    check = np.empty((len(t), 3, grid.n, 8, 5), "f")
    for start in range(12):
        group = np.arange(start, len(t), 12)
        times = np.r_[0, lead[start]]
        for offset in range(0, len(group), 8):
            idx = group[offset : offset + 8]
            issues = t[idx]
            fields, anchors, aloft = model.predict(data, issues, times)
            initial = data.hist.inputs(issues).surface[:, 0]
            for b, i in enumerate(idx):
                w0 = grid.env.initial(initial[b : b + 1])
                for j, k in enumerate(slot[i]):
                    h = int(lead[i, j])
                    air[i, j] = aloft[b, k]
                    spread[i, j] = model.spread[b, k]
                    capture.pressure = None
                    ground[i, j], check[i, j], _ = grid.prepare(
                        w0,
                        int(t[i]),
                        h,
                        fields[b, j + 1],
                        anchors[b, k],
                        aloft[b, k],
                        False,
                    )
                    if capture.pressure is None:
                        raise ValueError("Missing initial pressure")
                    pressure[i, j] = capture.pressure
        LOG.info("%d %02d UTC and %02d UTC complete", year, start, start + 12)
    if not all(np.isfinite(a).all() for a in (air, ground, check, spread, pressure)):
        raise ValueError("Non-finite FART forecasts")
    with dest.with_suffix(".part").open("wb") as f:
        np.savez(
            f,
            issue=t,
            lead=lead,
            air=air,
            spread=spread,
            ground=ground,
            pressure=pressure,
            indices=grid.patch.aloft[: grid.n].indices,
            indptr=grid.patch.aloft[: grid.n].indptr,
            coefficients=grid.patch.aloft[: grid.n].data,
            projection=check,
            weights=grid.patch.aloft[: grid.n].toarray(),
            sites=json.dumps(grid.meta, allow_nan=False),
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("Saved %s %s with %d gridded locations", dest, air.shape, grid.n)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, required=True)
    parser.add_argument("--device", default="cpu")
    a = parser.parse_args()
    torch.set_num_threads(1)
    a.root.mkdir(parents=True, exist_ok=True)
    engine = Frozen(a.device)
    area = SiteGrid(Weights(), sites())
    for y in a.years:
        run(engine, area, y, a.root)
