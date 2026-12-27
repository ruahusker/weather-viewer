"""Replay stored FART profile arrays and public hourly scalars on the national grid."""

from __future__ import annotations

import argparse
import json
import logging
import resource
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from pipeline.plains import extended_grid as grid
from pipeline.plains.columns import limit_pressure
from pipeline.plains.grids import Reader
from pipeline.plains.kinematics import Geometry
from pipeline.plains.layer_calibration import LayerCalibration
from pipeline.plains.moisture import Domain, Kernel, Sequence, native_columns
from pipeline.plains.profiles import pressure_anchors

LOG = logging.getLogger(__name__)
NATIONAL = np.s_[2::5, 2::5]


def national_domain(kernel: Kernel) -> tuple[Domain, np.ndarray]:
    geometry = Geometry.from_centers(
        *(x[NATIONAL] for x in grid.grid()), grid.mask()[NATIONAL]
    )
    return Domain(kernel, geometry), grid.indices()[NATIONAL][geometry.mask]


class Columns:
    """Read exactly the launch-hour anchors, profile weights and wind increments.

    No fields from a later run. Operates only through hour 60.
    """

    def __init__(
        self, root: Path, stamp: str, cells: np.ndarray | slice = slice(None)
    ) -> None:
        self.reader = rd = Reader(root, stamp)
        self.stamp = stamp
        self.init = int(
            datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC).timestamp() // 3600
        )
        self.cells = cells
        if not rd.extended or rd.ready < 60:
            raise ValueError("Expected a complete 3 km FART forecast")
        base = rd.folder
        self.surface = np.memmap(
            base / "anchors.f32",
            mode="r",
            dtype="<f4",
            shape=(rd.horizon + 1, rd.cells, 6),
        )
        self.anchors = np.load(base / "aloft.npy", mmap_mode="r")
        self.layers = LayerCalibration.load(base / "layers.npz", horizon=60)
        self.join = self.layers.info.get("profile_join", (60, 61))
        self.residual = None
        self.wind = (
            np.load(base / "velocity.npy", mmap_mode="r")[cells]
            if "velocity.npy" in rd.profile_components
            else None
        )
        self.gain = np.load(base / "velocity_gain.npy") if self.wind is not None else ()
        a = np.load(base / "projection.npy", mmap_mode="r")[cells]
        self.projection = csr_matrix(
            (
                np.ascontiguousarray(a[:, 13:]).ravel(),
                a[:, :13].astype("i").ravel(),
                np.arange(0, len(a) * 13 + 1, 13, dtype="i"),
            ),
            shape=(len(a), self.anchors.shape[1]),
        )

    def profile(self, h: int) -> tuple[np.ndarray, np.ndarray]:
        if not 0 <= h <= 60:
            raise ValueError("Beyond the profile calibration period")
        p = np.array(self.surface[h, self.cells], copy=True)
        upper = (
            self.projection @ self.anchors[h].reshape(self.anchors.shape[1], -1)
        ).reshape(-1, 8, 5)
        left, right = self.join
        if h <= left:
            saved = upper.copy() if h == left and left < 60 else None
            self.layers.reconcile(
                p, upper, np.full(len(p), self.init + h), np.full(len(p), h)
            )
            if saved is not None:
                self.residual = upper - saved
        elif h < right:
            if self.residual is None:
                self.profile(left)
            upper += self.residual * ((right - h) / (right - left))
            limit_pressure(p, upper)
        else:
            limit_pressure(p, upper)
        if self.wind is not None and h < len(self.gain):
            upper[:, :3, 2:4] += self.wind * self.gain[h, :, None]
        return p, upper

    def verify(self, h: int, p: np.ndarray, upper: np.ndarray) -> float:
        error = 0.0
        for k in [39, len(p) // 3, len(p) - 1]:
            idx = int(self.cells[k]) if isinstance(self.cells, np.ndarray) else k
            surface, raw, _ = pressure_anchors(self.reader, idx, h, h + 1)
            error = max(
                error,
                float(np.max(np.abs(surface[0] - p[k]))),
                float(np.max(np.abs(raw[0] - upper[k]))),
            )
        if error > 0.02:
            raise ValueError(f"Profile extraction error {error}")
        return error


def coarse_columns(domain: Domain, p: np.ndarray, upper: np.ndarray) -> np.ndarray:
    raw = np.zeros((*domain.shape, 31), np.float32)
    raw[domain.mask != 0] = native_columns(p, upper)
    return raw


def benchmark(folder: Path, stamp: str, end: int) -> None:
    domain, cells = national_domain(Kernel(folder / "build" / "moisture.so"))
    source = Columns(folder / "issued", stamp, cells)
    records = []
    for h in range(1, end + 1):
        start = time.monotonic()
        p, upper = source.profile(h)
        diff = source.verify(h, p, upper) if h in [1, 12, 13, 24, 36, 48, 60] else None
        t = time.monotonic()
        forcing = domain.prepare(coarse_columns(domain, p, upper), h)
        if h == 1:
            seq = Sequence(domain, h, forcing)
            continue
        item = seq.step(h, forcing)
        elapsed = time.monotonic() - t
        valid = domain.mask != 0
        entry = {
            "hour": h,
            "extract_seconds": t - start,
            "solve_seconds": elapsed,
            "anchor_max_error": diff,
            "mass_residual": item.budget.relative,
            "min": item.budget.minimum,
            "cfl": item.budget.courant,
            "steps": item.budget.steps,
            "rss_kb_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        for key in [
            "fall",
            "peak_rate",
            "vapor",
            "condensation",
            "buoyancy",
            "cloud_fraction",
        ]:
            values = item[key][valid]
            entry[key] = [float(values.mean()), float(values.max())]
        records.append(entry)
        if h <= 3 or h % 6 == 0 or h == end:
            LOG.info(
                "F%02d %s %.3fs %d substeps, residual %.2g, peak rain %.2f, RSS %d",
                h,
                stamp,
                elapsed,
                item.budget.steps,
                item.budget.relative,
                entry["fall"][1],
                entry["rss_kb_linux"],
            )
    dest = folder / "reports" / f"national-{stamp}.json"
    dest.write_text(json.dumps(records, indent=1, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stamp")
    parser.add_argument("--end", type=int, default=60)
    args = parser.parse_args()
    benchmark(args.root, args.stamp, args.end)
