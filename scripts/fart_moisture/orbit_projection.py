"""Recreate the public pressure-level projection around 77 balloon locations.

Keep the sparse assignment order and recover the ground pressure that existed
before the ordinary layer correction. When 925 hPa crosses the mountain surface,
the post-calibration pressure cannot reconstruct the original input pressure.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from pipeline.plains.layer_calibration import LayerCalibration
from pipeline.plains.observations import LEVELS
from pipeline.plains.products import rh
from scripts.fart_moisture.forecasts import BASE
from scripts.fart_moisture.microwave_swaths import VARIABLES
from scripts.fart_moisture.orbit_swaths import METHODS, VERSION
from scripts.fart_moisture.orbit_weather import schedule

LOG = logging.getLogger(__name__)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def above(
    profile: np.ndarray, z: np.ndarray, pressure: np.ndarray | None = None
) -> np.ndarray:
    result = (profile[..., 4] > z[..., None]) & np.isfinite(profile).all(-1)
    if pressure is not None:
        result &= np.asarray(LEVELS) < pressure[..., None]
    return result


@dataclass
class Air:
    year: int
    t: np.ndarray
    lead: np.ndarray
    positions: np.ndarray
    ids: np.ndarray
    original: np.ndarray
    spread: np.ndarray
    ground: np.ndarray
    pressure: np.ndarray
    projection: np.ndarray
    weights: csr_matrix
    layers: LayerCalibration
    weather: str

    @classmethod
    def read(cls, root: Path, year: int) -> Air:
        path = root / f"air-{year}.npz"
        t, h, _ = schedule(year)
        with np.load(path) as f:
            if not np.array_equal(t, f["issue"]) or not np.array_equal(h, f["lead"]):
                raise ValueError("Inconsistent launch chronology")
            info = json.loads(str(f["sites"]))
            positions = np.array(info["coordinates"])
            ids = np.array(info["ids"])
            w = csr_matrix(
                (f["coefficients"], f["indices"], f["indptr"]),
                shape=(len(ids), len(positions)),
            )
            if (
                not np.allclose(w.sum(1), 1, atol=2e-6)
                or not np.allclose(w.toarray(), f["weights"])
                # The published local linear fit permits small negative slopes.
                or np.min(w.data) < -0.040001
                or len(set(ids)) != len(ids)
                or min(ids) < 0
                or max(ids) >= len(positions)
            ):
                raise ValueError("Invalid pressure-surface projection weights")
            return cls(
                year,
                t,
                h,
                positions,
                ids,
                f["air"],
                f["spread"],
                f["ground"],
                f["pressure"],
                f["projection"],
                w,
                LayerCalibration.load(BASE / "layers.npz"),
                sha(path),
            )

    def project(self, anchors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if (
            anchors.shape != self.original.shape
            or not np.isfinite(anchors).all()
            or np.any(anchors[..., 1] > anchors[..., 0] + 0.001)
        ):
            raise ValueError("Invalid atmospheric anchors")
        n, m, sites = anchors.shape[:3]
        projected = self.weights @ anchors.transpose(2, 0, 1, 3, 4).reshape(sites, -1)
        upper = (
            projected.reshape(len(self.ids), n, m, 8, 5).transpose(1, 2, 0, 3, 4).copy()
        )
        ground = self.ground.copy()
        ground[..., 0] = self.pressure
        lead = np.repeat(self.lead.ravel(), len(self.ids))
        valid = np.repeat((self.lead + self.t[:, None]).ravel(), len(self.ids))
        self.layers.reconcile(
            ground.reshape(-1, 6), upper.reshape(-1, 8, 5), valid, lead
        )
        return upper, ground

    def verify(self) -> dict:
        field, ground = self.project(self.original)
        err = np.max(abs(field - self.projection), axis=(0, 1, 2, 3))
        terrain = np.max(abs(ground - self.ground))
        if (
            not np.isfinite(err).all()
            or np.any(err > [0.0001, 0.0001, 0.0002, 0.0002, 0.005])
            or not terrain < 0.001
        ):
            raise ValueError(f"Layer mismatch {err} {terrain}")
        r = abs(
            rh(field[..., 0], field[..., 1])
            - rh(self.projection[..., 0], self.projection[..., 1])
        )
        a = above(self.projection, self.ground[..., 5], self.ground[..., 0])
        b = above(field, ground[..., 5], ground[..., 0])
        if np.any(a != b):
            raise ValueError("Changed mask at pressure surface")
        return {
            "max_profile_error": err.tolist(),
            "max_surface_pressure": float(terrain),
            "max_rh_error": float(r[a].max()),
            "pressure_updates": int((self.pressure != ground[..., 0]).sum()),
        }

    def swaths(self, root: Path) -> np.ndarray:
        with np.load(root / f"swaths-{self.year}.npz") as z:
            if (
                not np.array_equal(self.t, z["issue"])
                or not np.array_equal(self.lead, z["lead"])
                or self.weather != str(z["weather"])
                or tuple(z["fields"]) != VARIABLES
                or int(z["version"]) != VERSION
                or tuple(z["methods"]) != METHODS
            ):
                raise ValueError("Mixed ATMS launch times or controls")
            return z["x"]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("years", nargs="+", type=int)
    a = p.parse_args()
    for y in a.years:
        d = Air.read(a.root, y)
        LOG.info("%d %s", y, d.verify())
