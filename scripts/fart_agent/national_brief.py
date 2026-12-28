"""Observation summary for a human or language model deciding how to move storms.

Read only the approved packet. Locate existing clusters on the same grid as
the prospective decisions. Report motion from the scans separately from the
wind projection, and count missing radar in the historical footprints.
This diagnostic issues no forecast and does not select the adjustments.
"""

from __future__ import annotations

import argparse
import logging
from math import exp
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_agent import continental as c
from scripts.fart_agent import files as f
from scripts.fart_agent import national_packet as n
from scripts.fart_agent import national_water as w

LOG = logging.getLogger(__name__)


def peaks(z: np.ndarray, active: np.ndarray, side: int = 72) -> list[tuple]:
    """One observed center per active square, ordered by sampled wet area."""
    if (
        z.shape != active.shape
        or z.ndim != 2
        or active.dtype != bool
        or np.isinf(z).any()
        or side < 25
    ):
        raise ValueError("Mismatched observed grid")
    wet = (z >= 20) & active
    nearby = cv2.boxFilter(
        wet.astype("f"), -1, (25, 25), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    peaks = []
    for j in range(0, z.shape[0], side):
        for i in range(0, z.shape[1], side):
            sub = np.s_[j : j + side, i : i + side]
            y, x = np.where(wet[sub] & (nearby[sub] >= 11.5))
            if len(y) < 50:
                continue
            x, y = x + i, y + j
            score = nearby[y, x] - 0.15 * (
                (y - np.mean(y)) ** 2 + (x - np.mean(x)) ** 2
            )
            k = np.argmax(score)
            peaks.append((int(x[k]), int(y[k]), int(wet[sub].sum()), int(i), int(j)))
    return sorted(peaks, key=lambda row: (-row[2], row[1], row[0]))


def vector(z: np.ndarray) -> list:
    return np.round(np.median(z, axis=1).astype(float), 1).tolist()


def describe(data: dict, inputs: tuple, side: int = 72) -> list:
    air, echo, scale, _ = inputs
    mix = 0.06 + 0.22 * (1 - exp(-0.5 / 2.5))
    pattern = c.project((1 - mix) * echo.flow + mix * air.steering)
    z = data["radar"][:, 0]
    about = []
    for x, y, _, i, j in peaks(z[-1][c.CORE], data["active"], side):
        b = np.s_[j + f.PAD : j + f.PAD + side, i + f.PAD : i + f.PAD + side]
        seen = z[-1][b] >= 20
        vy, vx = np.where(seen)
        at = (vy + j + f.PAD, vx + i + f.PAD)
        local = (slice(None), *at)
        dx, dy = echo.flow[local]
        earlier_x, earlier_y = echo.old[local]
        previous = (
            np.rint(at[0] - dy / f.RES).astype(int),
            np.rint(at[1] - dx / f.RES).astype(int),
        )
        first = (
            np.rint(at[0] - (dy + earlier_y) / f.RES).astype(int),
            np.rint(at[1] - (dx + earlier_x) / f.RES).astype(int),
        )
        if any(
            (idx < 0).any() or (idx >= s).any()
            for pair in (first, previous)
            for idx, s in zip(pair, z.shape[1:], strict=True)
        ):
            raise ValueError("Insufficient observation halo")

        def median(a: np.ndarray, at: tuple = at) -> float:
            return round(float(np.median(a[at])), 3)

        def obs_counts(a: np.ndarray) -> list[int]:
            return [
                int(np.isfinite(a).sum()),
                int((a >= 20).sum()),
                int((a >= 35).sum()),
            ]

        about.append(
            {
                "center": [x, y],
                "origin": [i, j],
                "fixed": [obs_counts(frame[b]) for frame in z],
                "tracked": [
                    obs_counts(z[0][first]),
                    obs_counts(z[1][previous]),
                    obs_counts(z[2][at]),
                ],
                "earlier": vector(echo.old[local]),
                "motion": vector(echo.flow[local]),
                "pattern": vector(pattern[local]),
                "steering": vector(air.steering[local]),
                "near_surface": vector(air.low[local]),
                "track_weight": median(echo.confidence),
                "trend_dbz": median(echo.slope),
                "column_saturation": median(air.humidity),
                "vapor_mm": median(air.vapor),
                "temp_c": median(air.t),
                "dew_c": median(air.dew),
                "pressure_change_hpa_h": median(air.pressure_change),
                "low_convergence_h": median(air.convergence),
                "terrain_ascent_m_h": median(air.rise),
                "conversion": median(scale),
            }
        )
    return about


def brief(home: Path, packet: str) -> str:
    cv2.setNumThreads(1)
    data = n.read(home, packet)
    rows = describe(data, w.setup(data))
    return f.record(
        home / "brief.json",
        {
            "issue": n.STAMP,
            "packet": packet,
            "tile": 72,
            "times": [t.isoformat() for t in n.TIMES],
            "source": f.hash_file(Path(__file__)),
            "units": "Grid x right and y down. Winds in km/h. Counts are sampled, at least 20 and at least 35 dBZ. Fixed counts use a stationary box. Tracked counts are histories of the final wet pixels only.",
            "regions": rows,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("packet")
    LOG.info("Brief %s", brief(**vars(p.parse_args())))
