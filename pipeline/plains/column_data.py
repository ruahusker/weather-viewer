"""Extract intermediate and mandatory levels from the original IGRA soundings.

Use only pressure levels where the balloon actually reported the relevant
variable, or nearby bracketing readings. Withhold under-sampled layers rather
than treating the network's own interpolation as an observation.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .archive import ROOT, catalog
from .columns import PRESSURES
from .coverage import BASE, NATIONAL
from .observations import hour

LOG = logging.getLogger(__name__)
COLUMN_DIR = ROOT / "columns"
RAW = np.dtype(
    {
        "names": ("kind", "p", "z", "t", "d", "dir", "speed"),
        "formats": ("S2", "S6", "S5", "S5", "S5", "S5", "S5"),
        "offsets": (0, 9, 16, 22, 34, 40, 46),
        "itemsize": 53,
    }
)
# This is the ordered collection of primary measurements in station profiles.
THERMO = ("temp_c", "dew_c", "u_kt", "v_kt", "height_m")


def bracket(p: np.ndarray, values: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """Log-pressure interpolation. Never extrapolate through an absent surface."""
    ok = np.isfinite(values)
    if ok.sum() < 2:
        return np.full(PRESSURES.shape, np.nan, np.float32)
    q, y = p[ok], values[ok]
    above = np.searchsorted(q, PRESSURES).clip(0, len(q) - 1)
    below = np.maximum(above - 1, 0)
    anchored = np.abs(q[above] - PRESSURES) <= 0.01
    known = anchored | ((q[above] - q[below]) <= limits)
    return np.where(known, np.interp(np.log(PRESSURES), np.log(q), y, left=np.nan, right=np.nan), np.nan)


def convert(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    p = raw["p"].astype(np.float32) * 0.01
    use = (p > 120) & (p < 1070)
    if use.sum() < 15:
        return None
    ix = np.flatnonzero(use)
    ix = ix[np.argsort(p[ix], kind="stable")]
    raw, p = raw[ix], p[ix]
    ground = np.flatnonzero((raw["kind"] == b"21") | (raw["kind"] == b"11"))
    if not len(ground):
        return None
    z, t, d, angle, speed = (raw[k].astype(np.float32) for k in ("z", "t", "d", "dir", "speed"))
    t = np.where((t > -1050) & (t < 550), t * 0.1, np.nan)
    td = np.where((d >= 0) & (d < 950), t - d * 0.1, np.nan)
    z = np.where((z >= -100) & (z < 18000), z, np.nan)
    speed = np.where((speed >= 0) & (speed < 1500), speed / 5.14444444, np.nan)
    angle = np.where(speed == 0, 0, np.where((angle >= 0) & (angle <= 360), np.radians(angle), np.nan))
    u, v = -np.sin(angle) * speed, -np.cos(angle) * speed
    measured = np.stack([t, td, u, v, z])
    i = ground[-1]
    surface = np.r_[p[i], measured[:, i]]
    if not np.isfinite(surface).all() or p[i] < 735 or p[i] < p.max() - 1:
        return None
    limits = np.where(PRESSURES >= 700, 55.0, 100.0)
    profile = np.stack(
        [bracket(p, values, limits if j != 4 else 220.0) for j, values in enumerate(measured)], -1
    )
    profile[PRESSURES >= p[i]] = np.nan
    return surface, profile


def parse(path: Path, first: int) -> dict[str, np.ndarray]:
    starts, surface, levels = [], [], []
    with ZipFile(path) as zipped, zipped.open(path.stem + "-data.txt") as stream:
        while line := stream.readline():
            if not line.startswith(b"#") or line[1:12].decode() != path.stem:
                raise ValueError(f"Unexpected IGRA header for {path.name}")
            n = int(line[32:36])
            segment = stream.read(RAW.itemsize * n)
            if len(segment) != RAW.itemsize * n or (segment and not segment.endswith(b"\n")):
                raise ValueError("Malformed IGRA data block")
            if int(line[13:17]) < first or line[24:26] not in (b"00", b"12"):
                continue
            data = convert(np.frombuffer(segment, RAW))
            if data is None:
                continue
            t = datetime(int(line[13:17]), int(line[18:20]), int(line[21:23]), int(line[24:26]), tzinfo=UTC)
            starts.append(hour(t))
            surface.append(data[0])
            levels.append(data[1])
    if not starts:
        if not NATIONAL:
            raise ValueError(f"No usable soundings in {path}")
        # Some launch sites (e.g. K1Y7) report winds and temperature but
        # omit surface height on every ascent. Keep their standard levels
        # in the upper archive. Never invent a reference for column scoring.
        LOG.warning("No complete measured columns in %s", path.name)
        return {
            "hours": np.empty(0, np.int64),
            "surface": np.empty((0, 6), np.float32),
            "profiles": np.empty((0, len(PRESSURES), 5), np.float32),
        }
    return {
        "hours": np.array(starts),
        "surface": np.array(surface, np.float32),
        "profiles": np.array(levels, np.float32),
    }


def stations() -> list[dict]:
    if NATIONAL:
        from .domain import pixel

        return [s for s in catalog()["balloons"] if pixel(s["lat"], s["lon"]) is not None]
    return [
        s
        for s in catalog()["balloons"]
        if -111 < s["lon"] < -82 and 28 < s["lat"] < 51 and s["country"] == "US" and s["z"] < 1500
    ]


def quality(surface: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Discard suspect launch winds before training or scoring a column.

    A few raw surface rows report 70–100 m/s immediately followed by a
    normal ascent. Do not extrapolate those isolated values up the profile.
    """
    speed = np.hypot(surface[:, 3], surface[:, 4])
    wind = np.hypot(levels[:, :, 2], levels[:, :, 3])
    low = levels[:, :, 4] - surface[:, 5, None] < 420
    jump = (np.abs(wind - speed[:, None]) > 45.0) & low
    return (speed <= 65) & ~jump.any(axis=1) & ~(wind[:, PRESSURES >= 700] > 110).any(axis=1)


def prepare(first: int = 2005, only: str | None = None) -> None:
    COLUMN_DIR.mkdir(exist_ok=True, parents=True)
    for site in stations():
        if only and only != site["id"]:
            continue
        target = COLUMN_DIR / (site["id"] + ".npz")
        if target.is_file():
            continue
        source = ROOT / "archive" / (site["igra"] + ".zip")
        if NATIONAL and not source.is_file():
            source = BASE / "archive" / source.name
        data = parse(source, first)
        tmp = target.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **data)
        tmp.replace(target)
        LOG.info("%s %d soundings", target.name, len(data["hours"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only")
    prepare(only=ap.parse_args().only)
