"""National cost and boundary check of the sealed regional solver, without tuning.

Use the same past observations as the Northeast trial. The only forecast
access is a separate integrity check of the original regional computation.
No outcomes, other model grids, alternate weather decisions or public output.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

from scripts.fart_agent import files as f
from scripts.fart_agent import issue

LOG = logging.getLogger(__name__)
SEAL = "5b4e5c9787824248d2fb49987e16ccfdf540c4ce590530f5f8ca0297262fb24f"
TIME = "2026122817"
LAYERS = ("composite", "km")
TIMES = ("2026122815", "2026122816", TIME)
OFFSET = ("station", "sounding")
OBS = ("surface", "gauges", "levels", *OFFSET)
Y0, X0 = (s.start for s in f.window(f.N))


def starts(n: int) -> np.ndarray:
    """Fewest full-width windows, equal spacing, both edges covered."""
    if n < f.N:
        raise ValueError("Grid smaller than a window")
    return np.linspace(0, n - f.N, (n + f.N - 1) // f.N).round().astype(int)


def shift(data: dict, y: int, x: int) -> dict:
    """Recover 480-square input and floating station indices for this core."""
    h, w = data["active"].shape
    if not 0 <= y <= h - f.N or not 0 <= x <= w - f.N:
        raise ValueError("Window outside delivery footprint")
    z = {k: data[k] for k in OBS}
    for k in OFFSET:
        z[k] = z[k].copy()
        z[k][:, :2] += np.array([X0 - x, Y0 - y], dtype="f")
    z["radar"] = data["radar"][:, :, y : y + f.SIZE, x : x + f.SIZE].copy()
    z["terrain"] = data["terrain"][y : y + f.SIZE, x : x + f.SIZE].copy()
    if z["terrain"].shape != (f.SIZE, f.SIZE) or z["radar"].shape != (
        3,
        2,
        f.SIZE,
        f.SIZE,
    ):
        raise ValueError("Incomplete upstream space")
    return z


def fill_elevation(z: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Nearest terrain only outside the slanted footprint. Never extend radar here."""
    if (
        active.dtype != bool
        or not active.any()
        or z.ndim != 2
        or np.isinf(z).any()
        or not np.array_equal(np.isfinite(z), active)
    ):
        raise ValueError("Invalid terrain")
    masked = np.pad(z, f.PAD, constant_values=np.nan)
    nearest = distance_transform_edt(
        ~np.isfinite(masked), return_indices=True, return_distances=False
    )
    return masked[tuple(nearest)]


def pack(home: Path) -> str:
    from pipeline.plains import extended_grid as grid

    stamp = TIME
    r = f.check(home / f"sealed-{stamp}.json", SEAL)
    if stamp != f.ISSUE or r["issue"] != stamp:
        raise ValueError("Unregistered start")
    issue.plan(home, stamp, r["plan"])
    pilot = f.packet(home, stamp, r["sensors"])
    origin = f.check(home / f"observed-{stamp}.json", r["sensors"])["source"]
    if f.hash_file(grid.ELEVATION) != origin["terrain"]:
        raise ValueError("Different terrain")
    active = grid.mask()
    z = fill_elevation(grid.terrain().astype("f"), active)
    obs = np.full((3, 2, *z.shape), np.nan, "f")
    for i, t in enumerate(TIMES):
        base = home.parent / "handoff-20261228/radar" / f"radar-{t}.npz"
        if f.hash_file(base) != origin["radar-" + t]["source"]:
            raise ValueError("Different radar scan")
        with np.load(base, allow_pickle=False) as s:
            if str(s["stamp"]) != t:
                raise ValueError("Time mismatch")
            for j, key in enumerate(LAYERS):
                obs[i, j, f.PAD : -f.PAD, f.PAD : -f.PAD][active] = s[key]
    data = {k: pilot[k] for k in OBS}
    data.update(active=active, terrain=z, radar=obs)
    test = shift(data, Y0, X0)
    for k in test:
        if not np.array_equal(test[k], pilot[k], equal_nan=True):
            raise ValueError("Regional test differs for " + k)
    count = 0
    cols = list(map(int, starts(active.shape[1])))
    rows = list(map(int, starts(active.shape[0])))
    for y in rows:
        for x in cols:
            if active[y : y + f.N, x : x + f.N].any():
                count += 1
    LOG.info("%d windows with active cells, out of %d", count, len(rows) * len(cols))
    dest = home / "national-cost"
    dest.mkdir(exist_ok=True)
    return f.record(
        dest / "packet.json",
        {
            "seal": SEAL,
            "sensor": r["sensors"],
            "issue": stamp,
            "windows": count,
            "shape": list(active.shape),
            "active": int(active.sum()),
            "rows": rows,
            "cols": cols,
            "source": f.hash_file(Path(__file__)),
            "fields": f.arrays(dest / "packet.npz", data),
        },
    )


def read(home: Path, pin: str) -> tuple[dict, dict]:
    dest = home / "national-cost"
    p = f.check(dest / "packet.json", pin)
    fields = dest / "packet.npz"
    if (
        f.hash_file(fields) != p["fields"]
        or p["source"] != f.hash_file(Path(__file__))
        or p["issue"] != TIME
        or p["seal"] != SEAL
    ):
        raise ValueError("Different packet")
    with np.load(fields, allow_pickle=False) as data:
        z = dict(data)
    if list(z["active"].shape) != p["shape"] or int(z["active"].sum()) != p["active"]:
        raise ValueError("Unmatched national geometry")
    return p, z


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    start = time.monotonic()
    LOG.info(
        "Packet %s in %.2f s",
        pack(**vars(parser.parse_args())),
        time.monotonic() - start,
    )
