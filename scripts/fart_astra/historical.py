"""Causal weather packets for the dedicated forecasting process.

Retain the original time conventions and coordinate system. No forecast,
verification site selection or outcomes are used when packing any issue.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
from pyproj import Geod

from pipeline.plains import extended_grid as grid
from pipeline.plains import records
from pipeline.plains.observations import instant
from scripts.fart_agent import files as f
from scripts.fart_astra import archive
from scripts.fart_astra import observations as obs

PRACTICE = 477070
ABI = "c07e7ec1f4c0491852ff3b80296804c809e53bdc0d6d8f3f03e584bec981d537"
LOG = logging.getLogger(__name__)
PERIODS = ((-2, 0), (-1, 1), (-1, 0), (0, 1), (0, 0))


@lru_cache(maxsize=150)
def lookup(lon: float, lat: float) -> tuple:
    """Project the local 3 km true-north tile by geodesic distance and bearing."""
    project = grid.transform()
    x, y = project.transform(lon, lat)
    c, r = int((x - grid.LEFT) // 3000), int((grid.TOP - y) // 3000)
    i, j = np.mgrid[
        max(0, r - 78) : min(r + 79, grid.HEIGHT),
        max(0, c - 78) : min(c + 79, grid.WIDTH),
    ]
    px = grid.LEFT + 3000 * (j + 0.5)
    py = grid.TOP - 3000 * (i + 0.5)
    a, b = project.transform(px, py, direction="INVERSE")
    bearing, _, distance = Geod(ellps="WGS84").inv(
        np.full_like(a, lon), np.full_like(b, lat), a, b
    )
    angle = np.deg2rad(bearing)
    col = np.floor(72 + distance * np.sin(angle) / 3000).astype("i4")
    row = np.floor(72 - distance * np.cos(angle) / 3000).astype("i4")
    selected = (
        (distance <= 210000) & (col >= 0) & (row >= 0) & (col < 144) & (row < 144)
    )
    return (i[selected].astype("i4"), j[selected].astype("i4")), (
        row[selected],
        col[selected],
    )


def blended(
    cache: Path, root: Path, index: dict, t: int, tick: int, expected: dict | None
) -> tuple:
    base = np.full((2, *obs.SIZE), np.nan, "f")
    track = {}
    for site in sorted(archive.ANTENNAS):
        if t == PRACTICE:
            rel = Path("launch") / str(tick) / f"{site}.npz"
            src = root / rel if tick == t and (root / rel).is_file() else cache / rel
        else:
            src = archive.choose(root, cache, t, tick, index[str(t)], site)
        sig = None if not src.is_file() else f.hash_file(src)
        if expected is not None and expected[str(tick)][site] != sig:
            raise ValueError("Different radar coverage")
        if sig is None:
            continue
        with np.load(src, allow_pickle=False) as z:
            pair, origin, times = archive.sweeps.check(z, tick, site)
        if f.hash_file(src) != sig:
            raise ValueError("Radar changed during read")
        dest, tile = lookup(*map(float, origin))
        for a, b in zip(base, pair, strict=True):
            a[dest] = np.fmax(a[dest], b[tile])
        track[site] = [sig, times.tolist()]
    if len(track) < 65:
        raise ValueError(f"Sparse radar at {tick}")
    return base, track


def channels(
    cache: Path, root: Path, index: dict, t: int, tick: int, expected: dict | None
) -> tuple:
    if t == PRACTICE:
        src = (root if tick == t else cache) / "abi" / f"{tick}.npz"
    else:
        src = archive.choose(root, cache, t, tick, index[str(t)], "abi")
    sig = None if not src.is_file() else f.hash_file(src)
    if expected is not None and expected[str(tick)] != sig:
        raise ValueError("Different satellite coverage")
    if sig is None:
        if tick == t:
            raise ValueError("Missing at launch")
        return np.full((2, 2, *obs.SIZE), np.nan, np.float16), None
    with np.load(src, allow_pickle=False) as z:
        values = archive.satellite.check(z, tick)
        cut = values[:, 96:-96, 96:-96].astype(np.float16)
        if cut.shape != (4, *obs.SIZE):
            raise ValueError("Archive grid mismatch")
        cut[cut == archive.abi.MISSING] = np.nan
        stamps = z["stamps"].tolist()
    if f.hash_file(src) != sig:
        raise ValueError("ABI changed during read")
    return cut.reshape(2, 2, *obs.SIZE), [sig, stamps]


def reports(t: int, book: dict) -> dict:
    surf = records.surface_history(t - 24, t).astype("f")
    surf[:, [not r["asos"] for r in book["surface"]]] = np.nan
    surf[:, [not r["gauge"] for r in book["surface"]], 8] = np.nan
    latest = (t - 2) // 12 * 12
    up = records.upper_history(latest - 12, latest)
    elev = np.asarray([r["z"] for r in book["balloons"]])
    up[~(up[:, :, :, 4] > elev[None, :, None])] = np.nan
    if (
        len(surf) != 25
        or len(up) != 2
        or min(np.isfinite(surf[-3:, :, 0]).sum(1)) < 400
        or np.isfinite(up[-1, :, 3, 0]).sum() < 30
    ):
        raise ValueError(f"Sparse surface or upper-air observation for {t}")
    return {
        "asos": surf,
        "upper": up,
        "upper_t": np.array([latest - 12, latest]) * 3600,
        "epoch": np.int64(t * 3600),
    }


def pack(
    root: Path,
    cache: Path,
    index: dict,
    t: int,
    base: dict,
    book: dict,
    static: dict,
    radar: dict | None,
    abi: dict | None,
    out: Path,
) -> str:
    if t != PRACTICE and (t not in archive.CALENDAR or radar is None or abi is None):
        raise ValueError("Unregistered issue")
    frames = []
    images = []
    details = {}
    for k, (offset, pos) in enumerate(PERIODS):
        tick = t + offset
        if obs.COUNTDOWN[k] != offset * 60 - pos * 20:
            raise ValueError("Unexpected time order")
        if str(tick) not in details:
            values, sources = blended(cache, root, index, t, tick, radar)
            sat, keys = channels(cache, root, index, t, tick, abi)
            details[str(tick)] = {"radar": sources, "abi": keys}
        frames.append(values[pos].astype(np.float16))
        images.append(sat[pos])
    a = reports(t, book)
    fields = {
        **base,
        **a,
        "minutes": np.array(obs.COUNTDOWN),
        "base": np.stack(frames),
        "abi": np.stack(images),
    }
    if any(np.isinf(v).any() for v in fields.values()):
        raise ValueError("Invalid weather")
    dest = out / instant(t).strftime(obs.LEX)
    dest.mkdir(parents=True, exist_ok=True)
    sig = f.arrays(dest / "weather.npz", fields)
    return f.record(
        dest / "receipt.json",
        {
            "packet": sig,
            "stamp": dest.name,
            "static": static,
            "raw_scans": details,
            "reports": np.isfinite(a["asos"][:, :, 0]).sum(1).tolist(),
            "station_data": {
                k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in a.items()
            },
            "minutes": list(obs.COUNTDOWN),
            "fields": {k: list(v.shape) for k, v in fields.items()},
        },
    )


def build(
    root: Path, out: Path, practice: bool = False, reference: str | None = None
) -> str:
    main = Path("data/plains")
    src = main / "conus/sites.json"
    book = json.loads(src.read_bytes())
    static = {"catalog": f.hash_file(src)}
    base = obs.geography(main, book, static)
    cache = root / "qc/astra" / ("practice" if practice else "cache")
    if practice:
        index, radar, abi = {}, None, None
        dates = [PRACTICE]
    else:
        if not reference:
            raise ValueError("Radar inventory receipt required")
        index = archive.inventory(root)
        radar = f.check(cache / "radar.json", reference)["inventory"]
        abi = f.check(cache / "abi-history.json", ABI)["inventory"]
        dates = archive.CALENDAR
    result = {}
    for t in dates:
        result[str(t)] = pack(
            root, cache, index, t, base, book, static, radar, abi, out
        )
        LOG.info("Packed %d (%d of %d)", t, len(result), len(dates))
    return f.record(
        out / "cases.json", {"source": f.hash_file(Path(__file__)), "cases": result}
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--practice", action="store_true")
    p.add_argument("--reference")
    LOG.info("Cases %s", build(**vars(p.parse_args())))
