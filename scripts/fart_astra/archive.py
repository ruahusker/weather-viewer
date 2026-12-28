"""Reconstruct a national launch history without knowing which locations will be scored.

Use every antenna and every launch. Reuse observation-only files previously
downloaded for launch time. Never change the original, closed inventory.
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pipeline.plains import echo_satellite as abi
from pipeline.plains.storm_spatial import ANTENNAS
from scripts.fart_agent import files as f
from scripts.fart_unified import blind_inputs, satellite, sweeps

LOG = logging.getLogger(__name__)
HISTORY = "3317f04d2ba1aed4c634402b564fb4b311053c47a1bc0c8a2c567fe17dd6d20e"
CALENDAR = (
    491210,
    491382,
    491754,
    492230,
    492402,
    492602,
    492858,
    493146,
    493370,
    493650,
    493922,
    494094,
    494354,
    494610,
    494874,
    495078,
    495534,
    495746,
    496070,
    496290,
    496554,
    496782,
    497066,
    497246,
    497586,
    498018,
    498254,
    498510,
    498774,
    499194,
)


def inventory(root: Path) -> dict:
    index = f.check(root / "independent-inputs/inventory.json", HISTORY)["inputs"]
    if tuple(sorted(map(int, index))) != CALENDAR or len(ANTENNAS) != 106:
        raise ValueError("Changed launch list or radar network")
    return index


def choose(root: Path, cache: Path, t: int, tick: int, sites: dict, key: str) -> Path:
    if t not in CALENDAR or tick not in (t, t - 1, t - 2):
        raise ValueError("Use only the three pre-issue hours")
    if key == "abi":
        rel = Path("abi") / f"{tick}.npz"
        sig = sites["abi"]
    elif key in ANTENNAS:
        rel = Path("launch") / str(tick) / f"{key}.npz"
        sig = sites["radar"].get(key)
    else:
        raise ValueError("Unrecognized input")
    if tick == t and sig:
        old = root / "independent-inputs" / rel
        if f.hash_file(old) != sig:
            raise ValueError("Archived input changed")
        return old
    return cache / rel


def gather(root: Path, cache: Path, kind: str, workers: int) -> str:
    """Obtain the raw ABI channels or N0B site pairs. No scored site selection."""
    if not 1 <= workers <= 6:
        raise ValueError("Use 1-6 readers")
    index = inventory(root)
    cache.mkdir(exist_ok=True, parents=True)
    missing = []
    for t in CALENDAR:
        item = index[str(t)]
        for tick in (t, t - 1, t - 2):
            for s in ["abi"] if kind == "abi" else sorted(ANTENNAS):
                src = choose(root, cache, t, tick, item, s)
                if not src.is_file():
                    missing.append((cache, tick, s))
    LOG.info("Need %d additional %s histories", len(missing), kind)
    if kind == "abi":
        abi.collect(cache / "abi", [(tick, tick, 0) for _, tick, _ in missing], workers)
    else:
        counts = Counter()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for n, status in enumerate(pool.map(blind_inputs.pair, missing), 1):
                counts[status] += 1
                if n == 1 or n % 100 == 0 or n == len(missing):
                    LOG.info(
                        "%s %d/%d retrieved %s", kind, n, len(missing), dict(counts)
                    )
        if counts["retry"]:
            raise RuntimeError("Incomplete transfer, resume before sealing")
    out = {}
    for t in CALENDAR:
        for tick in (t, t - 1, t - 2):
            row = {}
            for s in ["abi"] if kind == "abi" else sorted(ANTENNAS):
                src = choose(root, cache, t, tick, index[str(t)], s)
                if not src.is_file():
                    row[s] = None
                    continue
                with np.load(src, allow_pickle=False) as z:
                    if s == "abi":
                        satellite.check(z, tick)
                    else:
                        sweeps.check(z, tick, s)
                row[s] = f.hash_file(src)
            if sum(bool(x) for x in row.values()) < (1 if kind == "abi" else 65):
                raise ValueError(f"Incomplete {kind} at {tick}")
            out[str(tick)] = row
    return f.record(cache / f"{kind}.json", {"source": HISTORY, "inventory": out})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("kind", choices=("abi", "radar"))
    p.add_argument("--workers", type=int, default=2)
    LOG.info("Observation inventory %s", gather(**vars(p.parse_args())))
