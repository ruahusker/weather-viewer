"""Look for independent surface support for the decided 2026 radar hits.

Diagnostic only. Both signed evaluations must be complete. Do not use any
verification field as an input. Match the previously used ASOS bracket, gauge
completeness rule and antenna overlap ordering from the development checks.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from pipeline.plains import archive as catalog
from pipeline.plains import domain, observations, records
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    blind_quality,
    blind_run,
    blind_score,
    portable_pairs,
)
from scripts.fart_unified import surface_witness as ground

LOG = logging.getLogger(__name__)
OFFICIAL = "5608cf7ca64679af1aa25c51e3f02f342af434c1f935543cb29a0935805d0137"
STATIONS = "a0a368911218d4107e62677e941795b80c2a0d9a86ca7feeead1b9e0ec50762b"
OBSERVED = "a63fed07fbe04fee77f0b2106ee5294bc73cc202aa1e8a752f7861657b92f831"


def inputs(root: Path, official: str, secondary: str | None) -> tuple:
    if official != OFFICIAL or not domain.EXTENDED:
        raise ValueError("Only the completed 2026 comparison is eligible")
    report, info, pairs, obs, lock = blind_quality.check(root, official)
    if any(report[k]["summary"]["decision"] != "hold" for k in ("main", "sensitivity")):
        raise ValueError("Changed decision")
    if not secondary:
        return info, pairs, obs, None
    dest = blind_run.folder(root) / "sensitivity90"
    screened = archive.read(dest / "report.json", secondary)
    method = archive.read(dest / "method.json", screened["method"])
    if (
        method["report"] != official
        or method["lock"] != lock
        or method["screen"] != [0.9, False]
        or method["code"] != digest(Path(blind_quality.__file__))
        or method["only"] != 20
        or method["late"] != [36, 60]
    ):
        raise ValueError("Unmatched alternative measurement")
    return info, pairs, obs, screened


def read_screen(
    directory: Path, proof: dict, key: str, truth: np.ndarray
) -> np.ndarray:
    """Reuse only already verified, measured pixels. Never fetch a new source."""
    wet = truth >= 20
    if not wet.any():
        return blind_quality.labels(truth, wet)
    path = directory / "sensitivity90/observations" / (key + ".npz")
    if path.is_symlink() or digest(path) != proof["files"][key]:
        raise ValueError("Changed screen")
    with np.load(path, allow_pickle=False) as z:
        size = int(wet.sum())
        bits = z["bits"]
        if (
            str(z["method"]) != proof["method"]
            or str(z["key"]) != key
            or str(z["original"]) != hashlib.sha256(truth.tobytes()).hexdigest()
            or bits.dtype != np.uint8
            or bits.shape != ((size + 7) // 8,)
        ):
            raise ValueError("Unmatched original radar")
        mask = np.zeros_like(wet)
        mask[wet] = np.unpackbits(bits, count=size)
        if not np.array_equal(bits, np.packbits(mask[wet])):
            raise ValueError("Corrupt screen")
    return blind_quality.labels(truth, mask)


def verify_stations() -> None:
    if (
        digest(catalog.ROOT / "sites.json") != STATIONS
        or digest(observations.PROCESSED / "surface-2026.npy") != OBSERVED
    ):
        raise ValueError("Station data changed since the decision")


class Surface:
    def __init__(self) -> None:
        verify_stations()
        self.start = observations.hour(datetime.fromisoformat("2026-01-01T00:00Z"))
        hours = (
            observations.hour(datetime.fromisoformat("2027-01-01T00:00Z")) - self.start
        )
        self.data = np.load(
            observations.PROCESSED / "surface-2026.npy",
            mmap_mode="r",
            allow_pickle=False,
        )[:hours]
        sites = catalog.catalog()["surface"]
        if self.data.shape != (hours, len(sites), len(observations.SURFACE)):
            raise ValueError("Incorrect archive dimensions")
        self.usable = records.gauge_targets(self.data, self.start)
        selected = []
        for index, item in enumerate(sites):
            if (
                item["asos"]
                and item["gauge"]
                and (p := domain.pixel(item["lat"], item["lon"])) is not None
            ):
                selected.append((index, *p))
        self.index = np.asarray(selected, dtype=int)

    def reports(self, t: int, center: tuple) -> tuple:
        tick = t - self.start
        if not 0 <= tick < len(self.data) - 1:
            raise ValueError("Invalid ASOS hour")
        station, r, c = self.index.T
        i, j = r - center[0] + 64, c - center[1] + 64
        ok = (i >= 0) & (i < 128) & (j >= 0) & (j < 128)
        select = np.s_[tick : tick + 2, station[ok]]
        good, z = ground.reported(self.data[select], self.usable[select])
        return station[ok][good], i[ok][good], j[ok][good], z[good]


def nearest(
    row: portable_pairs.choices.Pair, y: np.ndarray, info: dict, surface: Surface
) -> tuple:
    closest = {}
    overlaps = 0
    for i, hour in enumerate(row.h):
        if hour < 36 or not np.isfinite(y[i]).any():
            continue
        site = str(row.s[i])
        tick = int(row.t) + int(hour)
        records0 = surface.reports(tick, tuple(info["centers"][site]))
        for sid, r, c, witness in zip(*records0, strict=True):
            if not np.isfinite(y[i, r, c]):
                continue
            key = int(sid), tick
            rank = ground.proximity(r, c, site)
            if key in closest:
                overlaps += 1
                if closest[key][0] <= rank:
                    continue
            closest[key] = rank, i, r, c, witness
    return closest, overlaps


def tally(
    row: portable_pairs.choices.Pair, dry: np.ndarray, y: np.ndarray, selected: dict
) -> tuple:
    n = len(ground.WIDTHS)
    exposures = np.zeros((n, len(ground.MEASURES)), "i8")
    counts = np.zeros((n, len(ground.FEATURES), len(ground.MEASURES)), "i8")
    for _, i, r, c, witness in selected.values():
        for j, width in enumerate(ground.WIDTHS):
            d = width // 2
            if min(r, c, 127 - r, 127 - c) < d:
                continue
            sl = np.s_[i, r - d : r + d + 1, c - d : c + d + 1]
            truth = y[sl]
            if not np.isfinite(truth).all():
                continue
            flags = ground.flags(row.b[sl], row.m[sl], truth, dry[sl])
            counts[j] += flags[:, None] & witness[None]
            exposures[j] += witness
    if exposures[0, 0] != len(selected):
        raise ValueError("Lost a selected station hour")
    return counts, exposures


def tables(counts: np.ndarray, exposures: np.ndarray) -> dict:
    return {
        str(w): ground.table(counts[j], exposures[j])
        for j, w in enumerate(ground.WIDTHS)
    }


def run(root: Path, official: str, secondary: str | None = None) -> str:
    info, pairs, obs, screened = inputs(root, official, secondary)
    surface = Surface()
    base = blind_run.folder(root)
    used = set()
    overlap = 0
    by_launch = {}
    sums = None
    exposures = None
    for issue, pin in sorted(pairs["files"].items()):
        t = int(issue)
        row, dry = portable_pairs.read_pair(
            base / f"{t}.npz", pin, info, t, pairs["method"]
        )
        truth = blind_score.observations(
            blind_score.reserve(root) / "labels", obs, info, t
        )
        chosen, repeats = nearest(row, truth, info, surface)
        if not used.isdisjoint(chosen):
            raise ValueError("Repeated station and time across launches")
        used.update(chosen)
        overlap += repeats
        if screened:
            for i in sorted({v[1] for v in chosen.values()}):
                key = f"{row.s[i]}-{t + int(row.h[i])}"
                truth[i] = read_screen(base, screened, key, truth[i])
        counts, total = tally(row, dry, truth, chosen)
        sums = counts if sums is None else sums + counts
        exposures = total if exposures is None else exposures + total
        by_launch[issue] = tables(counts, total)
    if len(by_launch) != 30 or not used:
        raise ValueError("Incomplete verification")
    verify_stations()
    item = {
        "official": official,
        "secondary": secondary,
        "surface": OBSERVED,
        "stations": STATIONS,
        "monthly": records.GAUGE_QC,
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (ground, domain, observations, records)
        },
        "code": digest(Path(__file__)),
        "station_count": len({u[0] for u in used}),
        "overlaps": overlap,
        "overall": tables(sums, exposures),
        "by_launch": by_launch,
    }
    return freeze(base / ("surface90.json" if secondary else "surface.json"), item)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("official")
    parser.add_argument("--secondary")
    LOG.info("Station report %s", run(**vars(parser.parse_args())))
