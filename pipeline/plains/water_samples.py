"""Co-located snow-depth and snow-water observations from GHCN-Daily.

Keep only explicit CoCoRaHS measurements at the very same site, date and
clock time. WESD is snow on the ground, in tenths of mm. SNWD is in mm.
https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt
"""

from __future__ import annotations

import argparse
import gzip
import logging
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from .archive import ROOT
from .daily_reports import retrieve, stations, utc_hour

LOG = logging.getLogger(__name__)
DIRECTORY = ROOT / "water-reports"
ROWS = np.dtype(
    [
        ("valid", "<i4"),
        ("id", "S11"),
        ("y", "<i2"),
        ("x", "<i2"),
        ("depth", "<f4"),
        ("water", "<f4"),
    ]
)
SITES = dict[bytes, tuple[int, int, str]]
CLOCKS = frozenset((b"0500", b"0600", b"0700", b"0800", b"0900"))


def subset(year: int) -> Path:
    """Keep raw US snow measurements to allow small transfers to the training host."""
    dest = DIRECTORY / f"{year}.csv.gz"
    if not dest.exists():
        source = retrieve(f"csv.gz/by_year/{year}.csv.gz")
        tmp = dest.with_suffix(".part")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with (
            gzip.open(source, "rb") as src,
            gzip.open(tmp, "wb", compresslevel=1) as output,
        ):
            for line in src:
                if line.startswith(b"US") and line[21:25] in (b"SNWD", b"WESD"):
                    output.write(line)
        tmp.replace(dest)
    return dest


def paired(lines: Iterable[bytes], sites: SITES) -> Iterator[tuple]:
    """Join two explicitly reported measurements without imputing missing values."""
    pending: dict[bytes, dict[bytes, tuple[int, bytes] | None]] = {}
    current = b""

    def close_day() -> Iterator[tuple]:
        for site, fields in pending.items():
            depth = fields.get(b"SNWD")
            water = fields.get(b"WESD")
            if not depth or not water or depth[1] != water[1]:
                continue
            # A 0.1 mm water measurement can round up relative to whole mm of snow.
            if depth[0] > 2032 or water[0] > 10 * depth[0] + 5:
                continue
            y, x, zone = sites[site]
            yield (
                utc_hour(current, depth[1], zone),
                site,
                y,
                x,
                depth[0] / 25.4,
                water[0] / 254,
            )

    for line in lines:
        if line[:11] not in sites:
            continue
        site, day, element, raw, flag, qc, source, clock = line.rstrip(b"\r\n").split(
            b","
        )
        if day != current:
            if day < current:
                raise ValueError("Snow archive is out of order")
            yield from close_day()
            current = day
            pending.clear()
        if element not in (b"SNWD", b"WESD"):
            continue
        fields = pending.setdefault(site, {})
        if (
            element in fields
            or qc
            or flag not in (b"", b"T")
            or source != b"N"
            or clock not in CLOCKS
            or not raw.isdigit()
        ):
            fields[element] = None
        else:
            fields[element] = (0 if flag == b"T" else int(raw), clock)
    yield from close_day()


def pack(year: int, sites: SITES) -> None:
    """Store raw target pairs by UTC reporting hour, without derived weather data."""
    path = DIRECTORY / f"pairs-{year}.npy"
    with gzip.open(subset(year), "rb") as src:
        # NOAA can append late reports after the chronological daily blocks.
        # Bring them together before checking for duplicate station reports.
        ordered = sorted((s for s in src if s[:11] in sites), key=lambda s: s[12:20])
    if ordered and (
        ordered[0][12:16] != ordered[-1][12:16]
        or ordered[0][12:16] != str(year).encode()
    ):
        raise ValueError("Wrong snow archive year")
    rows = np.fromiter(paired(ordered, sites), dtype=ROWS)
    del ordered
    if not len(rows):
        raise ValueError("No paired snow measurements")
    rows.sort(order="valid")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as output:
        np.save(output, rows, allow_pickle=False)
    tmp.replace(path)
    LOG.info(
        "%d %d pairs, %d snowy, %d sites",
        year,
        len(rows),
        (rows["depth"] >= 1).sum(),
        len(np.unique(rows["id"])),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, nargs="+")
    args = parser.parse_args()
    inventory = stations()
    for year in args.years:
        pack(year, inventory)
