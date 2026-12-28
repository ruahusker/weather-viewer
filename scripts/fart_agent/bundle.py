"""Assemble the sealed forecasts, decision list, numerical grids and maps for offline review.

Only files explicitly listed here are exported. Do not include raw observations,
credentials, machine paths, other forecasts or unverified maps in this archive.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import zipfile
from datetime import timedelta
from pathlib import Path

from pipeline.plains import extended_grid as grid
from scripts.fart_agent import atlas, issue
from scripts.fart_agent import files as f

LOG = logging.getLogger(__name__)


def guide(stamp: str, proof: str) -> str:
    time = f.initial(stamp)
    row, col = f.window(f.N)
    dx = grid.SPACING
    west, north = grid.LEFT + col.start * dx, grid.TOP - row.start * dx
    hours = ", ".join(f"{time + timedelta(hours=i):%H}Z" for i in f.HOURS)
    status = "Rehearsal" if stamp == f.DRESS else "Prospective forecast"
    return f"""# Northeast storm trial on {time:%d %B %Y} at {time:%H}Z

**{status} · Private experiment · Valid at {hours}.** Use for research only.

Open the PNGs in `graphics`. Each strip runs from the first hour to the fourth.
The two versions start from the same station, radar and balloon observations.
The `physics` version tracks measured echoes and transports vapor, cloud and
precipitating water. The `agent` version adds the decisions in
`bands-{stamp}.json`. Each hourly row adjusts the two projected velocity
components in km/h, then multiplies estimated condensation. Positive x points
right and positive y points down. Changes blend smoothly and cannot create
water. Surface temperatures evolve identically in both branches.

## Interpreting the maps

- **Reflectivity** shows the simulated maximum of two radar layers. The lower
  layer is a proxy for 1 km reflectivity. Dark blue is below 5 dBZ.
- **Coverage** measures how much of the transported pattern began in a measured
  radar area. Empty upstream regions, especially offshore, can produce
  misleading dry strips. This is neither a forecast probability nor a measure
  of skill.
- **QPF** is liquid equivalent, including the water in snow. The hourly field
  covers the preceding nominal hour. The running total starts at initialization.
- **Snow** is an estimate of new accumulation. Both fixed 10 to 1 and variable
  Kuchera ratios use the same hourly snow water. Neither represents snow depth.
- **Temperature**, dew point and wet bulb are in °F on the maps. These are
  extrapolations from the latest observations.

## Numerical data

Use `numpy.load("agent.npz", allow_pickle=False)` or load `physics.npz`.
Each field has shape (4, {f.N}, {f.N}) in time, row, column order. The first
index of each axis is zero. Cell centers in EPSG 5070 meters are given by
`x = {west} + (column + 0.5) * {dx}` and `y = {north} - (row + 0.5) * {dx}`.

| Arrays | Units |
|---|---|
| reflectivity, refl_1km | dBZ with −32 below the simulated minimum |
| precip_mm, total_mm, snow_water_mm | mm liquid equivalent |
| snow10_mm, kuchera_mm | mm new snow since initialization |
| temp_c, dew_c, wet_c | °C |
| ratio | Kuchera snow to liquid ratio |
| coverage | Fraction of arriving pattern with initial radar support |
| density | Particle weight arriving per cell |

## Checking provenance

The receipt for both branches is `sealed-{stamp}.json` with SHA-256
`{proof}`. The corresponding program and observation fingerprints, decisions,
timings and water accounting are included. `SHA256SUMS` covers the archive
contents other than itself. This packet contains no verification data. Neither
a balanced national atmosphere nor an independently validated forecast system
is implied by this case.
"""


def collect(home: Path, stamp: str, proof: str, maps: str) -> dict[str, bytes]:
    atlas.read(home, stamp, proof)
    receipt = f.check(home / f"sealed-{stamp}.json", proof)
    source = home / stamp
    directory = source / "graphics"
    record = f.check(directory / "rendered.json", maps)
    names = {f"{arm}-{k}.png" for arm in issue.ARMS for k in atlas.PRODUCTS}
    if (
        record["forecast"] != proof
        or record["source"] != f.hash_file(Path(atlas.__file__))
        or set(record["files"]) != names
    ):
        raise ValueError("Unmatched graphics")
    expected = {
        f"sealed-{stamp}.json": proof,
        f"plan-{stamp}.json": receipt["plan"],
        f"observed-{stamp}.json": receipt["sensors"],
        f"bands-{stamp}.json": receipt["choices"],
        "issued.json": receipt["forecast"],
        "graphics/rendered.json": maps,
    }
    arms = f.check(source / "issued.json", receipt["forecast"])["arms"]
    expected.update({f"{arm}.npz": arms[arm]["fields"] for arm in issue.ARMS})
    expected.update({f"graphics/{k}": h for k, h in record["files"].items()})
    output = {"README.md": guide(stamp, proof).encode()}
    for name, checksum in sorted(expected.items()):
        path = (home if name.endswith(f"-{stamp}.json") else source) / name
        raw = path.read_bytes()
        if path.is_symlink() or hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"Altered file {name}")
        output[name] = raw
    output["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(raw).hexdigest()}  {k}\n" for k, raw in sorted(output.items())
    ).encode("ascii")
    return output


def save(target: Path, items: dict[str, bytes]) -> str:
    """Build a byte-reproducible archive. Reject a conflicting earlier export."""
    if target.is_symlink() or target.is_dir():
        raise ValueError("Unexpected archive path")
    for name in items:
        if ".." in Path(name).parts or Path(name).is_absolute() or "\\" in name:
            raise ValueError("Invalid archive name")
    if not target.exists():
        with zipfile.ZipFile(target, "x") as z:
            for name, raw in sorted(items.items()):
                z.writestr(zipfile.ZipInfo(name), raw)
    with zipfile.ZipFile(target) as z:
        if z.namelist() != sorted(items) or any(
            z.read(k) != v for k, v in items.items()
        ):
            raise ValueError("Archive member changed")
    return f.hash_file(target)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("stamp", choices=[f.DRESS, f.ISSUE])
    p.add_argument("proof")
    p.add_argument("maps")
    args = p.parse_args()
    out = args.home / f"northeast-{args.stamp}.zip"
    LOG.info("Verified offline export %s", save(out, collect(**vars(args))))
