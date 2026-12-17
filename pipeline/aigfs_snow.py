"""Experimental AIGFS snow totals using six-hour precipitation and thermal profiles."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

import eccodes
import numpy as np

from . import kuchera
from .models import aigfs
from .raster import publish

FIXED = {"snow_10to1_6hr": 6, "snow_10to1_12hr": 12}
PRODUCTS = {**kuchera.PRODUCTS, **FIXED}


def run_id(path: Path) -> str | None:
    match = re.fullmatch(r"aigfs_(\d{8})_(\d{2})_f\d{3}\.grib2", path.name)
    return match[1] + match[2] if match else None


def warmest_temperature(t2: np.ndarray, terrain: np.ndarray, fields: dict) -> np.ndarray:
    """Ignore pressure surfaces below the terrain, including in the Rockies."""
    warm = t2.copy()
    for level in aigfs.SNOW_LEVELS:
        np.maximum(warm, fields["t", level], out=warm, where=fields["gh", level] >= terrain)
    return warm


def estimates(qpf_mm: np.ndarray, start_k: np.ndarray, end_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Require a freezing profile at both endpoints. Return fixed and Kuchera inches."""
    cold = np.maximum(start_k, end_k) <= 273.15
    water = np.where(cold, np.maximum(qpf_mm, 0) / 25.4, 0)
    return water * 10, water * kuchera.snow_ratio(end_k)


def _terrain(directory: Path, run: str) -> tuple[np.ndarray, str]:
    with aigfs.terrain_path(directory, run).open("rb") as stream:
        gid = eccodes.codes_grib_new_from_file(stream)
        if gid is None:
            raise ValueError("Empty AIGFS terrain file")
        try:
            get = eccodes.codes_get
            aigfs.validate_terrain(gid, run)
            return eccodes.codes_get_values(gid).reshape(get(gid, "Nj"), get(gid, "Ni")), get(gid, "md5GridSection")
        finally:
            eccodes.codes_release(gid)


def _profile(path: Path, run: str, hour: int, terrain: np.ndarray, grid: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Read only the screen, air temperatures, level heights and interval QPF."""
    wanted = {(key, p) for p in aigfs.SNOW_LEVELS for key in ("gh", "t")}
    wanted.add(("2t", 2))
    if hour:
        wanted.add(("tp", 0))
    fields = {}
    with path.open("rb") as stream:
        while wanted and (gid := eccodes.codes_grib_new_from_file(stream)) is not None:
            try:
                get = eccodes.codes_get
                name, level = get(gid, "shortName"), get(gid, "level")
                key = name, level
                if key not in wanted:
                    continue
                if name == "tp" and (get(gid, "stepType") != "accum" or get(gid, "startStep") != hour - 6):
                    continue
                if name != "tp" and get(gid, "stepType") != "instant":
                    continue
                kind = {"2t": "heightAboveGround", "tp": "surface"}.get(name, "isobaricInhPa")
                if get(gid, "typeOfLevel") != kind:
                    continue
                if (get(gid, "dataDate") != int(run[:8]) or get(gid, "dataTime") != int(run[8:]) * 100
                        or get(gid, "endStep") != hour or get(gid, "md5GridSection") != grid
                        or get(gid, "units") != {"gh": "gpm", "tp": "kg m**-2"}.get(name, "K")
                        or get(gid, "numberOfMissing")):
                    raise ValueError(f"Inconsistent AIGFS snow input at F{hour:03d} {key}")
                fields[key] = eccodes.codes_get_values(gid).reshape(terrain.shape)
                wanted.remove(key)
            finally:
                eccodes.codes_release(gid)
    if wanted:
        raise ValueError(f"Incomplete AIGFS snow profile at F{hour:03d}: {wanted}")
    return warmest_temperature(fields["2t", 2], terrain, fields), fields.get(("tp", 0))


def totals(current: Path, hour: int, history: dict[int, Path], requested: list[str]) -> dict[str, np.ndarray]:
    """Apply the ratio separately for each six-hour period before summing."""
    run = run_id(current)
    targets = {k: PRODUCTS[k] for k in requested if k in PRODUCTS and PRODUCTS[k] <= hour}
    if not targets or not run or hour not in aigfs.get_run_fxx(int(run[8:])):
        return {}
    output = {}
    profiles = {}
    terrain = None
    paths = {**history, hour: current}
    fixed = variable = None
    for start in reversed(aigfs.snow_lookback(hour, max(targets.values()))):
        end = start + 6
        if any(h not in paths or run_id(paths[h]) != run or not paths[h].name.endswith(f"_f{h:03d}.grib2")
               for h in (start, end)):
            break
        cache = paths[end].with_suffix(".snow-v1.npz")
        try:
            with np.load(cache, allow_pickle=False) as saved:
                a, b = saved["fixed"], saved["variable"]
        except FileNotFoundError:
            if terrain is None:
                terrain, grid = _terrain(current.parent, run)
            for h in (start, end):
                if h not in profiles:
                    profiles[h] = _profile(paths[h], run, h, terrain, grid)
            a, b = estimates(profiles[end][1], profiles[start][0], profiles[end][0])
            a, b = a.astype(np.float32), b.astype(np.float32)
            buf = BytesIO()
            np.savez_compressed(buf, fixed=a, variable=b)
            publish(cache, buf.getvalue())
        fixed = a if fixed is None else fixed + a
        variable = b if variable is None else variable + b
        for key, length in targets.items():
            if hour - start == length:
                output[key] = fixed if key in FIXED else variable
    return output
