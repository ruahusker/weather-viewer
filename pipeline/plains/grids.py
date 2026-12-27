"""Numeric Plains grids, stored privately in the order of the forecast cells.

Maps, hover readouts, and time series share these values. No reverse color
lookup or forecast-model cache is involved, and the API need not load torch.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import extended_grid, national_grid, phase
from .coverage import HORIZON, NATIONAL
from .domain import BOUNDS, HEIGHT, PROJECTED, WIDTH, grid, mask, pixel, zone
from .products import (
    ACCUMULATIONS,
    DAILY,
    ENERGY,
    EVOLVING_RADAR,
    METERS,
    PARAMETERS,
    PHASE_TYPES,
    SNOW_6H,
    WINDS,
    first_hour,
)

FILL = -32768
TYPE = np.dtype("<i2")
FORMAT = 1


def precision(name: str) -> tuple[float, float]:
    """Scale and offset. Heights are half meters and precipitation thousandths of inches."""
    if name in METERS:
        return 2, 0.0
    if name == "echo_tops":
        return 0.1, 0.0  # 10 ft increments in signed 16-bit storage
    if name in ("pbl_height", "ceil", "efhl"):
        return 1, 0.0
    if name in ("vort_500mb", "msi", "scp"):
        return 10, 0.0
    if name in ("cape", "cin", *ENERGY, "lcl", "frzlvl", "srh_01km", "srh_03km"):
        return 1, 0.0
    if name in ACCUMULATIONS or name in ("precip_total", "pwat", "new_snow_24h", "lightning"):
        return 1000, 0.0
    if name.endswith("_dir"):
        return 10, 0.0
    return 100, 1000.0 if name == "mslp" else 0.0


def pack(name: str, values: np.ndarray) -> np.ndarray:
    scale, offset = precision(name)
    codes = np.rint((values - offset) * scale)
    known = np.isfinite(codes)
    if np.any(known & (np.abs(codes) > 32767)):
        raise ValueError(f"Out-of-range value in {name}")
    return np.where(known, codes, FILL).astype(TYPE)


def unpack(name: str, codes: np.ndarray) -> np.ndarray:
    scale, offset = precision(name)
    return np.where(codes == FILL, np.nan, codes.astype(np.float32) / scale + offset)


@lru_cache(maxsize=1)
def indices() -> np.ndarray:
    lut = np.full((HEIGHT, WIDTH), -1, np.int32)
    lut[mask()] = np.arange(mask().sum())
    return lut


@lru_cache(maxsize=1)
def centers() -> tuple[np.ndarray, np.ndarray]:
    return tuple(f[mask()] for f in grid())


def cell_index(lat: float, lon: float) -> int | None:
    pos = pixel(lat, lon)
    if pos is None:
        return None
    idx = int(indices()[pos])
    return idx if idx >= 0 else None


class Writer:
    """Assemblage in a private staging directory. No readers until the run is complete."""

    def __init__(self, folder: Path, horizon: int = HORIZON) -> None:
        if horizon != HORIZON and not (NATIONAL and horizon == 84 and PROJECTED is extended_grid):
            raise ValueError("Invalid forecast period for this grid")
        self.horizon = horizon
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=False)
        self.hours: dict[str, list[int]] = {}
        self.cells = int(mask().sum())
        self.storage = None
        self.simulated_echoes = False
        if NATIONAL:
            from .compressed import Storage

            self.storage = Storage(self.folder, self.cells, self.horizon)

    def add(self, name: str, h: int, values: np.ndarray) -> np.ndarray:
        """Return display values rounded to exactly the same resolution as the API."""
        if name not in PARAMETERS and not (name.endswith("_dir") and name[:-4] in WINDS):
            raise ValueError("Unknown product")
        hours = self.hours.setdefault(name, [])
        if not 0 <= h <= self.horizon or (hours and h <= hours[-1]) or values.shape != (self.cells,):
            raise ValueError(f"Invalid {name} frame {h}")
        encoded = pack(name, values)
        file = self.folder / (name + ".i16")
        if self.storage:
            if h < first_hour(name.removesuffix("_dir")):
                raise ValueError(f"Too early for {name} frame {h}")
            self.storage.write(name, h, encoded)
        else:
            with file.open("ab") as out:
                out.write(encoded.tobytes())
        hours.append(h)
        return unpack(name, encoded)

    @staticmethod
    def _write(file: Path, data: np.ndarray, offset: int) -> None:
        # Disjoint time slots let render workers finish out of order.
        import os

        fd = os.open(file, os.O_WRONLY | os.O_CREAT, 0o644)
        try:
            raw = memoryview(np.ascontiguousarray(data)).cast("B")
            while raw:
                n = os.pwrite(fd, raw, offset)
                if n <= 0:
                    raise OSError("Unable to write forecast grid")
                raw = raw[n:]
                offset += n
        finally:
            os.close(fd)

    def add_phase(self, h: int, codes: np.ndarray, values: np.ndarray) -> None:
        """Store the three underlying probabilities in the same order as the category grid."""
        if (
            codes.shape != (self.cells, 3)
            or codes.dtype != np.dtype("<u2")
            or np.any(codes.sum(1) > 1000)
            or not np.array_equal(phase.category(codes), values)
        ):
            raise ValueError("Phase map and probabilities disagree")
        if NATIONAL:
            self._write(self.folder / phase.FILE, codes, (h - 1) * codes.nbytes)
            return
        with (self.folder / phase.FILE).open("ab") as f:
            if f.tell() != (h - 1) * self.cells * 6:
                raise ValueError("Out of order precipitation phase")
            codes.tofile(f)

    def finish(self, *, publish: bool = True) -> None:
        if (
            "precip_phase" in self.hours
            and (self.folder / phase.FILE).stat().st_size != min(60, self.horizon) * self.cells * 6
        ):
            raise ValueError("Incomplete precipitation type grids")
        for name, hours in self.hours.items():
            if NATIONAL:
                start = first_hour(name.removesuffix("_dir"))
                if self.simulated_echoes and name in EVOLVING_RADAR and 0 not in hours:
                    # A site outage can remove F00. Never create a synthetic observation.
                    start = 1
                if hours != list(range(start, start + len(hours))):
                    raise ValueError(f"Incomplete or out-of-order {name}")
            if self.storage:
                self.storage.finalize(name, hours)
            elif (self.folder / (name + ".i16")).stat().st_size != TYPE.itemsize * self.cells * len(hours):
                raise OSError(f"Truncated numerical grid {name}")
            if name in WINDS and hours != self.hours.get(name + "_dir"):
                raise ValueError(f"Missing wind directions for {name}")
        if publish:
            self.index()

    def index(self, through: int | None = None) -> None:
        """Expose a contiguous prefix while later numerical rows are still private."""
        hours = self.hours
        if through is not None:
            if not self.storage or not 0 <= through < self.horizon:
                raise ValueError("Unsupported partial grid")
            hours = {key: sorted(h for h in leads if h <= through) for key, leads in hours.items()}
            hours = {key: leads for key, leads in hours.items() if leads}
        meta = {"format": FORMAT, "cells": self.cells, "hours": hours, "bounds": BOUNDS}
        if through is not None:
            meta["ready"] = through
        if NATIONAL:
            from .compressed import FORMAT as STORAGE_FORMAT

            meta.update(grid=PROJECTED.DEFINITION, horizon=self.horizon, storage=STORAGE_FORMAT)
        components = {
            file: (self.folder / file).stat().st_size
            for file in ("layers.npz", "velocity.npy", "velocity_gain.npy")
            if (self.folder / file).is_file()
        }
        if ("velocity.npy" in components) != ("velocity_gain.npy" in components):
            raise ValueError("Incomplete pressure-level wind correction")
        meta["profile_components"] = components
        tmp = self.folder / "index.tmp"
        tmp.write_text(json.dumps(meta, separators=(",", ":")))
        tmp.replace(self.folder / "index.json")


def validate(run: str, name: str | None = None, lead: int | None = None, *, horizon: int = HORIZON) -> None:
    if not re.fullmatch(r"[0-9]{10}", run):
        raise ValueError("Invalid initialization")
    datetime.strptime(run, "%Y%m%d%H")
    if name is not None and name not in PARAMETERS:
        raise ValueError("Unknown FART parameter")
    if lead is not None and not 0 <= lead <= horizon <= 84:
        raise ValueError("Invalid forecast hour")


class Reader:
    def __init__(self, root: Path, run: str) -> None:
        validate(run)
        self.folder = root / run
        meta = json.loads((self.folder / "index.json").read_text())
        self.extended = meta.get("grid") == extended_grid.DEFINITION
        self.projected = extended_grid if self.extended else national_grid
        self.national = meta.get("grid") == self.projected.DEFINITION
        if not self.national and ("grid" in meta or NATIONAL):
            raise ValueError("Unknown grid version")
        self.horizon = meta.get("horizon", 48)
        supported = (60, 84) if self.extended else (60,) if self.national else (48,)
        if type(self.horizon) is not int or self.horizon not in supported:
            raise ValueError("Inconsistent forecast period")
        if self.national:
            self.cells = int(self.projected.mask().sum())
            self.bounds = self.projected.BOUNDS
            self.width, self.height = self.projected.WEB_WIDTH, self.projected.WEB_HEIGHT
            self.cell_index, self.centers, self.zone = (
                self.projected.cell_index,
                self.projected.centers,
                self.projected.zone,
            )
        else:
            self.cells = int(mask().sum())
            self.bounds = BOUNDS
            self.width, self.height = WIDTH, HEIGHT
            self.cell_index, self.centers, self.zone = cell_index, centers, zone
        if meta["format"] != FORMAT or meta["cells"] != self.cells or meta["bounds"] != self.bounds:
            raise ValueError("Wrong grid version")
        self.storage = None
        if "storage" in meta:
            from .compressed import FORMAT as STORAGE_FORMAT
            from .compressed import Storage

            if meta["storage"] != STORAGE_FORMAT or not self.national:
                raise ValueError("Unknown numerical storage format")
            self.storage = Storage(self.folder, self.cells, self.horizon)
        self.hours: dict[str, list[int]] = meta["hours"]
        self.ready = meta.get("ready", self.horizon)
        if "ready" in meta and (
            not self.storage or type(self.ready) is not int or not 0 <= self.ready < self.horizon
            or self.hours.get("temp_2m") != list(range(self.ready + 1))
            or any(not leads or max(leads) > self.ready for leads in self.hours.values())
        ):
            raise ValueError("Invalid partial forecast index")
        self.profile_components: dict[str, int] = meta.get("profile_components", {})
        self.run = run

    def _row(self, name: str, h: int, idx: int | None = None) -> np.ndarray:
        row = self.hours[name].index(h)
        if self.storage:
            codes = self.storage.read(name, h) if idx is None else self.storage.series(name, [h], idx)
            return unpack(name, codes)
        n = self.cells if idx is None else 1
        with (self.folder / (name + ".i16")).open("rb") as f:
            f.seek((row * self.cells + (idx or 0)) * TYPE.itemsize)
            codes = np.frombuffer(f.read(n * TYPE.itemsize), dtype=TYPE, count=n)
        return unpack(name, codes)

    def point(self, name: str, h: int, lat: float, lon: float) -> dict | None:
        validate(self.run, name, h, horizon=self.horizon)
        idx = self.cell_index(lat, lon)
        if idx is None:
            return None
        val = float(self._row(name, h, idx)[0])
        if not np.isfinite(val):
            return None
        x, y = self.centers()
        point = {
            "value": round(val, 3),
            "source": "plains",
            "grid_lat": round(float(y[idx]), 5),
            "grid_lon": round(float(x[idx]), 5),
        }
        if name in WINDS and val >= 1.0:
            angle = float(self._row(name + "_dir", h, idx)[0])
            if np.isfinite(angle):
                point["direction_deg"] = round(angle) % 360
        if name == "precip_phase":
            values = phase.lookup(
                self.folder, self.cells, idx, h, len(self.hours[name]), updating=self.ready < self.horizon
            )
            total = round(float(values.sum()), 1)
            point["probability_percent"] = dict(zip(phase.NAMES, values.tolist(), strict=True))
            point["total_percent"] = total
            point["category"] = PHASE_TYPES[int(val)]
            point["text"] = f"{PHASE_TYPES[int(val)]} · {total:g}% precip" if val else f"{total:g}% precip"
        if name in ACCUMULATIONS or name == "precip_total":
            point["period_hours"] = ACCUMULATIONS.get(name, h)
        if name in DAILY or name in ("temp_max_24h", "temp_min_24h", "pop_24h"):
            point["period_hours"] = 24
        if name in ("temp_max_6h", "temp_min_6h", "pop_6h", *SNOW_6H):
            point["period_hours"] = 6
        return point

    def raster(self, name: str, h: int) -> np.ndarray:
        validate(self.run, name, h, horizon=self.horizon)
        if self.national:
            return self.projected.raster(self._row(name, h))
        values = np.full((HEIGHT, WIDTH), np.nan, np.float32)
        values[mask()] = self._row(name, h)
        return values

    def _series(self, name: str, hours: list[int], idx: int) -> np.ndarray:
        if self.storage:
            return unpack(name, self.storage.series(name, hours, idx))
        codes = np.memmap(
            self.folder / (name + ".i16"), dtype=TYPE, mode="r", shape=(len(hours), self.cells)
        )
        return unpack(name, codes[:, idx])

    def series(
        self, names: tuple[str, ...], lat: float, lon: float, *, wind_direction: bool = False
    ) -> dict:
        idx = self.cell_index(lat, lon)
        if idx is None:
            return {}
        out = {}
        for name in names:
            validate(self.run, name)
            hours = self.hours.get(name, [])
            if not hours:
                continue
            values = self._series(name, hours, idx)
            out[name] = [[h, round(float(v), 3) if np.isfinite(v) else None] for h, v in zip(hours, values)]
            if name == "wind_speed" and wind_direction:
                key = name + "_dir"
                if self.hours.get(key) != hours:
                    raise ValueError("Inconsistent wind vectors")
                degrees = self._series(key, hours, idx)
                out["wind_from"] = [
                    [h, round(float(d)) % 360 if speed >= 1 and np.isfinite(d) else None]
                    for h, speed, d in zip(hours, values, degrees, strict=True)
                ]
        return out
