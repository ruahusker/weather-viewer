"""Small city readouts sampled from the same packed grid as the point API."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..city_sites import CITIES, national_cities
from .coverage import NATIONAL
from .grids import cell_index, validate


class CityValues:
    def __init__(self) -> None:
        cities = national_cities() if NATIONAL else CITIES
        points = [(site, cell_index(*site[1:])) for site in cities]
        self.cities = [site for site, index in points if index is not None]
        self.cells = np.array(
            [index for _, index in points if index is not None], np.int64
        )
        self.frames: dict[str, dict] = {}

    def record(self, parameter: str, h: int, values: np.ndarray) -> None:
        self.frames.setdefault(parameter, {})[h] = [
            round(float(value), 3) if np.isfinite(value) else None
            for value in values[self.cells]
        ]

    def write(self, folder: Path, run: str, *, through: int | None = None) -> None:
        from pipeline.config import COLOR_SCALES

        for name, frames in self.frames.items():
            validate(run, name)
            if through is not None:
                frames = {h: row for h, row in frames.items() if h <= through}
                if not frames:
                    continue
            values = {
                "run": run,
                "parameter": name,
                "cities": self.cities,
                "frames": frames,
                "unit": COLOR_SCALES[name]["unit"],
            }
            path = folder / name / "cities.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(values, separators=(",", ":"), allow_nan=False))
            tmp.replace(path)
