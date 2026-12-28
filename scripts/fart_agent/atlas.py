"""Draw the private demonstration directly from the checked numerical grids.

Render a four-hour strip per field, using the viewer's dBZ bounds, local
coastlines, state lines and cities. No basemap service or model image is read.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from pipeline.palettes import reflectivity_table
from pipeline.plains import extended_grid as geo
from scripts.fart_agent import files as f
from scripts.fart_agent import issue

LOG = logging.getLogger(__name__)
STATIC = Path("web/static")
CITIES = (
    "Philadelphia",
    "New York",
    "Boston",
    "Albany",
    "Syracuse",
    "Scranton",
    "Hartford",
)
EDGE = 384
BG = "#0d151f"
INK = "#e8f3ff"
MUTED = "#b8cbdd"
WATER = [
    "#365375",
    "#357aae",
    "#45bfd5",
    "#40ceb4",
    "#88df74",
    "#ecdb51",
    "#ee903c",
    "#d7455d",
    "#bd62dd",
]
SNOW = [
    "#3e5a83",
    "#497fd3",
    "#77b4eb",
    "#b7eaff",
    "#d1b3fc",
    "#ae68f5",
    "#862dcc",
    "#e54eaf",
    "#ffb6dd",
]
TEMP = [
    "#59488b",
    "#2f5ea9",
    "#4599e5",
    "#85c9f2",
    "#d1e7f3",
    "#56c7bd",
    "#4ea667",
    "#99c053",
    "#edcc4f",
    "#fb8f38",
    "#d04c4b",
]
PCT = ["#27384c", "#46617e", "#5c85ac", "#6ca789", "#93d7a6", "#ddefa2"]
PRODUCTS = {
    "reflectivity": "Composite reflectivity",
    "refl_1km": "1 km reflectivity",
    "precip_mm": "Hourly precipitation",
    "total_mm": "Total precipitation",
    "snow_water_mm": "Hourly snow water",
    "snow10_mm": "10 to 1 snowfall",
    "kuchera_mm": "Kuchera snowfall",
    "temp_c": "2 m temperature",
    "dew_c": "2 m dew point",
    "wet_c": "2 m wet bulb",
    "coverage": "Initial radar support",
}


def palette(key: str) -> tuple:
    if key not in PRODUCTS:
        raise ValueError("Unknown field")
    if key in ("reflectivity", "refl_1km"):
        levels, colors = reflectivity_table(2)
        return levels[: len(colors)], colors, 1.0, 0.0, "dBZ"
    if key.endswith("_c"):
        return [0, 10, 20, 25, 30, 32, 35, 40, 45, 50, 55], TEMP, 1.8, 32.0, "°F"
    if key == "coverage":
        return [0, 20, 40, 60, 80, 99], PCT, 100.0, 0.0, "%"
    if key in ("snow10_mm", "kuchera_mm"):
        return [0.1, 0.25, 0.5, 1, 2, 3, 4, 6, 8], SNOW, 1 / 25.4, 0.0, "in"
    return [0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1], WATER, 1 / 25.4, 0.0, "in"


@lru_cache(maxsize=20)
def font(size: int, weight: int = 600) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(STATIC / f"fonts/inter-{weight}.ttf"), size)


def pixel(lon: np.ndarray, lat: np.ndarray) -> tuple:
    x, y = geo.transform().transform(lon, lat)
    return (x - geo.LEFT) / geo.SPACING - f.window(f.N)[1].start, (
        geo.TOP - y
    ) / geo.SPACING - f.window(f.N)[0].start


@lru_cache(maxsize=1)
def outlines() -> tuple:
    layers = []
    for key in ("states", "coastline"):
        paths = []
        for item in json.loads((STATIC / f"boundaries_{key}.json").read_bytes())[
            "features"
        ]:
            shape = item["geometry"]
            coords = shape["coordinates"]
            for line in (coords,) if shape["type"] == "LineString" else coords:
                remove = np.asarray(line, dtype="d")
                if remove.ndim != 2 or remove.shape[1] != 2:
                    raise ValueError("Unexpected boundary data")
                lon, lat = remove.T
                if (
                    lon.min() > -65
                    or lon.max() < -82
                    or lat.min() > 48
                    or lat.max() < 34
                ):
                    continue
                x, y = pixel(lon, lat)
                if not ((x >= -2) & (x <= f.N + 2) & (y >= -2) & (y <= f.N + 2)).any():
                    continue
                paths.append(np.stack((x, y), axis=1))
        layers.append(paths)
    towns = {}
    for label, lat, lon in json.loads(
        Path("pipeline/plains/reference-cities.json").read_bytes()
    ):
        if label in CITIES:
            towns[label] = pixel(float(lon), float(lat))
    if set(towns) != set(CITIES):
        raise ValueError("Missing selected city")
    return layers, towns


@lru_cache(maxsize=5)
def overlay(side: int) -> Image.Image:
    layers, towns = outlines()
    scale = 2 * side / f.N
    pic = Image.new("RGBA", (side * 2, side * 2))
    d = ImageDraw.Draw(pic)
    for i, paths in enumerate(layers):
        for pts in paths:
            path = list(map(tuple, (pts * scale).round().astype(int)))
            d.line(path, fill=(4, 13, 24, 200), width=4 + i)
            d.line(path, fill=(226, 237, 255, 170), width=1 + i)
    for label, (x, y) in towns.items():
        u, v = round(scale * x), round(scale * y)
        pt = font(max(17, round(side * 0.059)), 700)
        left = u + d.textlength(label, font=pt) + 18 >= 2 * side
        d.ellipse((u - 6, v - 6, u + 6, v + 6), fill="white", outline=BG, width=3)
        d.text(
            (u + (-11 if left else 11), v),
            label,
            font=pt,
            anchor="rm" if left else "lm",
            fill="white",
            stroke_width=3,
            stroke_fill=BG,
        )
    return pic.resize((side, side), Image.Resampling.LANCZOS)


def indices(key: str, z: np.ndarray) -> np.ndarray:
    levels, _, factor, offset, _ = palette(key)
    # Compare in the native units and precision. Multiplying 25.4 mm by
    # the reciprocal of 25.4 can land one float below the one-inch edge.
    edges = (np.asarray(levels, dtype="d") - offset) / factor
    if z.dtype.kind == "f":
        edges = edges.astype(z.dtype)
    return np.where(np.isfinite(z), np.searchsorted(edges, z, side="right"), -1)


def tile(key: str, z: np.ndarray, side: int = EDGE) -> Image.Image:
    if z.shape != (f.N, f.N) or np.isinf(z).any():
        raise ValueError("Unknown map extent")
    colors = palette(key)[1]
    lookup = np.asarray(
        [ImageColor.getrgb(c) for c in ["#101b28", *colors, "#45505b"]], dtype="u1"
    )
    rgb = lookup[indices(key, z)]
    pic = Image.fromarray(rgb).resize((side, side), Image.Resampling.NEAREST)
    pic.paste(overlay(side), mask=overlay(side))
    return pic


def legend(d: ImageDraw.ImageDraw, key: str, x: int, y: int, width: int) -> None:
    levels, colors, _, _, unit = palette(key)
    if len(levels) != len(colors):
        raise ValueError("Legend and palette disagree")
    steps = np.linspace(x, x + width, len(colors) + 1).round().astype(int)
    for j, color in enumerate(colors):
        left, right = int(steps[j]), int(steps[j + 1])
        d.rectangle((left, y, right - 1, y + 10), fill=color)
        if width / len(colors) > 39 or j % 2 == 0:
            d.text((left, y + 15), f"{levels[j]:g}", font=font(13), fill=INK)
    d.text((x + width + 15, y + 2), unit, font=font(15), fill=INK)


def strip(
    stamp: str,
    label: str,
    key: str,
    panels: np.ndarray,
    subtitles: list[str] | None = None,
) -> Image.Image:
    width = 4 * EDGE + 5 * 14
    pic = Image.new("RGB", (width, EDGE + 164), BG)
    d = ImageDraw.Draw(pic)
    d.text((15, 11), PRODUCTS[key], fill=INK, font=font(24, 700))
    d.text((width - 15, 15), label, fill="#89d6e5", font=font(17), anchor="rt")
    init = f.initial(stamp)
    for j, h in enumerate(f.HOURS):
        x = 14 + (EDGE + 14) * j
        title = (
            f"F{h:02d}    {(init + timedelta(hours=h)):%H} UTC"
            if subtitles is None
            else subtitles[j]
        )
        d.text((x, 49), title, fill=MUTED, font=font(16, 600))
        pic.paste(tile(key, panels[j]), (x, 78))
    legend(d, key, 15, EDGE + 92, width - 83)
    d.text(
        (15, EDGE + 135),
        "Private experiment    ·    3 km    ·    Northeast US    ·    "
        + init.strftime("%d %B %Y, %H UTC"),
        font=font(14, 500),
        fill=MUTED,
    )
    return pic


def read(home: Path, stamp: str, sealed: str) -> dict:
    proof = f.check(home / f"sealed-{stamp}.json", sealed)
    if proof["issue"] != stamp:
        raise ValueError("Different case")
    return issue.verify(
        home,
        stamp,
        proof["forecast"],
        proof["plan"],
        proof["sensors"],
        proof["choices"],
    )


def save(pic: Image.Image, path: Path) -> str:
    tmp = path.with_suffix(".part")
    if tmp.is_symlink() or path.is_symlink():
        raise ValueError("Linked output")
    pic.save(tmp, "PNG", compress_level=3)
    with Image.open(tmp) as rendered:
        if not np.array_equal(np.asarray(rendered), np.asarray(pic)):
            raise ValueError("Altered map colors")
    if path.exists() and f.hash_file(path) != f.hash_file(tmp):
        raise ValueError("Changed map file")
    tmp.replace(path)
    return f.hash_file(path)


def draw(home: Path, stamp: str, sealed: str) -> str:
    started = time.monotonic()
    arms = read(home, stamp, sealed)
    folder = home / stamp / "graphics"
    folder.mkdir(exist_ok=True)
    record = {}
    for name, fields in arms.items():
        label = "Agent decisions + physics" if name == "agent" else "Physics alone"
        if stamp == f.DRESS:
            label = "Rehearsal    ·    " + label
        for key in PRODUCTS:
            img = strip(stamp, label, key, fields[key])
            path = folder / f"{name}-{key}.png"
            record[path.name] = save(img, path)
    LOG.info("Validated %d maps in %.2f s", len(record) * 4, time.monotonic() - started)
    return f.record(
        folder / "rendered.json",
        {"forecast": sealed, "files": record, "source": f.hash_file(Path(__file__))},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("stamp")
    p.add_argument("sealed")
    LOG.info("Maps %s", draw(**vars(p.parse_args())))
