"""Render the native forecast grid using WX Viewer palettes and vector formats."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

from pipeline import map_symbols
from pipeline.raster import write_frame
from pipeline.renderer import OverlayRenderer

from .cities import CityValues
from .coverage import NATIONAL
from .domain import BOUNDS, HEIGHT, PROJECTED, WIDTH, footprint, mask, mercator
from .grids import Writer
from .pressure_display import FIELDS, PressureDisplay, marker
from .products import (
    COMPARISONS,
    RADAR_PRODUCTS,
    SHADED,
    SURFACE_WINDS,
    WINTER,
    Hour,
    palette,
)

REFLECTIVITY = frozenset(("reflectivity", "refl_1km", "base_echo"))
# Match the largest radar history window in storm_features.history (75 km).
RADAR_CONTEXT = 25


def _smoothstep(x: np.ndarray) -> np.ndarray:
    t = x.clip(0, 1)
    return t * t * (3 - 2 * t)


def echo_opacity(
    name: str, values: np.ndarray, lead: int, composite: np.ndarray | None
) -> np.ndarray:
    """Feather the outside of the combined scan coverage, never the dBZ grid."""
    area = mask()
    measured = np.isfinite(values)
    echoes = measured & (values >= 5)
    opacity = np.zeros(values.shape, np.float32)
    if not echoes.any():
        return opacity
    if lead and measured.all():
        # A full-domain simulation already accounts for observation support
        # in the forecast itself. No gate-based opacity belongs on that field.
        if name == "reflectivity" and 13 <= lead <= 60:
            # Keep 5 dBZ visible without replacing a gradual forecast edge
            # with a solid cyan outline at the viewer's lowest colour bin.
            opacity[echoes] = 0.18 + 0.82 * _smoothstep((values[echoes] - 5) / 9)
            return opacity
        return echoes.astype(np.float32)

    # Include clear-air samples so isolated storms within a well-sampled
    # area and echoes crossing the overlap between sites stay sharp.
    support = np.zeros(area.shape, np.float32)
    support[area] = measured
    fraction = ndi.uniform_filter(support, RADAR_CONTEXT, mode="constant")[area]
    if name == "base_echo" and lead > 0 and composite is not None:
        # The base sweep extends beyond the volume mosaic. At its outer edge
        # a truncated radar history can draw a band along the last gates.
        # Require a sampled column or an essentially complete history window.
        support[area] = measured & (np.isfinite(composite) | (fraction >= 0.99))
        fraction = ndi.uniform_filter(support, RADAR_CONTEXT, mode="constant")[area]

    coverage = fraction[echoes]
    dbz = values[echoes]
    if lead == 0:
        # Always show measured echoes. Strong observed returns stay opaque.
        fade = _smoothstep((coverage - 0.48) / 0.42)
        minimum = 0.16 + 0.84 * _smoothstep((dbz - 5) / 30)
    else:
        # Fade weak estimates first. A bright arc confined to the last gates
        # can be a coverage artifact too. Protect a core if it extends into
        # better coverage within the 11-cell (33 km) radar history window.
        strong = _smoothstep((dbz - 17) / 18)
        fade = _smoothstep((coverage - 0.57) / (0.41 - 0.25 * strong))
        support[area] = measured & (values >= 35) & (fraction >= 0.68)
        core = ndi.maximum_filter(support, 11, mode="constant")[area][echoes]
        confidence = np.maximum(core, _smoothstep((coverage - 0.52) / 0.16))
        # Keep even an isolated 45+ dBZ estimate visible at low opacity.
        minimum = _smoothstep((dbz - 32) / 13) * np.maximum(
            confidence, 0.10 * _smoothstep((dbz - 40) / 5)
        )
    opacity[echoes] = minimum + (1 - minimum) * fade
    return opacity


INTERVALS = {
    "mslp": 2,
    "gh_925mb": 15,
    "gh_850mb": 30,
    "gh_700mb": 30,
    "gh_500mb": 60,
    "gh_400mb": 60,
    "gh_300mb": 60,
    "gh_250mb": 60,
    "gh_200mb": 60,
}
SCALE = 2 if NATIONAL else 3
if NATIONAL:
    HEIGHT, WIDTH = PROJECTED.WEB_HEIGHT, PROJECTED.WEB_WIDTH


def array(values: np.ndarray) -> np.ndarray:
    if NATIONAL:
        return PROJECTED.raster(values)
    field = np.full((HEIGHT, WIDTH), np.nan, np.float32)
    field[mask()] = values
    return field


def coords(points: np.ndarray) -> np.ndarray:
    x, y = points.T
    n, s = (mercator(BOUNDS[k]) for k in ("north", "south"))
    lat = np.degrees(np.arctan(np.sinh(n + (s - n) * y / HEIGHT)))
    lon = BOUNDS["west"] + (BOUNDS["east"] - BOUNDS["west"]) * x / WIDTH
    return np.column_stack((lon, lat))


class Contours(map_symbols.ContourLayer):
    """Contour geometry clipped to the observation model's footprint."""

    def geojson(self) -> dict:
        """Intersect simplified centerlines with the run's forecast boundary."""
        features = []
        for level, major, points in self.lines:
            geo = shapely.LineString(coords(points))
            if not shapely.covers(footprint(), geo):
                geo = shapely.intersection(geo, footprint())
            for line in shapely.get_parts(geo):
                if line.geom_type != "LineString" or line.length < 0.001:
                    continue
                features.append(
                    {
                        "type": "Feature",
                        "properties": {
                            "kind": "isobar",
                            "value": level,
                            "major": major,
                            "opacity": 0.94 if major else 0.72,
                        },
                        "geometry": {
                            "type": "LineString",
                            "coordinates": np.round(line.coords, 7).tolist(),
                        },
                    }
                )
        for value, x, y, rotation in self.labels:
            features.append(
                {
                    "type": "Feature",
                    "properties": {"kind": "label", "value": value, "rotation": rotation},
                    "geometry": {
                        "type": "Point",
                        "coordinates": coords(np.array([[x, y]]))[0].round(6).tolist(),
                    },
                }
            )
        return {"type": "FeatureCollection", "features": features}

    def image(self, valid: np.ndarray) -> Image.Image:
        """High-resolution raster for legacy clients and map export."""
        layer = Image.new("RGBA", (WIDTH * SCALE, HEIGHT * SCALE))
        draw = ImageDraw.Draw(layer)
        for _, major, points in self.lines:
            seq = (points * SCALE).round().astype(int).ravel().tolist()
            draw.line(seq, fill=(10, 21, 35, 200), width=4 if major else 3)
            draw.line(seq, fill=(236, 245, 254, 245), width=2 if major else 1)
        for value, x, y, _ in self.labels:
            draw.text(
                (x * SCALE, y * SCALE),
                str(value),
                fill="#f7fbff",
                font=font(),
                stroke_width=3,
                stroke_fill="#101a2c",
                anchor="mm",
            )
        layer.putalpha(
            Image.fromarray(
                np.where(valid.repeat(SCALE, 0).repeat(SCALE, 1), np.asarray(layer.getchannel("A")), 0)
            )
        )
        return layer


@lru_cache(maxsize=1)
def font() -> ImageFont.FreeTypeFont:
    from matplotlib.font_manager import FontProperties, findfont

    path = findfont(FontProperties(family="DejaVu Sans", weight="bold"))
    return ImageFont.truetype(path, size=6 * SCALE)


def isolines(name: str, field: np.ndarray) -> Contours:
    """Smooth only neighboring valid cells and label separated, in-domain segments."""
    valid = np.isfinite(field)
    sigma = 3.5 if name == "mslp" else 2.0
    smoothed = ndi.gaussian_filter(np.nan_to_num(field), sigma) / ndi.gaussian_filter(
        valid.astype(np.float32), sigma
    ).clip(0.005)
    values = np.where(valid, smoothed, np.nan)
    interval = INTERVALS[name]
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    levels = np.arange(math.ceil(low / interval) * interval, high, interval)
    if not len(levels):
        levels = [round(0.5 * (low + high))]
    layer = map_symbols.trace(values, levels, (WIDTH, HEIGHT), pressure=name == "mslp")
    return Contours(layer.lines, layer.labels)


def shaded_svg(path: Path, heights: Contours | None) -> list[str]:
    """Embed the exact shaded frame with its pressure surface."""
    layers = [heights] if heights is not None else []
    return map_symbols.shaded_svg(path.read_bytes(), (WIDTH, HEIGHT), layers, SCALE if NATIONAL else 4)


def wind_svg(
    path: Path, speed: np.ndarray, angles: np.ndarray, mph: bool, heights: Contours | None
) -> None:
    """Embed screen-independent wind barbs, leaving the height labels legible."""
    svg = shaded_svg(path, heights)
    field = array(speed / (1.150779448 if mph else 1.0))
    wind = array(angles)
    svg.append(
        map_symbols.wind_symbols(
            (WIDTH, HEIGHT),
            np.isfinite(field),
            [heights] if heights is not None else [],
            polar=(field, wind),
        )
    )
    svg.append("</svg>")
    path.with_suffix(".wind.svg").write_text("".join(svg))


class Maps:
    """Stage all map files and numeric fields for one cycle."""

    def __init__(self, folder: Path, writer: Writer) -> None:
        self.folder, self.writer = folder, writer
        self.style = OverlayRenderer()
        self.cities = CityValues()

    def fill(
        self, name: str, values: np.ndarray, phase: np.ndarray | None = None,
        *, reflectivity: np.ndarray | None = None, lead: int = 0,
    ) -> Image.Image:
        # Apply the viewer's quiet-weather thresholds only to the displayed
        # shading. Clicks and downloads retain the underlying numeric values.
        gaps = None
        opacity = None
        if name in REFLECTIVITY:
            opacity = echo_opacity(name, values, lead, reflectivity)
        elif name in RADAR_PRODUCTS:
            if name == "precip_type" and reflectivity is not None:
                gaps = ~np.isfinite(reflectivity) | ((reflectivity >= 5) & ~np.isfinite(values))
            else:
                gaps = ~np.isfinite(values)
        if name.startswith(("kuchera_", "snow_10to1_")):
            values = np.where(values >= 0.1, values, np.nan)
        elif name in COMPARISONS or name in WINTER or name in RADAR_PRODUCTS or name in ("efhl", "weasd"):
            values = self.style._prepare_scalar_data(name, values)
        colorscale, norm = self.style._make_cmap_norm(palette(name))
        colors = colorscale(norm(np.ma.masked_invalid(values)), bytes=True)
        colors[~np.isfinite(values)] = 0
        if opacity is not None:
            colors[:, 3] = np.rint(colors[:, 3] * opacity).astype(np.uint8)
            colors[colors[:, 3] == 0] = 0
        elif gaps is not None:
            # Light diagonal hatching distinguishes a gap in radar coverage
            # from a sampled column with no displayable weather.
            y, x = np.nonzero(mask())
            colors[gaps & ((x + y) % 13 == 0)] = (148, 158, 172, 52)
        if name == "echo_p90":
            colors[values < 5] = 0
        if name in ("cin", "mlcin", "mucin"):
            colors[values > -10] = 0
        if name == "precip_phase" and phase is not None:
            # Stronger colors indicate a higher chance of a precipitation report.
            colors[:, 3] = np.clip(96 + 0.23 * phase.sum(1), 0, 255).astype(np.uint8)
            colors[values == 0] = 0
        if NATIONAL:
            # One indexed lookup, without interpolation of categorical colors.
            table = PROJECTED.display()
            rgba = np.r_[colors, np.zeros((1, 4), np.uint8)].view(np.uint32).ravel()[table]
            return Image.fromarray(rgba.view(np.uint8).reshape(HEIGHT, WIDTH, 4))
        rgba = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
        rgba[mask()] = colors
        return Image.fromarray(rgba)

    def render(self, h: int, hour: Hour, display: PressureDisplay | None = None) -> None:
        paths, contours = {}, {}
        for key, values in hour.fields.items():
            path = self.folder / key / f"f{h:02d}.webp"
            path.parent.mkdir(exist_ok=True, parents=True)
            paths[key] = path
            v = self.writer.add(key, h, values)
            if not np.isfinite(v).any() and key not in ("heat_index", "wind_chill", "frozen_pct", "precip_type"):
                raise ValueError(f"Empty frame {key} F{h:02d}")
            self.cities.record(key, h, v)
            if display is not None and key in FIELDS:
                v = display.fill(key, v)
                self.cities.estimates(key, h, v)
            if key in INTERVALS:
                full = array(v)
                contours[key] = isolines(key, full)
                payload = contours[key].geojson()
                path.with_suffix(".contours.json").write_text(
                    json.dumps(payload, separators=(",", ":"), allow_nan=False)
                )
                image = contours[key].image(np.isfinite(full))
            else:
                if key == "precip_phase":
                    if hour.phase is None:
                        raise ValueError("Missing precipitation probabilities")
                    self.writer.add_phase(h, hour.phase, v)
                image = self.fill(
                    key, v, hour.phase, reflectivity=hour.fields.get("reflectivity"), lead=h
                )
            # Feathering exceeds the indexed color budget. Method 1 compresses
            # these sparse RGBA maps without rounding colors or transparency.
            write_frame(image, path, webp_method=1 if key in REFLECTIVITY else 0)
        for key in SHADED.intersection(paths):
            path = paths[key]
            levels = contours["gh_" + key.split("_", 1)[1]]
            path.with_suffix(".level.svg").write_text("".join(shaded_svg(path, levels)) + "</svg>")
        for key, angles in hour.directions.items():
            d = self.writer.add(key + "_dir", h, angles)
            levels = contours.get(key.replace("wind_", "gh_"))
            speed = hour.fields[key]
            if display is not None and key in FIELDS:
                d = display.fill(key + "_dir", d)
                speed = display.fill(key, speed)
            wind_svg(paths[key], speed, d, key in SURFACE_WINDS, levels)
        if display is not None:
            marker(self.writer.folder, h).touch()
