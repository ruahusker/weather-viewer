"""Shared vector drawing for WX Viewer. Inputs are the calling model's own display grids."""

from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field
from functools import lru_cache
from html import escape

import contourpy
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import LineString

# Preserve the size and spacing of the national observation model's symbols
# in geographic space, even when two models have different image sizes.
UNITS_PER_DEGREE = 2048 / 58.5
LABEL_WIDTH = 30
LABEL_HEIGHT = 15
BARB_STEP = 20
BARB_MARGIN = 10
Label = tuple[float, float, float, float]
Line = tuple[float, bool, np.ndarray]


@dataclass
class ContourLayer:
    lines: list[Line] = field(default_factory=list)
    labels: list[Label] = field(default_factory=list)
    color: str = "#fbfdff"
    dashed: bool = False
    text: dict[float, str] = field(default_factory=dict)


def canvas(bounds: tuple[float, float, float, float]) -> tuple[int, int]:
    """Size of the coordinate system, independent of the sampled field."""
    south, north, west, east = bounds
    delta = math.asinh(math.tan(math.radians(north))) - math.asinh(math.tan(math.radians(south)))
    width = max(1, round((east - west) * UNITS_PER_DEGREE))
    return width, max(1, round(math.degrees(delta) * UNITS_PER_DEGREE))


def trace(
    values: np.ndarray,
    levels: list[float] | np.ndarray,
    size: tuple[int, int],
    *,
    pressure: bool = False,
    occupied: tuple[Label, ...] = (),
    label_levels: set[float] | None = None,
) -> ContourLayer:
    """Simplify in display units and keep labels away from data edges and each other."""
    width, height = size
    rows, cols = values.shape
    result = ContourLayer()
    if rows < 2 or cols < 2 or not len(levels):
        return result
    sx, sy = width / cols, height / rows
    gen = contourpy.contour_generator(
        x=(np.arange(cols) + 0.5) * sx, y=(np.arange(rows) + 0.5) * sy, z=values
    )
    valid = np.isfinite(values)
    safe = (
        None
        if valid.all()
        else ndi.minimum_filter(
            valid.astype(np.uint8), size=(2 * round(5 / sy) + 1, 2 * round(11 / sx) + 1)
        )
    )
    # Index the exclusion rectangles instead of walking every previously placed label.
    blocked = np.zeros((height, width), dtype=bool)

    def reserve(x: float, y: float) -> None:
        left, top = math.floor(x - LABEL_WIDTH) + 1, math.floor(y - LABEL_HEIGHT) + 1
        blocked[max(top, 0) : math.ceil(y + LABEL_HEIGHT), max(left, 0) : math.ceil(x + LABEL_WIDTH)] = True

    for _, x, y, _ in occupied:
        reserve(x, y)
    for number in levels:
        level = int(number) if float(number).is_integer() else float(number)
        major = not pressure or level % 4 == 0
        for line in gen.lines(level):
            if len(line) < 3:
                continue
            points = np.asarray(LineString(line).simplify(0.12, preserve_topology=False).coords)
            if len(points) < 2:
                continue
            result.lines.append((level, major, points))
            if (label_levels is not None and level not in label_levels) or (not major and len(levels) > 7):
                continue
            distance = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
            if distance[-1] < 36:
                continue
            count = max(1, round(distance[-1] / 135))
            for mark in (np.arange(count) + 0.5) * distance[-1] / count:
                for offset in (0, 11, -11, 22, -22):
                    i = int(distance.searchsorted(mark + offset))
                    if i < 3 or i + 3 >= len(line):
                        continue
                    x, y = line[i]
                    if not (11 <= x < width - 11 and 5 <= y < height - 5) or blocked[int(y), int(x)]:
                        continue
                    if safe is not None and not safe[int(y / sy), int(x / sx)]:
                        continue
                    dx, dy = line[i + 3] - line[i - 3]
                    angle = (math.degrees(math.atan2(dy, dx)) + 90) % 180 - 90
                    result.labels.append((level, float(x), float(y), round(angle, 1)))
                    reserve(x, y)
                    break
    return result


@lru_cache(maxsize=100)
def barb(knots: int) -> str:
    """Standard 50/10/5-knot flags, feathers and half-feathers."""
    if knots < 5:
        return '<circle r="1.05" fill="none"/>'
    flags, rest = divmod(knots, 50)
    feathers, half = divmod(rest, 10)
    pieces = ['<path d="M0,5.5V-5.5" fill="none"/>']
    offset = -5.5
    for _ in range(flags):
        pieces.append(f'<path d="M0,{offset:.1f}l3.6,-1.6 -3.6,3.8Z"/>')
        offset += 2.55
    for _ in range(feathers):
        pieces.append(f'<path d="M0,{offset:.1f}l3.6,-1.6" fill="none"/>')
        offset += 1.28
    if half:
        if not feathers and not flags:
            offset += 1.25
        pieces.append(f'<path d="M0,{offset:.1f}l1.8,-.8" fill="none"/>')
    return "".join(pieces)


def shaded_svg(
    fill: bytes, size: tuple[int, int], layers: list[ContourLayer], scale: int = 2, *, clip: bool = True
) -> list[str]:
    """Keep the lossless field embedded and all its strokes and labels scalable."""
    width, height = size
    encoded = base64.b64encode(fill).decode("ascii")
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'viewBox="0 0 {width} {height}" width="{scale * width}" height="{scale * height}" '
            f'preserveAspectRatio="none">'
        ),
        (
            f'<image id="grid" xlink:href="data:image/webp;base64,{encoded}" width="{width}" height="{height}" '
            'preserveAspectRatio="none"/>'
        ),
    ]
    if not layers:
        return svg
    if clip:
        svg.append(
            '<defs><mask id="area" style="mask-type:alpha"><use xlink:href="#grid"/></mask></defs>'
            '<g mask="url(#area)">'
        )
    else:
        svg.append("<g>")
    for i, layer in enumerate(layers):
        dash = ' stroke-dasharray="3.5 2.6"' if layer.dashed else ""
        svg.append(f'<defs><g id="lines{i}" fill="none" stroke-linejoin="round"{dash}>')
        for _, _, line in layer.lines:
            coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in line)
            svg.append(f'<polyline points="{coords}"/>')
        svg.append(
            f'</g></defs><use xlink:href="#lines{i}" stroke="#091524" stroke-width="1.15" opacity=".72"/>'
            f'<use xlink:href="#lines{i}" stroke="{escape(layer.color)}" stroke-width=".57" opacity=".94"/>'
        )
    svg.append(
        '<g fill="#fff" stroke="#0c1726" stroke-linejoin="round" stroke-width="1.5" '
        'paint-order="stroke fill" font-family="sans-serif" font-weight="bold" font-size="5.25" '
        'text-anchor="middle">'
    )
    for layer in layers:
        for value, x, y, _ in layer.labels:
            text = escape(layer.text.get(value, str(value)))
            svg.append(f'<text x="{x:.1f}" y="{y + 1.85:.1f}">{text}</text>')
    svg.append("</g></g>")
    return svg


def wind_symbols(
    size: tuple[int, int],
    valid: np.ndarray,
    layers: list[ContourLayer],
    *,
    components: tuple[np.ndarray, np.ndarray] | None = None,
    polar: tuple[np.ndarray, np.ndarray] | None = None,
) -> str:
    """Draw true meteorological wind in knots. Sample only at visible barb positions."""
    width, height = size
    rows, cols = valid.shape
    ys = np.arange(12, height - BARB_MARGIN, BARB_STEP) + 0.5
    xs = np.arange(14, width - BARB_MARGIN, BARB_STEP) + 0.5
    col = (xs * (cols / width)).astype(int)
    row = (ys * (rows / height)).astype(int)
    ix = np.ix_(row, col)
    if valid.all():
        ok = np.ones((len(row), len(col)), dtype=bool)
    else:
        window = (2 * round(BARB_MARGIN * rows / height) + 1, 2 * round(BARB_MARGIN * cols / width) + 1)
        ok = ndi.minimum_filter(valid.astype(np.uint8), size=window)[ix].astype(bool)
    for layer in layers:
        for _, x, y, _ in layer.labels:
            i, j = ys.searchsorted([y - 11, y + 11])
            a, b = xs.searchsorted([x - 16, x + 16])
            ok[i:j, a:b] = False
    if components is not None:
        u, v = components[0][ix], components[1][ix]
        speed = np.hypot(u, v)
        angle = np.degrees(np.arctan2(-u, -v)) % 360
        ok &= np.isfinite(u) & np.isfinite(v)
    elif polar is not None:
        speed, angle = polar[0][ix], polar[1][ix]
        ok &= np.isfinite(angle) | (speed < 2.5)
    else:
        raise ValueError("Wind direction or components required")
    shapes, used = [], set()
    for i, j in zip(*np.nonzero(ok & np.isfinite(speed) & (speed >= 0) & (speed < 500))):
        knots = 5 * round(float(speed[i, j]) / 5)
        rotation = round(float(angle[i, j])) if np.isfinite(angle[i, j]) else 0
        used.add(knots)
        shapes.append(
            f'<use xlink:href="#k{knots}" transform="translate({xs[j]} {ys[i]}) rotate({rotation})"/>'
        )
    svg = ["<defs>"]
    svg.extend(f'<g id="k{k}">{barb(k)}</g>' for k in sorted(used))
    svg.append('<g id="barbs" stroke-linecap="round" stroke-linejoin="round">')
    svg.extend(shapes)
    svg.append('</g></defs><use xlink:href="#barbs" stroke="#0c1726" fill="#0c1726" stroke-width="1.15"/>')
    svg.append('<use xlink:href="#barbs" stroke="#fafcff" fill="#fafcff" stroke-width=".54"/>')
    return "".join(svg)


def geographic(layer: ContourLayer, bounds: tuple[float, float, float, float]) -> list[dict]:
    """Export display points to the geographic contour layer used on both map clients."""
    south, north, west, east = bounds
    width, height = canvas(bounds)
    n, s = (math.asinh(math.tan(math.radians(lat))) for lat in (north, south))

    def coordinates(points: np.ndarray) -> list:
        x, y = points.T
        lon = west + x * ((east - west) / width)
        lat = np.degrees(np.arctan(np.sinh(n + y * ((s - n) / height))))
        return np.column_stack((lon, lat)).round(7).tolist()

    features = [
        {
            "type": "Feature",
            "properties": {
                "kind": "isobar",
                "value": value,
                "major": major,
                "opacity": 0.94 if major else 0.72,
            },
            "geometry": {"type": "LineString", "coordinates": coordinates(points)},
        }
        for value, major, points in layer.lines
    ]
    for value, x, y, rotation in layer.labels:
        features.append(
            {
                "type": "Feature",
                "properties": {"kind": "label", "value": value, "rotation": rotation},
                "geometry": {"type": "Point", "coordinates": coordinates(np.array([[x, y]]))[0]},
            }
        )
    return features
