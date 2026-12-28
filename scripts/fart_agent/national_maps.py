"""Private 3 km national maps from numerical fields, without external basemaps.

One map color per native cell. The gallery panels use nearest-neighbor
previews and never contribute measurements to the independent scorer.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from pipeline.plains import extended_grid as geo
from scripts.fart_agent import atlas as a
from scripts.fart_agent import files as f
from scripts.fart_agent import national_packet as n

LOG = logging.getLogger(__name__)
MISSING = "#49596a"
OUTSIDE = "#09121b"
BACKGROUND = "#102031"
ACCENT = "#8ddfd4"
TOWNS = (
    "Seattle",
    "San Francisco",
    "Los Angeles",
    "Boise",
    "Phoenix",
    "Helena",
    "Denver",
    "Albuquerque",
    "Bismarck",
    "Omaha",
    "Dallas",
    "Houston",
    "Minneapolis",
    "Chicago",
    "St. Louis",
    "New Orleans",
    "Buffalo",
    "Boston",
    "New York",
    "Washington",
    "Atlanta",
    "Miami",
)
SIZES = {1: (geo.WIDTH, geo.HEIGHT), 2: (903, 539)}
ARMS = {"physics": "Physics alone", "agent": "Agent decisions + physics"}


def project(lon: np.ndarray, lat: np.ndarray) -> tuple:
    """Continuous pixel edge coordinates, with the top-left corner at 0,0."""
    x, y = geo.transform().transform(lon, lat)
    return (x - geo.LEFT) / geo.SPACING, (geo.TOP - y) / geo.SPACING


@lru_cache(maxsize=1)
def outlines() -> tuple:
    shapes = []
    for key in ("states", "countries", "lakes", "coastline"):
        layer = []
        for item in json.loads((a.STATIC / f"boundaries_{key}.json").read_bytes())[
            "features"
        ]:
            geometry = item["geometry"]
            coords = geometry["coordinates"]
            for line in (coords,) if geometry["type"] == "LineString" else coords:
                arr = np.asarray(line, dtype="d")
                if arr.ndim != 2 or arr.shape[-1] != 2:
                    raise ValueError("Unexpected vector geometry")
                lon, lat = arr.T
                if (
                    lon.min() > -49
                    or lon.max() < -150
                    or lat.min() > 65
                    or lat.max() < 12
                ):
                    continue
                x, y = project(lon, lat)
                if (
                    x.max() < 0
                    or x.min() > geo.WIDTH
                    or y.max() < 0
                    or y.min() > geo.HEIGHT
                ):
                    continue
                # Exclude lines that wrap halfway across the plane.
                segments = np.split(
                    np.stack([x, y], axis=1),
                    np.flatnonzero(np.abs(np.diff(lon)) > 180) + 1,
                )
                layer.extend(s for s in segments if len(s) > 1)
        shapes.append(layer)
    towns = {}
    for name, lat, lon in json.loads(
        Path("pipeline/plains/reference-cities.json").read_bytes()
    ):
        if name in TOWNS:
            towns[name] = project(lon, lat)
    if set(towns) != set(TOWNS):
        raise ValueError("Incomplete city set")
    return shapes, towns


@lru_cache(maxsize=2)
def overlay(factor: int = 2) -> Image.Image:
    width, height = SIZES[factor]
    sx = 2 * width / geo.WIDTH
    sy = 2 * height / geo.HEIGHT
    shapes, towns = outlines()
    art = Image.new("RGBA", (2 * width, 2 * height))
    draw = ImageDraw.Draw(art)
    for idx, layer in enumerate(shapes):
        main = idx != 0
        for points in layer:
            chain = list(map(tuple, (points * [sx, sy]).round().astype(int)))
            draw.line(chain, fill=(3, 10, 22, 174), width=5 if main else 4)
            draw.line(
                chain,
                fill=(212, 228, 245, 185 if main else 137),
                width=2 if main else 1,
            )
    occupied = []
    for name in TOWNS:
        x, y = towns[name]
        u, v = round(x * sx), round(y * sy)
        font = a.font(24 if factor == 2 else 31, 600)
        offsets = ((11, 0, "lm"), (-11, 0, "rm"), (0, -10, "mb"), (0, 10, "mt"))
        for dx, dy, anchor in offsets:
            pos = (u + dx, v + dy)
            x0, y0, x1, y1 = draw.textbbox(
                pos, name, font, anchor=anchor, stroke_width=4
            )
            if x0 < 1 or x1 >= 2 * width or y0 < 1 or y1 >= 2 * height:
                continue
            if any(
                not (x0 > r or x1 < l or y0 > b or y1 < t) for l, t, r, b in occupied
            ):
                continue
            occupied.append((x0, y0, x1, y1))
            draw.ellipse(
                (u - 6, v - 6, u + 6, v + 6), fill="white", outline=a.BG, width=3
            )
            draw.text(
                pos,
                name,
                font=font,
                fill=a.INK,
                anchor=anchor,
                stroke_width=4,
                stroke_fill=a.BG,
            )
            break
        else:
            raise ValueError(f"No room for {name}")
    return art.resize((width, height), Image.Resampling.LANCZOS)


def native(key: str, z: np.ndarray, active: np.ndarray) -> Image.Image:
    if (
        active.shape != n.SHAPE
        or active.dtype != bool
        or z.shape != (int(active.sum()),)
        or np.isinf(z).any()
    ):
        raise ValueError("Wrong national map")
    colors = a.palette(key)[1]
    lut = np.asarray(
        [ImageColor.getrgb(c) for c in [BACKGROUND, *colors, MISSING, OUTSIDE]], "u1"
    )
    inv = np.full(active.shape, len(colors) + 2, "u1")
    indices = a.indices(key, z)
    inv[active] = np.where(indices < 0, len(colors) + 1, indices)
    im = Image.fromarray(inv)
    im.putpalette(lut.tobytes())
    return im


def panel(key: str, z: np.ndarray, active: np.ndarray, factor: int = 2) -> Image.Image:
    im = native(key, z, active)
    if factor != 1:
        im = im.resize(SIZES[factor], Image.Resampling.NEAREST)
    panel = im.convert("RGB")
    panel.paste(overlay(factor), mask=overlay(factor))
    return panel


def sheet(
    key: str,
    fields: np.ndarray,
    active: np.ndarray,
    title: str,
    captions: list[str],
    radar: bool = False,
) -> Image.Image:
    if (
        fields.shape != (4, int(active.sum()))
        or len(captions) != 4
        or (not radar and not np.isfinite(fields).all())
    ):
        raise ValueError("Missing panels")
    gap = 16
    width, height = SIZES[2]
    w = 2 * width + 3 * gap
    y0 = 104
    step = height + 53
    end = y0 + step + height
    canvas = Image.new("RGB", (w, end + 108), a.BG)
    d = ImageDraw.Draw(canvas)
    d.text((gap, 12), a.PRODUCTS[key], fill=a.INK, font=a.font(30, 700))
    d.text((w - gap, 18), title, fill=ACCENT, font=a.font(21), anchor="ra")
    for i, row in enumerate(fields):
        x = gap + (i % 2) * (width + gap)
        y = y0 + (i // 2) * step
        d.text((x, y - 35), captions[i], fill=a.MUTED, font=a.font(20, 600))
        canvas.paste(panel(key, row, active), (x, y))
    a.legend(d, key, gap, end + 16, w - 94)
    footer = "28 December 2026    ·    18 UTC issue    ·    3 km    ·    Experimental    ·    No external forecast inputs"
    d.text((gap, end + 64), footer, font=a.font(17, 500), fill=a.MUTED)
    note = (
        "Gray marks unsampled radar" if radar else "Numerical grids shown at half size"
    )
    d.text((w - gap, end + 64), note, font=a.font(17, 500), fill=a.MUTED, anchor="ra")
    return canvas


def sources() -> dict:
    files = [
        a.STATIC / f"boundaries_{k}.json"
        for k in ("states", "countries", "lakes", "coastline")
    ]
    files.extend(
        [
            Path("pipeline/plains/reference-cities.json"),
            Path(a.__file__),
            Path(__file__),
        ]
    )
    return {q.name: f.hash_file(q) for q in files}


def draw(home: Path, proof: str) -> str:
    from scripts.fart_agent import national_evaluate as verify

    before = time.monotonic()
    seal = verify.sealed(home, proof)
    active = verify.geometry(home, seal)
    folder = home / "graphics"
    folder.mkdir(exist_ok=True)
    captions = [
        f"F{h:02d}    ·    {t:%H} UTC    ·    {t.hour - 18} h forecast"
        for h, t in zip(f.HOURS, n.VALID, strict=True)
    ]
    files = {}
    for name, title in ARMS.items():
        with np.load(home / "forecast" / (name + ".npz"), allow_pickle=False) as z:
            for key in a.PRODUCTS:
                values = z[key]
                image = sheet(key, values, active, title, captions)
                path = folder / f"{name}-{key}.png"
                files[path.name] = a.save(image, path)
                for h, array in zip(f.HOURS, values, strict=True):
                    path = folder / f"{name}-{key}-f{h:02d}.png"
                    files[path.name] = a.save(native(key, array, active), path)
        LOG.info("Verified %s in %.1f s", name, time.monotonic() - before)
    return f.record(
        folder / "rendered.json", {"seal": proof, "program": sources(), "files": files}
    )


def compare(home: Path, proof: str, hours: int, final: bool) -> str:
    from scripts.fart_agent import evaluate as e
    from scripts.fart_agent import national_evaluate as verify

    if hours not in f.HOURS or (final and hours != 4):
        raise ValueError("Different valid time")
    folder = home / ("final" if final else f"through-{hours}")
    receipt = f.check(folder / "report.json", proof)
    path = folder / "observed.npz"
    if (
        receipt["issue"] != n.STAMP
        or receipt["hours"] != hours
        or receipt["revised"] != final
        or receipt["verification"] != f.hash_file(path)
    ):
        raise ValueError("Missing reference")
    active, arms, _ = verify.forecasts(home, receipt["seal"], receipt["reference"])
    captions = ["FART r29a", *ARMS.values(), "Measured radar"]
    files = {}
    with np.load(path, allow_pickle=False) as z:
        for key in e.RADAR:
            obs = z[key]
            for i in range(hours):
                title = f"F{i + 1:02d}    ·    {n.VALID[i]:%H} UTC"
                fields = np.stack([*(arm[key][i] for arm in arms.values()), obs[i]])
                name = f"{key}-f{i + 1:02d}.png"
                files[name] = a.save(
                    sheet(key, fields, active, title, captions, True), folder / name
                )
    return f.record(
        folder / "maps.json", {"report": proof, "program": sources(), "files": files}
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("proof")
    actions = p.add_subparsers(dest="cmd", required=True)
    actions.add_parser("draw")
    score = actions.add_parser("compare")
    score.add_argument("hours", type=int)
    score.add_argument("--final", action="store_true")
    args = vars(p.parse_args())
    fn = compare if args.pop("cmd") == "compare" else draw
    LOG.info("Receipt %s", fn(**args))
