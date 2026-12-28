"""Build an offline four-hour national swipe comparison from sealed fields.

Each displayed weather raster is a lossless indexed PNG on the native grid.
State lines and reference cities are a separate overlay. The score table is
always national. Changes to the crop never change the reported numbers.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scripts.fart_agent import atlas, issue
from scripts.fart_agent import evaluate as e
from scripts.fart_agent import files as f
from scripts.fart_agent import national_evaluate as verify
from scripts.fart_agent import national_maps as maps
from scripts.fart_agent import national_packet as n

LOG = logging.getLogger(__name__)
TEMPLATE = Path(__file__).with_suffix(".html")
REGIONS = {
    "National": (0, 0, 1805),
    "Northeast": (1335, 190, 470),
    "Mid-Atlantic": (1265, 300, 540),
    "Great Lakes": (1035, 110, 610),
    "Central Plains": (710, 275, 580),
    "Southern Plains": (670, 515, 660),
    "Southeast": (1090, 585, 715),
    "Northern Rockies": (244, 68, 650),
    "Southwest": (155, 436, 705),
    "Northwest": (0, 0, 505),
    "California": (0, 243, 755),
}
LABELS = {
    "physics": "Physics",
    "agent": "Agent + physics",
    "r29a": "FART r29a",
    "radar": "Radar",
}
NOTES = {
    "reflectivity": "Composite reflectivity is the stronger of the two simulated layers. The radar comparison uses measured composite echoes.",
    "refl_1km": "The lower-layer estimate is compared with the radar sample near 1 km above ground.",
    "precip_mm": "Water reaching the surface during the hour, including the liquid equivalent of snow.",
    "total_mm": "All liquid-equivalent precipitation from 18 UTC through the selected hour.",
    "snow_water_mm": "Snow falling during the hour, expressed as its liquid equivalent.",
    "snow10_mm": "Accumulated snowfall at a fixed ten-to-one ratio. Snow amounts have no independent verification in this trial.",
    "kuchera_mm": "Accumulated snowfall using hourly ratios based on the thermal profile. Snow amounts have no independent verification in this trial.",
    "temp_c": "Both trials use the same estimate of surface temperature. Storm decisions do not change temperature.",
    "dew_c": "Both trials use the same estimate of surface moisture. Storm decisions do not change dew point.",
    "wet_c": "Both trials use the same wet-bulb temperature calculation.",
    "coverage": "Share of simulated particles that started at locations sampled by radar. This measures initial coverage, not precipitation probability.",
}


def encode(pixels: Image.Image) -> str:
    buffer = io.BytesIO()
    pixels.save(buffer, format="PNG", compress_level=3)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def geography() -> tuple[str, list]:
    height, width = n.SHAPE
    outlines, towns = maps.outlines()
    canvas = Image.new("RGBA", (width * 2, height * 2))
    d = ImageDraw.Draw(canvas)
    for i, layer in enumerate(outlines):
        for seg in layer:
            path = list(map(tuple, (seg * 2).round().astype(int)))
            d.line(path, fill=(3, 12, 22, 194), width=6 if i == 0 else 7)
            d.line(
                path,
                fill=(225, 242, 255, 155 if i == 0 else 210),
                width=2 if i == 0 else 3,
            )
    candidates = dict(towns)
    for name, lat, lon in json.loads(
        Path("pipeline/plains/reference-cities.json").read_bytes()
    ):
        x, y = maps.project(lon, lat)
        if name not in candidates and 0 <= x < width and 0 <= y < height:
            candidates[name] = (x, y)
    cities = [[k, round(x, 2), round(y, 2)] for k, (x, y) in candidates.items()]
    return encode(canvas.resize((width, height), Image.Resampling.LANCZOS)), cities


def catalog(verified: bool) -> dict:
    products = {}
    for key, name in atlas.PRODUCTS.items():
        levels, colors, _, _, unit = atlas.palette(key)
        arms = list(issue.ARMS)
        if verified:
            if key in e.MAPS.values():
                arms.append("r29a")
            if key in e.RADAR:
                arms.append("radar")
        note = NOTES[key]
        if not verified and key in e.RADAR:
            note = "These forecasts were saved before verification. Measured radar will be examined separately."
        products[key] = {
            "name": name,
            "edges": levels,
            "colors": colors,
            "unit": unit,
            "arms": arms,
            "note": note,
        }
    return products


def page(products: dict, images: dict, scores: dict, note: str) -> str:
    expected = {
        f"{arm}-{k}-{h}"
        for k, spec in products.items()
        for arm in spec["arms"]
        for h in f.HOURS
    }
    if (
        set(images) != expected
        or not all(images.values())
        or not set(scores) <= set(e.RADAR)
    ):
        raise ValueError("Incomplete gallery")
    for x, y, w in REGIONS.values():
        if (
            x < 0
            or y < 0
            or x + w > n.SHAPE[1]
            or y + w * n.SHAPE[0] / n.SHAPE[1] > n.SHAPE[0]
        ):
            raise ValueError("Invalid map window")
    borders, cities = geography()
    doc = {
        "products": products,
        "regions": REGIONS,
        "images": {**images, "overlay": borders},
        "scores": scores,
        "labels": LABELS,
        "cities": cities,
        "primaryCities": len(maps.TOWNS),
        "note": note,
        "defaultLeft": "radar" if scores else "physics",
    }
    template = TEMPLATE.read_text()
    if template.count("__REVIEW_DATA__") != 1:
        raise ValueError("Unexpected template")
    raw = json.dumps(doc, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    return template.replace("__REVIEW_DATA__", raw)


def add_forecasts(home: Path, receipt: dict, active: np.ndarray) -> dict:
    images = {}
    for name in issue.ARMS:
        with np.load(home / "forecast" / (name + ".npz"), allow_pickle=False) as src:
            for key in atlas.PRODUCTS:
                for h, field in enumerate(src[key], 1):
                    path = home / "graphics" / f"{name}-{key}-f{h:02d}.png"
                    if f.hash_file(path) != receipt["files"][path.name]:
                        raise ValueError("Changed national map")
                    expected = maps.native(key, field, active)
                    with Image.open(path) as im:
                        if (
                            im.mode != "P"
                            or im.size != expected.size
                            or im.getpalette() != expected.getpalette()
                            or not np.array_equal(np.asarray(im), np.asarray(expected))
                        ):
                            raise ValueError("Map disagrees with the issued field")
                    images[f"{name}-{key}-{h}"] = base64.b64encode(
                        path.read_bytes()
                    ).decode("ascii")
    return images


def build(home: Path, pin: str, report: str | None) -> str:
    manifest = f.check(home / "graphics/rendered.json", pin)
    seal = verify.sealed(home, manifest["seal"])
    active = verify.geometry(home, seal)
    images = add_forecasts(home, manifest, active)
    t = datetime.fromisoformat(seal["time"])
    note = f"3 km national trial · 28 December 2026 · 18 UTC issue · Sealed {t:%H:%M:%S} UTC. "
    scores = {}
    dest = home / "graphics"
    if report:
        dest = home / "final"
        card = f.check(dest / "report.json", report)
        path = dest / "observed.npz"
        if (
            card["seal"] != manifest["seal"]
            or card["issue"] != n.STAMP
            or card["hours"] != 4
            or not card["revised"]
            or card["verification"] != f.hash_file(path)
        ):
            raise ValueError("Use the final sealed comparison")
        _, arms, _ = verify.forecasts(home, manifest["seal"], card["reference"])
        with np.load(path, allow_pickle=False) as obs:
            for key in e.RADAR:
                scores[key] = card["radar"][key]["20"]
                for h, z in enumerate(obs[key], 1):
                    images[f"radar-{key}-{h}"] = encode(maps.native(key, z, active))
            for key, fields in arms["r29a"].items():
                for h, z in enumerate(fields, 1):
                    images[f"r29a-{key}-{h}"] = encode(maps.native(key, z, active))
        note += "The operating forecast was read separately after both trials were sealed. One storm day cannot establish general skill."
    else:
        note += "Private forecasts saved before verification. No changes to the live viewer."
    out = dest / "review.html"
    html = page(catalog(bool(report)), images, scores, note)
    if not out.exists() and not out.is_symlink():
        with out.open("x") as fp:
            fp.write(html)
    if out.is_symlink() or out.read_text() != html:
        raise ValueError("Gallery changed")
    return f.record(
        dest / "gallery.json",
        {
            "program": f.hash_file(Path(__file__)),
            "template": f.hash_file(TEMPLATE),
            "graphics": pin,
            "report": report,
            "files": len(images),
            "bytes": out.stat().st_size,
            "html": f.hash_file(out),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--report")
    LOG.info("Offline maps %s", build(**vars(parser.parse_args())))
