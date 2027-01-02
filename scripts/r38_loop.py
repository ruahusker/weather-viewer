"""Create a synchronized WX Viewer replay from saved 3 km forecasts and radar.

The verification ring is applied only to the radar panel. The optional
comparison mask is a display aid built after all forecasts have been saved.
No temporal interpolation or extrapolation through unobserved water.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from scripts.r38_case_plot import coast
from scripts.r38_case_score import STAMP, check_time, frame, observed

LOG = logging.getLogger(__name__)
BBOX = -126.8, -116.4, 30.7, 38.8
SIZE = 520, 496
CITIES = (
    (-122.42, 37.77, "San Francisco"),
    (-121.89, 36.60, "Monterey"),
    (-120.66, 35.28, "San Luis Obispo"),
    (-119.7, 34.42, "Santa Barbara"),
    (-118.24, 34.05, "Los Angeles"),
    (-117.16, 32.72, "San Diego"),
)
SCALE = (
    "#46e3f3",
    "#1baaf1",
    "#246bd0",
    "#25d690",
    "#24b955",
    "#0a8c3c",
    "#f1e64d",
    "#ffb739",
    "#ff7b2a",
    "#fb383c",
    "#ba1b5a",
    "#bc6bea",
)
LAND = "#223044"
SEA = "#081625"
NODATA = "#536070"
FG = "#f6f9ff"
MUTED = "#a7bbd1"
ACCENT = "#6de4c5"
BG = "#0d1624"
FONTS = Path(__file__).resolve().parents[1] / "web/static/fonts"
DEFAULT_SHAPE = (
    Path.home()
    / ".local/share/cartopy/shapefiles/natural_earth/cultural/ne_50m_admin_0_countries.shp"
)


@lru_cache(maxsize=20)
def font(sz: int, weight: int = 600) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"inter-{weight}.ttf"), sz)


def rgb(value: str) -> tuple[int, ...]:
    return tuple(bytes.fromhex(value[1:]))


def pixel(x: float, y: float) -> tuple[int, int]:
    l, r, b, t = BBOX
    return round((x - l) / (r - l) * (SIZE[0] - 1)), round(
        (t - y) / (t - b) * (SIZE[1] - 1)
    )


class Panel:
    def __init__(self, shape_file: Path = DEFAULT_SHAPE) -> None:
        land = coast(shape_file)
        l, r, b, t = BBOX
        xx, yy = np.meshgrid(np.linspace(l, r, SIZE[0]), np.linspace(t, b, SIZE[1]))
        self.land = shapely.contains_xy(land, xx, yy)
        self.lon, self.lat = xx, yy
        self.palette = np.array([rgb(c) for c in (SEA, *SCALE, LAND, NODATA)], "u1")
        self.lines = [
            [pixel(*xy) for xy in part.exterior.coords]
            for part in shapely.get_parts(land)
            if part.area > 0.007
        ]

    def reflectivity(self, z: np.ndarray, valid: np.ndarray) -> Image.Image:
        levels = (np.where(valid, z, 0).clip(0, 60) // 5).astype(int)
        arr = self.palette[np.where(self.land, -2, np.where(valid, levels, -1))]
        return self.paint(arr)

    def paint(self, arr: np.ndarray) -> Image.Image:
        img = Image.fromarray(arr)
        draw = ImageDraw.Draw(img)
        for line in self.lines:
            draw.line(line, fill="#a0b6c9", width=2, joint="curve")
        for lon, lat, name in CITIES:
            x, y = pixel(lon, lat)
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=FG, outline=BG)
            # Label on the land side where space permits.
            right = x > SIZE[0] - 110
            draw.text(
                (x - 6 if right else x + 7, y - 8 if right else y - 5),
                name,
                font=font(14),
                anchor="rm" if right else "lm",
                fill=FG,
                stroke_width=2,
                stroke_fill=BG,
            )
        return img


class Maps(Panel):
    def __init__(self, folder: Path, shape_file: Path):
        super().__init__(shape_file)
        xx, yy = self.lon, self.lat
        with np.load(folder / "domain.npz") as d:
            x, y = d["x"], d["y"]
        self.cells = len(x)
        dist, idx = cKDTree(np.c_[x * 91, y * 111]).query(
            np.c_[xx.ravel() * 91, yy.ravel() * 111]
        )
        self.k = idx.reshape(xx.shape)
        self.inner = dist.reshape(xx.shape) < 2.55

    def panel(self, v: np.ndarray) -> Image.Image:
        z = v[self.k]
        valid = self.inner & np.isfinite(z)
        return self.reflectivity(z, valid)


def composite(
    maps: list[Image.Image],
    h: int,
    variant: str,
    valid: datetime,
    last: int,
    *,
    forecast: bool = False,
) -> Image.Image:
    img = Image.new("RGB", (1620, 752), BG)
    draw = ImageDraw.Draw(img)

    def txt(
        x: int, y: int, s: str, sz: int, c: str = FG, w: int = 600, anchor: str = "lm"
    ) -> None:
        draw.text((x, y), s, font=font(sz, w), fill=c, anchor=anchor)

    txt(22, 33, "California coast   /   Composite reflectivity", 31, FG, 700)
    start = valid - timedelta(hours=h)
    txt(
        23,
        72,
        f"FART   •   {start:%d %b %Y}   •   {start:%H} UTC start   •   3 km",
        18,
        MUTED,
        500,
    )
    txt(1597, 32, f"F{h:02}     {valid:%d %b  %H} UTC", 27, FG, 700, "rm")
    txt(
        1597,
        72,
        f"Valid {valid - timedelta(hours=8):%a %d %b, %H} PST",
        18,
        MUTED,
        500,
        "rm",
    )
    for j, (a, b) in enumerate(
        [
            ("r37", "Control"),
            ("r38", "Experimental  /  " + variant),
            ("r36c", "National background") if forecast else ("NEXRAD", "Observed"),
        ]
    ):
        x = 18 + j * 532
        txt(x + 3, 114, a, 23, ACCENT if j == 1 else FG, 700)
        txt(x + 518, 114, b, 17, ACCENT if j == 1 else MUTED, 500, "rm")
        img.paste(maps[j], (x, 137))
    for i in range(last + 1):
        x = 18 + 1584 * i / (last + 1)
        draw.rectangle(
            (round(x), 646, round(x + 1584 / (last + 1)) - 4, 651),
            fill=ACCENT if i <= h else "#354359",
        )
    txt(20, 689, "dBZ", 17)
    for j, c in enumerate(SCALE):
        x = 75 + j * 55
        draw.rounded_rectangle((x, 677, x + 53, 700), radius=2, fill=c)
        txt(
            x + 26,
            688,
            str((j + 1) * 5) + ("+" if j == 11 else ""),
            14,
            SEA if j in (0, 1, 3, 4, 6, 7, 8) else FG,
            700,
            "mm",
        )
    for x, c, label in [
        (795, SEA, "< 5 dBZ"),
        (960, LAND, "Land"),
        (1102, NODATA, "No usable radar or outside archive"),
    ]:
        draw.rounded_rectangle((x, 678, x + 25, 699), 3, c, outline="#697d91")
        txt(x + 34, 688, label, 16, MUTED)
    txt(
        20,
        727,
        "Pacific water only   •   Hourly forecasts   •   All panels show FART. Offshore echoes beyond radar reach are unverified."
        if forecast
        else "Ocean only   •   Hourly frames   •   Radar shown 24–135 km from each antenna   •   Offshore echoes beyond radar reach are unverified.",
        17,
        MUTED,
        500,
    )
    return img


def build(
    root: Path,
    name: str,
    dest: Path,
    last: int,
    label: str,
    shape_file: Path,
    *,
    coverage: bool = False,
    stamp: str = STAMP,
    forecast: bool = False,
) -> None:
    folder = root / "case" / name
    projection = Maps(folder, shape_file)
    if forecast and coverage:
        raise ValueError("Forecast-only runs cannot use future radar masks")
    if not forecast:
        obs, index, _ = observed(root, folder, last, stamp=stamp)
        obs.dbz[:, (obs.distance < 24) | (obs.distance > 135)] = -128
    start = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    dest.mkdir(parents=True, exist_ok=True)
    frames = []
    for h in range(last + 1):
        with np.load(folder / f"f{h:02}.npz") as a:
            z = a["dbz"].astype("f")
            check_time(a, stamp, h)
            if z.shape != (3, projection.cells):
                raise ValueError("Invalid archived frame")
            if h == 0:
                np.testing.assert_array_equal(z[1], z[2])
        valid = start + timedelta(hours=h)
        fields = dict(zip(("r36c", "r37", "r38"), z, strict=True))
        if not forecast:
            radar = frame(obs, index, projection.cells, h)
            if not np.isfinite(radar).any():
                raise ValueError(f"Radar unavailable at F{h:02}")
            fields["observed"] = radar
        panels = [projection.panel(v) for v in fields.values()]
        for suffix, im in zip(fields, panels, strict=True):
            im.save(dest / f"{suffix}-{h:02}.png", compress_level=3)
        if coverage:
            seen = projection.inner & np.isfinite(radar[projection.k])
            cover = Image.new("RGBA", SIZE, rgb(NODATA) + (255,))
            cover.putalpha(
                Image.fromarray((~(seen | projection.land)).astype("u1") * 255)
            )
            cover.save(dest / f"mask-{h:02}.png")
        pic = composite(
            panels[1:] + panels[:1] if forecast else panels[1:],
            h,
            label,
            valid,
            last,
            forecast=forecast,
        )
        if h == min(7, last):
            pic.save(dest / "preview.png")
        frames.append(
            pic.quantize(
                colors=208, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
            )
        )
    file = dest / "loop.gif"
    frames[0].save(
        file,
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=[1100] + [780] * (last - 1) + [1700],
        disposal=2,
        optimize=False,
    )
    with Image.open(file) as f:
        if f.n_frames != last + 1:
            raise ValueError("Incomplete replay")
        for i in range(last + 1):
            f.seek(i)
            f.load()
    (dest / "case.json").write_text(
        json.dumps(
            {
                "issue": start.isoformat(),
                "candidate": name,
                "label": label,
                "last": last,
                "colors": SCALE,
                "shape": SIZE,
                "radar_range_km": None if forecast else [24, 135],
                "forecast_only": forecast,
            },
            indent=2,
        )
    )
    LOG.info(
        "%s verified %d hourly frames, %d bytes", file, last + 1, file.stat().st_size
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("dest", type=Path)
    p.add_argument("--last", type=int, required=True, choices=range(1, 19))
    p.add_argument("--label", default="Buoy network")
    p.add_argument("--shape", type=Path, default=DEFAULT_SHAPE)
    p.add_argument("--coverage", action="store_true")
    p.add_argument("--stamp", default=STAMP)
    p.add_argument("--forecast", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    build(
        a.root,
        a.name,
        a.dest,
        a.last,
        a.label,
        a.shape,
        coverage=a.coverage,
        stamp=a.stamp,
        forecast=a.forecast,
    )


if __name__ == "__main__":
    main()
