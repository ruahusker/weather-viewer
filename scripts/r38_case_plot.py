"""Render side-by-side Pacific forecasts and verification without filling radar gaps."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import matplotlib
import numpy as np
import shapefile
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import box, shape

from pipeline.plains import grids
from scripts.r38_case_score import STAMP, frame, observed

matplotlib.use("Agg")
from matplotlib import colors
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

INK = "#132942"
SECONDARY = "#496277"
LAND = "#eee9de"
WATER = "#ecf5fb"
UNKNOWN = "#8594a4"
RAMP = [
    "#a0e5f9",
    "#59b9fa",
    "#137ec8",
    "#04b98b",
    "#09854e",
    "#6cb936",
    "#ffdd3b",
    "#ff9d27",
    "#ea512b",
    "#bd2553",
    "#803591",
]
LIMITS = (-126.8, -116.4, 30.7, 38.8)


def coast(file: Path):
    """Local Natural Earth coastlines. There are no basemap network requests."""
    region = box(-130, 29, -114, 41)
    with shapefile.Reader(str(file)) as reader:
        return shapely.union_all(
            [
                shape(k.shape.__geo_interface__).intersection(region)
                for k in reader.iterShapeRecords()
                if k.record["ADM0_A3"] in ("USA", "MEX")
            ]
        )


def render(
    root: Path,
    original: Path,
    name: str,
    leads: list[int],
    shape_file: Path,
    dest: Path,
) -> None:
    """Same valid time, color scale, projection, coastline and coverage on every row."""
    folder = root / "case" / name
    obs, index, area = observed(root, folder, max(leads))
    land = coast(shape_file)
    with np.load(folder / "domain.npz") as data:
        x, y = data["x"], data["y"]
    x0, x1, y0, y1 = LIMITS
    xx, yy = np.meshgrid(np.linspace(x0, x1, 440), np.linspace(y1, y0, 422))
    is_land = shapely.contains_xy(land, xx, yy)
    r, k = cKDTree(np.c_[x * 91, y * 111]).query(
        np.c_[xx.ravel() * 91, yy.ravel() * 111]
    )
    k = k.reshape(xx.shape)
    inside = r.reshape(xx.shape) < 2.55
    colors_dbz = colors.ListedColormap(RAMP)
    colors_dbz.set_bad((0, 0, 0, 0))
    colors_dbz.set_under((0, 0, 0, 0))
    norms = colors.BoundaryNorm(np.arange(5, 61, 5), len(RAMP))
    height = 2.97 * len(leads) + 2.92
    plt.rcParams.update(
        {"text.color": INK, "font.size": 11, "font.family": "DejaVu Sans"}
    )
    fig = plt.figure(figsize=(15.6, height), facecolor="#fafcff")

    def text(xf: float, top: float, label: str, **kwargs) -> None:
        fig.text(xf, 1 - top / height, label, va="center", **kwargs)

    left, step, width = 0.091, 0.2215, 0.215
    text(0.028, 0.32, "Where did the Pacific rain bands form?", size=22, weight="bold")
    text(
        0.028,
        0.67,
        "FART   /   1 January 2027 at 08 UTC     •     Composite reflectivity off California     •     Water only",
        size=12,
        color=SECONDARY,
    )
    for j, title in enumerate(
        ("r36c    Published", "r37    Replay", "r38    Candidate", "NEXRAD    Observed")
    ):
        text(
            left + j * step,
            1.04,
            title,
            size=13,
            weight="bold",
            color="#007461" if j == 2 else INK,
        )
    start = datetime.strptime(STAMP, "%Y%m%d%H").replace(tzinfo=UTC)
    for i, h in enumerate(leads):
        with (
            np.load(folder / f"f{h:02}.npz") as a,
            np.load(original / "r36c" / f"f{h:02}.npz") as old,
        ):
            z = a["dbz"].astype("f")
            prior = grids.unpack("mslp", old["mslp"])
            p = [prior, a["pressure"], a["pressure"]]
        radar = frame(obs, index, len(x), h)
        known = np.isfinite(radar[k]) & inside & ~is_land
        valid = start + timedelta(hours=h)
        top = 1.23 + i * 2.97
        text(0.028, top + 1.02, f"F{h:02}", size=17, weight="bold")
        text(0.028, top + 1.32, f"{valid:%d %b}", size=10, color=SECONDARY)
        text(0.028, top + 1.54, f"{valid:%H} UTC", size=10, color=SECONDARY)
        for j, values in enumerate([*z, radar]):
            ax = fig.add_axes(
                [left + j * step, 1 - (top + 2.80) / height, width, 2.80 / height]
            )
            available = inside if j < 3 else known
            bg = np.where(is_land, 1, np.where(available, 0, 2))
            ax.imshow(
                bg,
                cmap=colors.ListedColormap([WATER, LAND, UNKNOWN]),
                extent=LIMITS,
                interpolation="nearest",
                vmin=0,
                vmax=2,
                aspect="auto",
            )
            dbz = np.where(available & ~is_land, values[k], np.nan)
            ax.imshow(
                dbz,
                cmap=colors_dbz,
                norm=norms,
                extent=LIMITS,
                interpolation="nearest",
                aspect="auto",
            )
            for part in shapely.get_parts(land):
                if part.area > 0.01:
                    ax.plot(*part.exterior.xy, color="#27475b", lw=0.82)
            if j < 3:
                # The low marker describes the pressure minimum in the fixed
                # California box. It is never derived from the radar image.
                ii = np.nanargmin(np.where(area, p[j], np.nan))
                ax.scatter(
                    x[ii],
                    y[ii],
                    s=169,
                    edgecolor="#942b51",
                    fc="white",
                    lw=1.35,
                    zorder=4,
                )
                ax.text(
                    x[ii],
                    y[ii],
                    "L",
                    ha="center",
                    va="center",
                    color="#942b51",
                    size=10,
                    weight="bold",
                    zorder=6,
                )
            else:
                ax.text(
                    0.04,
                    0.065,
                    "Outside coverage",
                    color="white",
                    size=9,
                    weight="bold",
                    transform=ax.transAxes,
                )
            for xc, yc, city in [
                (-122.42, 37.77, "San Francisco"),
                (-120.66, 35.28, "San Luis Obispo"),
                (-118.24, 34.05, "Los Angeles"),
            ]:
                ax.scatter(xc, yc, s=14, c=INK, edgecolor="white", lw=0.8, zorder=5)
                align = "right" if xc > -119 else "left"
                delta = (-6, 7) if align == "right" else (5, 4)
                ax.annotate(
                    city,
                    (xc, yc),
                    xytext=delta,
                    textcoords="offset points",
                    ha=align,
                    color=INK,
                    weight="bold",
                    size=7.7,
                    bbox={
                        "boxstyle": "round,pad=.18",
                        "fc": LAND,
                        "ec": "none",
                        "alpha": 0.95,
                    },
                )
            ax.set(xlim=(x0, x1), ylim=(y0, y1))
            ax.set_xticks([])
            ax.set_yticks([])
            for edge in ax.spines.values():
                edge.set_color("#c0cdd6")
    foot = 1.23 + 2.97 * len(leads)

    def swatch(xf: float, w: float, shade: str) -> None:
        fig.add_artist(
            Rectangle(
                (xf, 1 - (foot + 0.17) / height),
                w,
                0.16 / height,
                transform=fig.transFigure,
                facecolor=shade,
            )
        )

    text(0.028, foot + 0.10, "dBZ", size=11, weight="bold")
    for j, col in enumerate(RAMP):
        xf = 0.091 + 0.039 * j
        swatch(xf, 0.039, col)
        text(xf + 0.0195, foot + 0.32, str(5 + 5 * j), size=9.5, ha="center")
    swatch(0.56, 0.021, UNKNOWN)
    text(0.588, foot + 0.10, "No radar coverage", size=10.5, color=SECONDARY)
    swatch(0.721, 0.021, LAND)
    text(0.75, foot + 0.10, "Land", size=10.5, color=SECONDARY)
    text(0.815, foot + 0.10, "L", color="#942b51", size=12, weight="bold")
    text(0.83, foot + 0.10, "Offshore pressure minimum", size=10.5, color=SECONDARY)
    text(
        0.028,
        foot + 0.70,
        "The radars sample only part of the ocean. Gray water has no verifying observation. Pale blue water has less than 5 dBZ.",
        size=11,
        color=SECONDARY,
    )
    text(
        0.028,
        foot + 1.04,
        "Each L marks the forecast pressure minimum in the same 31–38°N, 126–120°W ocean box. r38 retains r37 pressure.",
        size=11,
        color=SECONDARY,
    )
    text(
        0.028,
        foot + 1.38,
        "Source   /   FART archive, single-site NEXRAD composite reflectivity and Natural Earth coastlines",
        size=9.5,
        color=SECONDARY,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=143)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("original", type=Path)
    parser.add_argument("name")
    parser.add_argument("dest", type=Path)
    parser.add_argument("--leads", nargs="+", type=int, default=[4, 8, 12, 18])
    parser.add_argument(
        "--shape",
        type=Path,
        default=Path.home()
        / ".local/share/cartopy/shapefiles/natural_earth/cultural/ne_50m_admin_0_countries.shp",
    )
    opts = parser.parse_args()
    render(opts.root, opts.original, opts.name, opts.leads, opts.shape, opts.dest)
