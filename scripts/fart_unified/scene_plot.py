"""Draw matched 3 km development maps from the signed scene selection."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import archive
from scripts.fart_unified import continental_plot as carto
from scripts.fart_unified import scene_audit as audit

LOG = logging.getLogger(__name__)
PIN = "9b4d01fa0cc0064bfb75fc39c2cfc256440b075297b73e55913ea86bce999624"
HEIGHT, WIDTH = 1778, 1360
BACKGROUND = "#091623"
TEXT = "#f4f8fd"
DIM = "#acbfce"
BLUE = "#78dfdf"
STEPS = (5, 15, 20, 30, 40, 50)
COLORS = (
    "#263644",
    "#0b1c2d",
    "#26568a",
    "#36bde0",
    "#5de69c",
    "#ffdf62",
    "#ff895b",
    "#f289d3",
)
NAMES = ("Lower score", "Little change", "Higher score", "Both missed")
CAPTIONS = (
    "10th percentile",
    "50th percentile",
    "90th percentile",
    "Median missed area",
)


def classes(z: np.ndarray, ok: np.ndarray) -> np.ndarray:
    if z.shape != ok.shape or ok.dtype != bool or not np.isfinite(z[ok]).all():
        raise ValueError("Invalid forecast data")
    return np.where(ok, 1 + np.searchsorted(STEPS, z, side="right"), 0)


def selected(reader: audit.Calendar, info: dict) -> tuple:
    t = info["issue"]
    row, dry, y, ids, stats = reader.data(t)
    site, h = info["site"], info["lead"]
    (j,) = np.flatnonzero((row.h[ids] == h) & (row.s[ids] == site))
    i = ids[j]
    x = np.stack((row.b[i], row.m[i]))
    v = audit.describe(y[i], row.mask[i], dry[i], x, stats[j])
    if any(v[k] != info[k] for k in v):
        raise ValueError("Selected example changed")
    at = reader.reader.ref.info["centers"][site]
    return at, np.stack((x[0], x[1], y[i])), np.isfinite(y[i]) & row.mask[i]


def build(root: Path, folder: Path) -> Figure:
    study = archive.read(root / "unified/scenes/fit.json", PIN)
    if audit.select(study["rows"])["examples"] != study["examples"]:
        raise ValueError("Unexpected case choice")
    reader = audit.Calendar(root, "fit")
    fig = Figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=120, facecolor=BACKGROUND)
    FigureCanvasAgg(fig)
    lines = carto.outlines(folder)

    def pen(
        x: float,
        y: float,
        s: str,
        size: int = 12,
        color: str = TEXT,
        weight: int = 400,
        align: str = "left",
    ) -> None:
        font = FontProperties(fname=folder / "fonts" / f"inter-{weight}.ttf", size=size)
        fig.text(
            x / WIDTH,
            1 - y / HEIGHT,
            s,
            ha=align,
            va="center",
            color=color,
            fontproperties=font,
        )

    def rect(x: float, y: float, w: float, h: float, color: str) -> None:
        fig.add_artist(
            Rectangle(
                (x / WIDTH, 1 - (y + h) / HEIGHT),
                w / WIDTH,
                h / HEIGHT,
                facecolor=color,
                linewidth=0,
            )
        )

    pen(42, 37, "WX VIEWER    /    FART    •    REFLECTIVITY", 12, BLUE, 700)
    pen(1318, 37, "2025 DEVELOPMENT TEST     /     F36–60", 12, DIM, 600, "right")
    pen(40, 87, "Where did the echoes land?", 30, TEXT, 700)
    pen(
        42,
        134,
        "The first three rows show how the 33 km score changed where storms were forecast. The fourth shows a common miss.",
        14,
        DIM,
    )
    x = 42
    for i, label in enumerate(
        ("Unmeasured", "Below 5", "5", "15", "20", "30", "40", "50+ dBZ")
    ):
        rect(x, 162, 24, 18, COLORS[i])
        pen(x + 32, 171, label, 12, TEXT, 500)
        x += (174, 143, 84, 90, 90, 90, 90, 120)[i]
    pen(1318, 171, "3 km grid   /   384 km per side", 12, DIM, 500, "right")
    rect(40, 201, 1280, 1, "#344759")
    panel = 304
    cols = (365, 690, 1015)
    for x, label in zip(
        cols, ("FART  r29a", "Candidate", "Observed radar"), strict=True
    ):
        pen(x + panel / 2, 228, label, 15, TEXT, 600, "center")
    pen(42, 228, "Radar site and valid time", 12, DIM, 500)
    for j, record in enumerate(study["examples"]):
        (r, c), fields, valid = selected(reader, record)
        top = 252 + j * 349
        valid_at = instant(record["issue"] + record["lead"])
        pen(42, top + 32, NAMES[j], 18, BLUE if j < 3 else "#ffd294", 700)
        pen(42, top + 64, CAPTIONS[j], 12, DIM, 500)
        pen(
            42,
            top + 126,
            f"K{record['site']}   ·   F{record['lead']:02d}",
            17,
            TEXT,
            700,
        )
        pen(42, top + 160, valid_at.strftime("%b %d, %Y   %HZ"), 13, TEXT, 500)
        pen(42, top + 205, "33 km score at 20 dBZ", 12, DIM)
        a, b = record["fss"]
        pen(42, top + 240, f"{a:.3f}   →   {b:.3f}", 17, TEXT, 600)
        pen(42, top + 280, "Grid cells at 20 dBZ or higher", 11, DIM)
        ymin, xmin = r - 64, c - 64
        for k, (x, z) in enumerate(zip(cols, fields, strict=True)):
            ax = fig.add_axes(
                (x / WIDTH, 1 - (top + panel) / HEIGHT, panel / WIDTH, panel / HEIGHT)
            )
            ax.imshow(
                classes(z, valid),
                cmap=ListedColormap(COLORS),
                interpolation="nearest",
                vmin=-0.5,
                vmax=len(COLORS) - 0.5,
                origin="upper",
                extent=(xmin, xmin + 128, ymin + 128, ymin),
            )
            for tag, paths in lines.items():
                if tag not in ("coastline", "states", "lakes", "countries"):
                    continue
                ax.add_collection(
                    LineCollection(paths, linewidths=0.78, colors="#d6e9f1", alpha=0.61)
                )
            ax.set_xlim(xmin, xmin + 128)
            ax.set_ylim(ymin + 128, ymin)
            ax.set_axis_off()
            n = record["observed"] if k == 2 else record["measured"][-1][k]
            pen(x + panel / 2, top + 320, f"{n:,} cells", 12, TEXT, 600, "center")
        if j < 3:
            rect(40, top + 336, 1280, 1, "#2b4355")
    rect(40, 1641, 1280, 1, "#344759")
    pen(
        42,
        1670,
        "Of 1,406 substantial radar scenes, 868 had no 20 dBZ forecast in either version.",
        16,
        TEXT,
        600,
    )
    pen(
        42,
        1706,
        "A substantial scene has at least 121 measured cells at 20 dBZ or higher. The first three examples come from the 406 scenes",
        12,
        DIM,
    )
    pen(
        42,
        1731,
        "where at least one forecast also reached that size. The score measures local overlap on a scale of 0 to 1. Higher is better.",
        12,
        DIM,
    )
    pen(
        42,
        1756,
        "Only locations with radar measurements are shown. Each scene is a radar site at one valid hour.",
        11,
        DIM,
    )
    return fig


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--assets", type=Path, default=Path("web/static"))
    a = p.parse_args()
    build(a.root, a.assets).savefig(a.output, dpi=120, facecolor=BACKGROUND)
    LOG.info("Radar examples %s", digest(a.output))
