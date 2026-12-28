"""Plot matched, unscored forecasts decoded from one private continental replay."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from scripts.fart_analysis.calendar import digest
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_report as report

LOG = logging.getLogger(__name__)
BG = "#07111d"
DRY = "#0f2333"
TEXT = "#ecf3f7"
DIM = "#a4bdd0"
RAIN = ("#235b8d", "#13b7dc", "#45de94", "#ffdc55", "#ff7d43", "#d062e9")
CHANGE = ("#567289", "#ff9666", "#30e6c2", "#e7c1ff")
LEVELS = (5, 15, 20, 30, 35, 45)
HOURS = (16, 36, 60)


def outlines(source: Path) -> dict:
    """Local viewer geography in native grid coordinates."""
    result = {}
    for key in ("states", "countries", "coastline", "lakes"):
        info = json.loads((source / f"boundaries_{key}.json").read_bytes())
        paths = []
        for obj in info["features"]:
            g = obj["geometry"]
            if g["type"] not in ("LineString", "MultiLineString", "Polygon"):
                raise ValueError("Unexpected boundary data")
            data = g["coordinates"]
            for points in [data] if g["type"] == "LineString" else data:
                x, y = np.array(points).T
                ok = (x >= -154) & (x <= -39) & (y >= 11) & (y <= 66)
                if not ok.any():
                    continue
                proj = ci.grid.transform().transform(x[ok], y[ok])
                xy = np.full((len(x), 2), np.nan)
                xy[ok, 0] = (proj[0] - ci.grid.LEFT) / ci.grid.SPACING
                xy[ok, 1] = (ci.grid.TOP - proj[1]) / ci.grid.SPACING
                paths.append(xy)
        result[key] = paths
    return result


def classify(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> tuple:
    if (
        valid.shape != a.shape
        or b.shape != a.shape
        or valid.dtype != bool
        or a.ndim != 2
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Incompatible forecast grids")

    def pool(values: np.ndarray) -> np.ndarray:
        return np.maximum.reduceat(
            np.maximum.reduceat(values, np.arange(0, len(a), 3), axis=0),
            np.arange(0, a.shape[1], 3),
            axis=1,
        )

    def rain(x: np.ndarray) -> np.ndarray:
        return pool(np.where(valid, np.searchsorted(LEVELS, x, side="right") + 1, 0))

    old, new = (a >= 20) & valid, (b >= 20) & valid
    more, less = new & ~old, old & ~new
    d = pool(valid).astype("i") + pool(old & new).astype("i")
    minus, plus = pool(less), pool(more)
    d[minus] = 3
    d[plus] = 4
    d[minus & plus] = 5
    return (rain(a), rain(b), d), (
        int(old.sum()),
        int(new.sum()),
        int(more.sum()),
        int(less.sum()),
    )


def build(series: dict, valid: np.ndarray, lines: dict) -> Figure:
    if sorted(series) != list(HOURS):
        raise ValueError("Use the fixed three lead times")
    fig = Figure(figsize=(16.5, 14.60), dpi=140, facecolor=BG)
    FigureCanvasAgg(fig)

    def note(
        x: float,
        y: float,
        label: str,
        size: float = 11,
        color: str = TEXT,
        weight: str = "normal",
        align: str = "left",
    ) -> None:
        fig.text(
            x,
            y,
            label,
            color=color,
            fontsize=size,
            ha=align,
            va="center",
            fontweight=weight,
        )

    note(0.035, 0.957, "FART    /    REFLECTIVITY", 11, "#63d9c1", "bold")
    note(
        0.965,
        0.957,
        "PRIVATE REPLAY     •     28 DEC 2026     10Z",
        11,
        DIM,
        "bold",
        "right",
    )
    note(0.035, 0.915, "Where the experimental forecast changes", 25, TEXT, "bold")
    note(
        0.035,
        0.881,
        "Each comparison uses the same launch. A wet cell has at least 20 dBZ. The last column shows where that classification changed.",
        12,
        DIM,
    )
    starts = (0.035, 0.350, 0.665)
    width = 0.300
    for x, label in zip(
        starts,
        (
            "Published    /    r29a",
            "Trial    /    local limit + gap rule",
            "Change    /    20 dBZ",
        ),
        strict=True,
    ):
        note(x, 0.829, label, 14, TEXT, "bold")
    height = (
        width
        * fig.get_figwidth()
        / fig.get_figheight()
        * ci.grid.HEIGHT
        / ci.grid.WIDTH
    )
    for row, h in enumerate(HOURS):
        maps, n = classify(*series[h], valid)
        t = ci.instant(ci.ISSUE + h)
        top = 0.791 - row * 0.239
        left, right, up, down = n
        note(
            starts[0],
            top + 0.012,
            f"F{h:02d}    {t:%b %d %HZ}   ·   {left:,} wet cells",
            10,
            DIM,
        )
        note(starts[1], top + 0.012, f"{right:,} wet cells", 10, DIM)
        note(starts[2], top + 0.012, f"{up:,} added    /    {down:,} removed", 10, DIM)
        for j, (x, img) in enumerate(zip(starts, maps, strict=True)):
            ax = fig.add_axes([x, top - height, width, height])
            cmap = mpl.colors.ListedColormap((BG, DRY, *(CHANGE if j == 2 else RAIN)))
            ax.imshow(
                img,
                cmap=cmap,
                vmin=0,
                vmax=cmap.N - 1,
                interpolation="nearest",
                extent=(0, ci.grid.WIDTH, ci.grid.HEIGHT, 0),
                zorder=1,
            )
            for k, v in lines.items():
                width_pt = 0.40 if k == "states" else 0.49
                color = "#7690a4" if k == "states" else "#92a5b6"
                ax.add_collection(
                    LineCollection(
                        v, colors=color, alpha=0.62, linewidths=width_pt, zorder=2
                    )
                )
            ax.set_xlim(0, ci.grid.WIDTH)
            ax.set_ylim(ci.grid.HEIGHT, 0)
            ax.set_axis_off()

    def swatch(x: float, y: float, color: str, label: str) -> None:
        fig.add_artist(
            Rectangle(
                (x, y - 0.005),
                0.011,
                0.010,
                transform=fig.transFigure,
                facecolor=color,
                lw=0,
            )
        )
        note(x + 0.015, y, label, 9.5, TEXT)

    note(0.035, 0.077, "dBZ", 10, DIM, "bold")
    for idx, (label, clr) in enumerate(
        zip(("5–14", "15–19", "20–29", "30–34", "35–44", "45+"), RAIN, strict=True)
    ):
        swatch(0.073 + idx * 0.077, 0.077, clr, label)
    for idx, (label, clr) in enumerate(
        zip(("Both wet", "Removed", "Added", "Mixed"), CHANGE, strict=True)
    ):
        swatch(0.607 + idx * 0.092, 0.077, clr, label)
    note(
        0.035,
        0.048,
        "Counts use 3 km cells. Maps show the strongest echo in each 9 km square. Mixed squares include both additions and removals.",
        10,
        DIM,
    )
    note(
        0.035,
        0.026,
        "This rehearsal excludes verifying radar. Accuracy requires a separate comparison against observations.",
        10,
        DIM,
    )
    return fig


def plot(root: Path, pin: str, output: Path, boundaries: Path) -> str:
    if output.suffix != ".png" or output.exists() or output.is_symlink():
        raise ValueError("Use a new PNG path")
    folder, item, rows = report.load(root, pin)
    report.check_rows(rows)
    mask = ci.grid.mask()
    valid = np.zeros(ci.SIZE, bool)
    valid[ci.EDGE] = mask
    fields = {}
    for h in HOURS:
        sample = report.example(folder, item["method"], h, rows[h], valid)
        fields[h] = tuple(sample[key][ci.EDGE] for key in ("original", "half"))
        del sample
    fig = build(fields, mask, outlines(boundaries))
    with output.open("xb") as f:
        fig.savefig(
            f, format="png", metadata={"Description": f"Unscored forecast replay {pin}"}
        )
    return digest(output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("receipt")
    parser.add_argument("output", type=Path)
    parser.add_argument("--boundaries", type=Path, default=Path("web/static"))
    args = parser.parse_args()
    LOG.info("Preview %s", plot(args.root, args.receipt, args.output, args.boundaries))
