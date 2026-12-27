"""Draw verification and development panels from the stored native 3 km fields."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from pipeline.plains import extended_grid as grid

COLORS = [
    "#00e2e1",
    "#009fd7",
    "#0069c5",
    "#10ee43",
    "#00c510",
    "#088417",
    "#f9ed0c",
    "#e6bb00",
    "#ff9515",
    "#f91b0d",
    "#c80012",
    "#94000d",
    "#ef00f0",
    "#bd4eeb",
    "#f9f1ff",
]
LEVELS = np.arange(5, 81, 5)


@lru_cache(maxsize=1)
def lines() -> list[np.ndarray]:
    out = []
    for name in ("coastline", "states"):
        geo = json.loads(Path(f"web/static/boundaries_{name}.json").read_bytes())
        for part in geo["features"]:
            coords = part["geometry"]["coordinates"]
            if part["geometry"]["type"] == "LineString":
                coords = [coords]
            for record in coords:
                lon, lat = np.array(record).T[:2]
                if (
                    lon.max() < -145
                    or lon.min() > -45
                    or lat.max() < 17
                    or lat.min() > 64
                ):
                    continue
                x, y = grid.transform().transform(lon, lat)
                out.append(
                    np.column_stack(
                        (
                            (x - grid.LEFT) / grid.SPACING - 0.5,
                            (grid.TOP - y) / grid.SPACING - 0.5,
                        )
                    )
                )
    return out


def draw(
    panels: list[tuple[str, np.ndarray]],
    title: str,
    path: Path,
    cols: int = 2,
    region: tuple | None = None,
    note: str = "",
) -> None:
    rows = (len(panels) + cols - 1) // cols
    cm = ListedColormap(COLORS)
    cm.set_bad("#313d4a")
    cm.set_under("#101a26")
    norm = BoundaryNorm(LEVELS, cm.N, clip=False)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(7.5 * cols, 4.65 * rows + 1.1),
        squeeze=False,
        facecolor="#071320",
    )
    fig.subplots_adjust(
        left=0.014,
        right=0.986,
        bottom=0.73 / (4.65 * rows + 1.1),
        top=1 - 0.58 / (4.65 * rows + 1.1),
        wspace=0.018,
        hspace=0.107,
    )
    fig.suptitle(
        title,
        y=1 - 0.12 / (4.65 * rows + 1.1),
        x=0.015,
        ha="left",
        color="#f0f6fc",
        size=15,
        weight="bold",
    )
    for ax, (name, x) in zip(axes.flat, panels):
        if x.shape != grid.mask().shape:
            a = np.full(grid.mask().shape, np.nan, np.float32)
            a[grid.mask()] = x
            x = a
        ax.set_axis_off()
        ax.set_title(name, loc="left", color="#cbe3f3", size=11, weight="bold", pad=4)
        im = ax.imshow(x, origin="upper", norm=norm, cmap=cm, interpolation="nearest")
        ax.add_collection(
            LineCollection(lines(), colors="#f9fbff", linewidths=0.38, alpha=0.47)
        )
        if region is not None:
            x1, x2, y1, y2 = region
            ax.set_xlim(x1, x2)
            ax.set_ylim(y2, y1)
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_axis_off()
    cax = fig.add_axes(
        (0.065, 0.48 / (4.65 * rows + 1.1), 0.69, 0.115 / (4.65 * rows + 1.1))
    )
    cb = fig.colorbar(
        im,
        cax=cax,
        orientation="horizontal",
        ticks=[5, 10, 20, 30, 35, 40, 45, 50, 60, 70, 80],
    )
    cb.ax.tick_params(colors="#f0f6fc", length=2, labelsize=9)
    cb.outline.set_visible(False)
    fig.text(
        0.018,
        0.476 / (4.65 * rows + 1.1),
        "dBZ",
        color="#f0f6fc",
        size=10,
        weight="bold",
    )
    fig.legend(
        handles=[Patch(facecolor="#313d4a", label="Outside comparison coverage")],
        loc="lower right",
        bbox_to_anchor=(0.985, 0.36 / (4.65 * rows + 1.1)),
        frameon=False,
        labelcolor="#ecf3fb",
    )
    fig.text(0.02, 0.062 / (4.65 * rows + 1.1), note, color="#b0c5d8", size=9)
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("items", nargs="+", help="archive,field,label")
    p.add_argument("--title", required=True)
    p.add_argument("--note", default="")
    p.add_argument("--cols", type=int, default=2)
    args = p.parse_args()
    data = []
    for item in args.items:
        archive, key, label = item.split(",", 2)
        with np.load(archive, allow_pickle=False) as z:
            data.append((label, z[key].astype(np.float32) * 0.01))
    draw(data, args.title, args.out, args.cols, note=args.note)
