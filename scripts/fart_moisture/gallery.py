"""Reproduce matched favorable, middle and unfavorable forecast examples.

Select by fixed quantiles among late organized cases with visible echoes in
both reference and candidate. This subset illustrates shape and position,
while the main scores include misses, clear periods and all smaller echoes.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from scripts.fart_moisture.maps import COLORS, LEVELS
from scripts.fart_moisture.metrics import scores
from scripts.fart_moisture.review import ORGANIZED

LOG = logging.getLogger(__name__)
LABELS = {
    "r27e": "FART r27e replay",
    "soundings": "Profile calibration",
    "area_parcel": "Water + heat",
    "reference": "Observed radar",
}


def select(path: Path) -> tuple[int, list]:
    with np.load(path, allow_pickle=False) as f:
        valid, lead, site = f["valid"], f["leads"], f["sites"]
        positions = {
            name: f["methods"].tolist().index(name)
            for name in LABELS
            if name != "reference"
        }
        v = f["scores"][:, :, f["levels"].tolist().index(20)]
        enough = np.all(
            v[:, [positions["r27e"], positions["soundings"]], 2] >= 100, axis=1
        )
        idx = np.flatnonzero((lead >= 36) & (f["largest"] >= ORGANIZED) & enough)
        skill = scores(v[idx])[:, :, 0]
        change = skill[:, positions["soundings"]] - skill[:, positions["r27e"]]
        if not np.isfinite(change).all() or len(idx) < 10:
            raise ValueError("Insufficient examples")
        order = np.argsort(change, kind="stable")
        examples = []
        for q in (0.10, 0.50, 0.90):
            i = order[round(q * (len(order) - 1))]
            j = idx[i]
            examples.append(
                (
                    q,
                    site[j],
                    int(valid[j]),
                    int(lead[j]),
                    {key: float(skill[i, k]) for key, k in positions.items()},
                )
            )
    return len(idx), examples


def draw(root: Path, dest: Path) -> None:
    n, cases = select(root / "replay/main.npz")
    fig, axes = plt.subplots(3, 4, figsize=(12, 10.75), facecolor="#0a1522")
    fig.subplots_adjust(
        left=0.127, right=0.982, bottom=0.108, top=0.85, wspace=0.045, hspace=0.19
    )
    fg = "#f1f6fd"
    soft = "#b5c9de"
    accent = "#65dfcf"
    cmap = ListedColormap(COLORS)
    cmap.set_bad("#0a1522")
    cmap.set_under("#243542")
    norm = BoundaryNorm(LEVELS, cmap.N)
    fig.text(
        0.02,
        0.958,
        "How late echoes compare with radar",
        size=19,
        weight="bold",
        color=fg,
    )
    fig.text(
        0.02,
        0.928,
        f"{n} organized cases with echoes in both maps   /   Rows show the 10th, 50th and 90th percentiles of the change from current FART to profile calibration.",
        size=9,
        color=soft,
    )
    fig.text(
        0.02,
        0.902,
        "Scores use 20 dBZ in 33 km neighborhoods. Higher is better. Each disk shows the same measured radar footprint, with the inner 15 km excluded.",
        size=9,
        color=soft,
    )
    for i, (percentile, site, valid, lead, skill) in enumerate(cases):
        name = f"{site}-{valid - lead}-{lead:02d}.npz"
        stamp = datetime.fromtimestamp(valid * 3600, UTC)
        with np.load(root / "tiles/main" / name, allow_pickle=False) as a:
            fields = dict(zip(a["methods"], a["forecast"], strict=True))
            fields["reference"] = a["reference"]
        ok = np.isfinite(fields["reference"])
        mid = axes[i, 0].get_position().y0 + axes[i, 0].get_position().height * 0.5
        fig.text(
            0.022,
            mid + 0.048,
            f"{int(100 * percentile)}th",
            size=13,
            weight="bold",
            color=accent,
        )
        fig.text(
            0.022,
            mid + 0.017,
            f"{site}   F{lead:02d}",
            size=10,
            weight="bold",
            color=fg,
        )
        fig.text(0.022, mid - 0.01, stamp.strftime("%d %b %Y"), size=9, color=soft)
        fig.text(0.022, mid - 0.032, stamp.strftime("%HZ"), size=9, color=soft)
        delta = skill["soundings"] - skill["r27e"]
        fig.text(
            0.022, mid - 0.066, f"Δ {delta:+.3f}", size=10, weight="bold", color=fg
        )
        LOG.info("%s %s %.4f", name, stamp, delta)
        for j, (key, label) in enumerate(LABELS.items()):
            ax = axes[i, j]
            ax.set_axis_off()
            if i == 0:
                ax.set_title(
                    label, size=11, pad=7, color=accent if j == 1 else fg, weight="bold"
                )
            frame = np.where(ok, fields[key], np.nan)[15:114, 15:114]
            im = ax.imshow(
                frame.astype("f"), norm=norm, cmap=cmap, interpolation="nearest"
            )
            if key in skill:
                ax.text(
                    0.5,
                    -0.073,
                    f"FSS  {skill[key]:.3f}",
                    color=fg,
                    size=10,
                    ha="center",
                    transform=ax.transAxes,
                )
            else:
                ax.text(
                    0.5,
                    -0.073,
                    "Verification",
                    color=soft,
                    size=10,
                    ha="center",
                    transform=ax.transAxes,
                )
    legend = fig.add_axes((0.136, 0.046, 0.825, 0.011))
    cb = fig.colorbar(
        im,
        cax=legend,
        orientation="horizontal",
        ticks=[5, 10, 20, 30, 35, 40, 45, 50, 60, 70, 80],
    )
    cb.ax.tick_params(colors=soft, length=2, labelsize=8)
    cb.outline.set_visible(False)
    fig.text(0.023, 0.046, "dBZ", weight="bold", color=fg, size=10)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    draw(a.root, a.output)
