"""Plot representative sealed site comparisons selected by fixed score quantiles."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from scripts.fart_moisture import metrics, samples
from scripts.fart_moisture import sequence_common as common
from scripts.fart_moisture import sequence_run as run
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.maps import COLORS, LEVELS

ARMS = ("r27e", "soundings", "candidate")
LABELS = ("Current FART", "Profile calibration", "New echoes", "Observed radar")


def select(base: Path) -> tuple:
    """A visible organized event in both forecasts. Scores in the paper include every case."""
    scores = base / "scores.npz"
    if sha(scores) != common.SCORES:
        raise ValueError("Unknown comparison")
    with np.load(scores, allow_pickle=False) as f:
        methods = [run.METHODS.index(k) for k in ARMS]
        values = f["scores"][:, methods, 1, :]
        use = (
            (f["leads"] >= 36)
            & (f["largest"] >= 100)
            & (values[:, 0, 2] >= 100)
            & (values[:, 2, 2] >= 100)
        )
    all_scores = metrics.scores(values)[..., 0]
    changes = all_scores[:, 2] - all_scores[:, 0]
    ix = np.flatnonzero(use & np.isfinite(changes))
    if len(ix) < 10:
        raise ValueError("Not enough visible maps")
    order = ix[np.argsort(changes[ix], kind="stable")]
    return len(order), [
        (p, i, all_scores[i])
        for p in (10, 50, 90)
        for i in [order[round((len(ix) - 1) * p / 100)]]
    ]


def draw(root: Path, dest: Path) -> None:
    size, chosen = select(root)
    groups, paths = run.roster(root)
    receipts = json.loads((root / "issued/complete.json").read_bytes())["files"]
    fg = "#f4f8fb"
    dim = "#aec5db"
    accent = "#64dfbe"
    fig, axes = plt.subplots(3, 4, figsize=(11.8, 10.25), facecolor="#091723")
    fig.subplots_adjust(
        left=0.136, right=0.985, top=0.853, bottom=0.105, hspace=0.19, wspace=0.03
    )
    fig.text(
        0.024,
        0.95,
        "Late reflectivity compared with radar",
        size=20,
        color=fg,
        weight="bold",
    )
    fig.text(
        0.024,
        0.917,
        f"Three examples from {size} organized events with visible forecasts at hours 36–60. Rows are ranked by change in score.",
        size=10,
        color=dim,
    )
    fig.text(
        0.024,
        0.893,
        "The fractions skill score uses 20 dBZ echoes in 33 km neighborhoods. Each panel covers the same observed part of the radar scan.",
        size=9,
        color=dim,
    )
    cmap = ListedColormap(COLORS)
    cmap.set_bad("#091723")
    cmap.set_under("#263b4c")
    norm = BoundaryNorm(LEVELS, cmap.N)
    index = []
    for start in range(0, len(groups), run.GROUP):
        part = [
            (name, job) for g in groups[start : start + run.GROUP] for name, job in g
        ]
        index.extend([(start, i, name, job) for i, (name, job) in enumerate(part)])
    for r, (q, i, scores) in enumerate(chosen):
        start, pos, name, job = index[i]
        file = root / "issued" / f"b{start:04d}.npz"
        if sha(file) != receipts[file.name]:
            raise ValueError("Altered predictions")
        with np.load(file, allow_pickle=False) as f:
            at = f["at"][pos]
            fields = list(f["maps"][pos, [run.METHODS.index(k) for k in ARMS]])
        site = paths[(name, job["issue"], job["lead"])].copy()
        site["path"] = str((root / "observed" / name / f"{job['valid']}.npz").resolve())
        obs = samples.observed(job, site, at)
        fields.append(obs)
        stamp = datetime.fromtimestamp(job["valid"] * 3600, UTC)
        middle = axes[r, 0].get_position().y0 + axes[r, 0].get_position().height * 0.5
        for y, label, color, sz in [
            (0.052, f"{q}th percentile", accent, 10),
            (0.021, f"{name}   F{job['lead']:02d}", fg, 11),
            (-0.008, stamp.strftime("%d %b %Y"), dim, 9),
            (-0.031, stamp.strftime("%HZ"), dim, 9),
            (-0.067, f"Δ {scores[2] - scores[0]:+.3f}", fg, 10),
        ]:
            fig.text(
                0.024,
                middle + y,
                label,
                color=color,
                size=sz,
                weight="bold" if color != dim else "normal",
            )
        for k, field in enumerate(fields):
            ax = axes[r, k]
            ax.set_axis_off()
            if r == 0:
                ax.set_title(
                    LABELS[k], color=accent if k == 2 else fg, size=11, weight="bold"
                )
            shown = np.where(np.isfinite(obs), field, np.nan)[15:114, 15:114]
            im = ax.imshow(
                shown.astype(float), cmap=cmap, norm=norm, interpolation="nearest"
            )
            caption = (
                ("FSS  " + (f"{scores[k]:.3f}" if np.isfinite(scores[k]) else "—"))
                if k < 3
                else "NEXRAD Level II"
            )
            ax.text(
                0.5,
                -0.069,
                caption,
                color=dim if k == 3 else fg,
                size=9.5,
                ha="center",
                transform=ax.transAxes,
            )
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.137, 0.044, 0.836, 0.013]),
        orientation="horizontal",
        ticks=[5, 10, 20, 30, 35, 40, 45, 50, 60, 70, 80],
    )
    bar.ax.tick_params(colors=dim, length=2, labelsize=8)
    bar.outline.set_visible(False)
    fig.text(0.024, 0.045, "dBZ", weight="bold", color=fg, size=10)
    dest.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(dest, dpi=111)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    draw(args.root, args.output)
