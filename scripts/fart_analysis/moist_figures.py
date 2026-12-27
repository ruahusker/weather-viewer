"""Draw the sealed nearby-echo examples and the separate M1 timing envelope."""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch

from scripts.fart_analysis.calendar import digest
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture.following_inputs import center
from scripts.fart_moisture.maps import lines

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG = logging.getLogger(__name__)
DARK = "#0c1725"
OFF = "#f0f6fc"
DIM = "#adbed2"
WATER = "#4ad9bc"
GRAY = "#32455d"
WARM = "#ffca7b"
EXAMPLES = "82886d5a918bc1b60b2bfbbb0e549363935f7d290c28fd5ede369d609da0d64b"
CYCLES = "6cfdbe0a75fc4f95b6cb8471864fdc27cebe8c1c006f5ce1df63d5c62213642b"


def nearby(root: Path, dest: Path) -> None:
    path = root / "moist/context/examples"
    record = read(path / "report.json")
    if (
        digest(path / "report.json") != EXAMPLES
        or digest(path / "fields.npz") != record["fields"]
    ):
        raise ValueError("Unexpected cases")
    data = np.load(path / "fields.npz", allow_pickle=False)
    fig = plt.figure(figsize=(12.5, 10.8), facecolor=DARK)

    def label(
        x: float,
        y: float,
        message: str,
        size: float,
        color: str = OFF,
        heavy: bool = False,
        align: str = "left",
    ) -> None:
        fig.text(
            x,
            y,
            message,
            color=color,
            fontsize=size,
            weight="bold" if heavy else "normal",
            ha=align,
            va="center",
        )

    label(0.031, 0.958, "Can FART tell when echoes will be nearby?", 22, OFF, True)
    label(
        0.031,
        0.919,
        "At least 20 dBZ within 30 km at the forecast hour   /   2025 development sample   /   15 km between points",
        11,
        DIM,
    )
    columns = [0.267, 0.509, 0.751]
    for x, name in zip(
        columns,
        ("From the r29 map", "Before drawing echoes", "Measured by radar"),
        strict=True,
    ):
        label(x + 0.105, 0.862, name, 12.2, OFF, True, "center")
    colors = LinearSegmentedColormap.from_list(
        "chance", ["#1c2d47", "#385595", "#1385ac", "#26c0b4", "#eada6d", "#ff936f"]
    )
    status = ListedColormap([GRAY, WATER])
    notes = ["Worse", "Near the median", "Better"]
    locations = ["Western Arkansas", "South Carolina coast", "Northern Michigan"]
    for row, case in enumerate(record["cases"]):
        q = case["percentile"]
        mask = data[f"valid{q}"]
        p = data[f"p{q}"]
        truth = data[f"event{q}"]
        a, b = center(case["site"])
        y = 0.724 - row * 0.243
        label(0.031, y + 0.084, locations[row], 12, OFF, True)
        label(0.031, y + 0.054, f"K{case['site']}    /    F{case['lead']:02d}", 11, DIM)
        dt = datetime.fromtimestamp(case["valid"] * 3600, UTC)
        label(0.031, y + 0.030, dt.strftime("%b %d, %Y   %HZ"), 10, DIM)
        label(0.031, y - 0.018, notes[row], 11.4, (WARM, DIM, WATER)[row], True)
        label(0.031, y - 0.044, f"{q}th percentile of gain", 10, DIM)
        label(
            0.031,
            y - 0.078,
            f"Error   {case['brier'][0]:.3f}   →   {case['brier'][1]:.3f}",
            10.3,
            OFF,
        )
        for j, x in enumerate(columns):
            ax = fig.add_axes([x, y - 0.084, 0.21, 0.204], facecolor="#112034")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            color = colors if j < 2 else status
            z = p[..., j] if j < 2 else truth
            positions = np.arange(-12, 13) * 5
            xp, yp = np.meshgrid(b + positions, a + positions)
            ax.scatter(
                xp[mask],
                yp[mask],
                c=z[mask],
                s=54,
                marker="s",
                edgecolor="none",
                vmin=0,
                vmax=1,
                cmap=color,
            )
            ax.add_collection(
                LineCollection(lines(), colors="#e2ebfa", linewidths=0.7, alpha=0.46)
            )
            ax.set_xlim(b - 46, b + 46)
            ax.set_ylim(a + 46, a - 46)
            ax.set_aspect("equal")
            mean = z[mask].mean()
            label(
                x + 0.105,
                y - 0.102,
                f"{mean:.0%}  "
                + ("mean chance" if j < 2 else "of points with nearby echoes"),
                9.2,
                DIM,
                False,
                "center",
            )
    label(0.031, 0.101, "Forecast probability", 10.2, OFF, True)
    bar = fig.add_axes([0.267, 0.092, 0.452, 0.018])
    bar.imshow(
        np.linspace(0, 1, 256)[None], cmap=colors, aspect="auto", extent=(0, 100, 0, 1)
    )
    bar.set_yticks([])
    bar.set_xticks(
        [0, 20, 40, 60, 80, 100], labels=[f"{i}%" for i in range(0, 101, 20)]
    )
    bar.tick_params(colors=DIM, labelsize=9, length=0, pad=4)
    for sp in bar.spines.values():
        sp.set_visible(False)
    fig.legend(
        handles=[Patch(color=GRAY, label="No"), Patch(color=WATER, label="Yes")],
        loc="center",
        bbox_to_anchor=(0.856, 0.096),
        ncol=2,
        frameon=False,
        labelcolor=OFF,
        handlelength=1,
        fontsize=10,
    )
    label(
        0.031,
        0.038,
        f"Cases ranked by the reduction in Brier error across {record['eligible']:,} mixed-weather scans. Lower error is better. Blank areas lack sufficient radar coverage.",
        9.6,
        DIM,
    )
    fig.savefig(dest, facecolor=DARK, dpi=136)
    plt.close(fig)
    data.close()
    LOG.info("Figure %s", digest(dest))


def timing(root: Path, dest: Path) -> None:
    """Show when national guidance would be available against five publication cycles."""
    from scripts.fart_analysis.moist_timing import HOURS, windows

    base = root / "moist"
    cycles = base / "cycles.json"
    if digest(cycles) != CYCLES:
        raise ValueError("Unexpected render times")
    rows = read(cycles)["seconds"].values()
    low, high = (
        np.stack([windows(np.array(r["reflectivity_after_air"])) for r in rows], axis=1)
        / 60
    )
    fig = plt.figure(figsize=(11, 6.5), facecolor=DARK)
    fig.text(
        0.055,
        0.925,
        "Can the M1 get ahead of the echo maps?",
        color=OFF,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.055,
        0.87,
        "National forecast through hour 60    /    5 recent Vibe cycles    /    240 timing checks",
        color=DIM,
        fontsize=11,
    )
    ax = fig.add_axes([0.095, 0.21, 0.65, 0.59], facecolor=DARK)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRAY, lw=0.65)
    ax.fill_between(HOURS, low.min(0), high.max(0), color="#556781", alpha=0.65)
    for edge in (low.min(0), high.max(0)):
        ax.plot(HOURS, edge, color=DIM, lw=0.95)
    fig.text(0.772, 0.805, "Ready before use", fontsize=11.5, color=OFF, weight="bold")
    fig.text(0.772, 0.768, "Conservative count", fontsize=9.5, color=DIM)
    for i, (tag, label, color) in enumerate(
        (
            ("deep6", "6 km   ·   24 layers", WARM),
            ("plume6", "6 km   ·   12 layers", WATER),
            ("plume12", "12 km   ·   12 layers", "#94b7ff"),
        )
    ):
        path = base / tag
        report = read(path / "timing.json")
        if (
            report["source"] != digest(path / "summary.json")
            or report["cycles"] != CYCLES
        ):
            raise ValueError("Timeline mismatch")
        mode = report["test"]["stream"]
        times = np.array([v["total_s"] for v in read(path / "summary.json")["hours"]])
        y = (
            times[np.asarray(HOURS) - 1]
            + mode["initial_seconds"]
            + mode["dispatch_seconds"]
        ) / 60
        ax.plot(HOURS, y, color=color, lw=2.8)
        ax.scatter([60], [y[-1]], s=34, color=color, zorder=5)
        ready = sum(v["ready_by_lower_bound"] for v in mode["sample"].values())
        late = sum(v["later_than_upper_bound"] for v in mode["sample"].values())
        if ready != np.sum(y <= low) or late != np.sum(y > high):
            raise ValueError("Counts differ")
        top = 0.671 - i * 0.175
        fig.text(0.772, top, label, fontsize=11, color=color, weight="bold")
        fig.text(
            0.772, top - 0.054, f"{ready} of 240", fontsize=15, color=OFF, weight="bold"
        )
        fig.text(
            0.772,
            top - 0.095,
            f"{late} late, {240 - late - ready} uncertain",
            fontsize=9.5,
            color=DIM,
        )
    ax.set_xlim(12, 61)
    ax.set_ylim(0, 50)
    ax.set_xticks([13, 18, 24, 30, 36, 42, 48, 54, 60])
    ax.tick_params(colors=DIM, length=0, pad=6)
    ax.set_xlabel("Forecast hour", color=OFF, fontsize=11, labelpad=7)
    ax.set_ylabel(
        "Minutes since profile preparation", color=OFF, fontsize=11, labelpad=8
    )
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(
        0.055,
        0.067,
        "Shaded area shows the range of possible times when FART needed each map input on Dec 27, 17–21 UTC.",
        color=DIM,
        fontsize=9.6,
    )
    fig.text(
        0.055,
        0.033,
        "Lines use measured June-case runtimes with 15 seconds for startup and 1 second per parallel transfer. Lower is earlier.",
        color=DIM,
        fontsize=9.6,
    )
    fig.savefig(dest, facecolor=DARK, dpi=138)
    plt.close(fig)
    LOG.info("Timing figure %s", digest(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    (timing if args.timing else nearby)(args.root, args.output)
