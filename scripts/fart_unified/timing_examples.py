"""Render a selected development example using signed forecasts and measured scans only.

Choose the three largest late two-hour increases identified by timing_stability.
Do not train on the example or change any forecast. The same observed support
is used for all of the maps at a given valid time.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest
from scripts.fart_moisture import sequence_common
from scripts.fart_moisture.following_inputs import center
from scripts.fart_moisture.following_verify import observed
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, region_preds, trio_maps, trio_score

LOG = logging.getLogger(__name__)
IMPACT = "f7fe096e12d7a7ffaa4290eb31797e821f5be27ec4a6e7cb0fe96f99ad4ab396"
CENTERED = "5ca517e5473ffd862318738462c9266e5ff9a18665a274355748ac51d07b589d"
SCANS = "2c089a50a16f8518a29a5eba915b8a34b693f193c7808c30e1206327541d701c"


def example(j: Path, entry: dict) -> tuple:
    h, s = entry["lead"], entry["site"]
    end = datetime.fromisoformat(entry["end"])
    t = int(end.timestamp() // 3600) - h
    if end.year != 2025 or not 36 <= h <= 60:
        raise ValueError("Only late development cases")
    root = j / "unified"
    base = root / "models/pairs-matched/triplets"
    reference = archive.read(base / "receipt.json", region_preds.TRIPLETS)
    label = arrays.receipt(j, "development", "outcomes", arrays.OUTCOMES["development"])
    (ss, hh), fields = arrays.read_file(root / "development/outcomes", label, t, "y")
    pairs = [(n, int(k) - 2) for n, k in zip(ss, hh, strict=True) if k >= 15]
    pos = pairs.index((s, h - 2))
    ids = slice(3 * pos, 3 * pos + 3)
    path = base / f"{t}.npz"
    if digest(path) != reference["files"][str(t)]:
        raise ValueError("Different reference maps")
    with np.load(path, allow_pickle=False) as z:
        row = trio_maps.validate(z, t, reference["method"], pairs)
    cand = archive.read(base / "centered/receipt.json", CENTERED)
    newer = trio_score.additional(base / "centered", cand, t, row)[ids]
    radar = root / "triplets/radar"
    verified = archive.read(radar / "receipt.json", SCANS)
    frames = []
    for a in [h - 2, h - 1]:
        v = observed(radar, s, t + a, center(s), a)
        if v is None or v[1] != verified["files"][f"{s}-{t + a}"]:
            raise ValueError("Radar scan mismatch")
        frames.append(v[2])
    frames.append(fields[(ss == s) & (hh == h)][0])
    y = np.where(row.mask[ids], np.stack(frames), np.nan)
    forecast = np.stack([row.b[ids], newer], axis=1)
    counts = sequence_common.compare(forecast[0], forecast[2], y[0], y[2], 20.0)[0]
    if counts[:2].tolist() != [entry["cleared"], entry["continuing"]]:
        raise ValueError("Does not reproduce the original two-hour counts")
    return y, row.b[ids], row.m[ids], newer


def picked(y: np.ndarray, old: np.ndarray, new: np.ndarray) -> tuple:
    """Common prior hits that actually cleared. Keep all selected pixels."""
    if y.shape != old.shape or y.shape != new.shape or y.shape != (3, 128, 128):
        raise ValueError("Not a matched window")
    ok = np.isfinite(y[0]) & np.isfinite(y[2])
    gone = ok & (y[0] >= 20) & (old[0] >= 20) & (new[0] >= 20) & (y[2] < 20)
    added = gone & (old[2] < 20) & (new[2] >= 20)
    if not added.any():
        raise ValueError("Missing increased trails")
    return gone, added


def focus(added: np.ndarray) -> tuple:
    if added.shape != (128, 128) or added.dtype != bool or not added.any():
        raise ValueError("No local change")
    row, col = np.where(added)
    size = min(128, max(48, int(np.ptp(row)) + 17, int(np.ptp(col)) + 17))

    def axis(a: np.ndarray) -> slice:
        b = int(np.clip((a.max() + a.min() - size + 1) // 2, 0, 128 - size))
        return slice(b, b + size)

    return axis(row), axis(col)


def describe(y: np.ndarray, old: np.ndarray, base: np.ndarray, new: np.ndarray) -> dict:
    gone, added = picked(y, old, new)
    groups = {}
    for name, z in zip(
        ("observed", "r29a", "parent", "centered"), (y, old, base, new), strict=True
    ):
        v = z[:, added]
        groups[name] = {
            "active": (v >= 20).sum(axis=1).tolist(),
            "known": np.isfinite(v).sum(axis=1).tolist(),
            "final_median": float(np.median(v[-1])),
            "final_min": float(v[-1].min()),
            "final_max": float(v[-1].max()),
        }
    return {"cleared": int(gone.sum()), "extra": int(added.sum()), "states": groups}


def draw(entry: dict, y: np.ndarray, b: np.ndarray, z: np.ndarray, path: Path) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Rectangle

    end = datetime.fromisoformat(entry["end"])
    site = "K" + entry["site"]
    _, added = picked(y, b, z)
    rows, cols = focus(added)
    place = {"KLNX": "Nebraska", "KTWX": "Kansas", "KAKQ": "Virginia"}[site]
    extent = (rows.stop - rows.start) * 3
    ink = "#132d40"
    muted = "#475e70"
    page = "#f4f7f7"
    levels = [-1000, 5, 10, 15, 20, 25, 30, 35, 40, 50, 1000]
    colors = [
        "#142632",
        "#1f435e",
        "#26638c",
        "#4a95ba",
        "#40d2b1",
        "#76e585",
        "#d6e661",
        "#ffbd54",
        "#ff7750",
        "#e8376b",
    ]
    scale = ListedColormap(colors)
    scale.set_bad("#778694")
    bounds = BoundaryNorm(levels, len(colors))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig = plt.figure(figsize=(11.6, 12.85), facecolor=page)

        def text(
            x: float,
            y: float,
            s: str,
            size: float = 10,
            color: str = ink,
            weight: str = "normal",
            align: str = "left",
        ) -> None:
            fig.text(
                x,
                y,
                s,
                ha=align,
                va="center",
                fontsize=size,
                color=color,
                fontweight=weight,
            )

        text(
            0.04,
            0.966,
            "FART     /     2025 DEVELOPMENT     /     TWO-HOUR CLEARING",
            9,
            "#236558",
            "bold",
        )
        text(0.96, 0.966, site + "    •    " + place, 10, ink, "bold", "right")
        text(0.04, 0.921, "Where the forecast brought echoes back", 23, ink, "bold")
        text(
            0.04,
            0.883,
            f"{end:%d %B %Y}   ·   {extent} km square   ·   3 km cells   ·   The white outline marks the same locations in every panel.",
            10,
            muted,
        )
        left = 0.166
        gap = 0.012
        width = (0.963 - left - 2 * gap) / 3
        height = width * 11.6 / 12.85
        top = 0.816
        pad = 0.009
        for j in range(3):
            dt = end - timedelta(hours=2 - j)
            text(
                left + (width + gap) * j + width / 2,
                top + 0.021,
                f"{dt:%H} UTC   /   F{entry['lead'] - 2 + j:02d}",
                12,
                ink,
                "bold",
                "center",
            )
        for i, (label, z0) in enumerate([("Radar", y), ("r29a", b), ("Candidate", z)]):
            lower = top - (i + 1) * height - i * pad
            text(0.04, lower + height / 2 + 0.014, label, 12, ink, "bold")
            text(
                0.04,
                lower + height / 2 - 0.009,
                ("Measured", "Live method", "Private test")[i],
                9,
                muted,
            )
            for j in range(3):
                ax = fig.add_axes((left + (width + gap) * j, lower, width, height))
                a = np.where(np.isfinite(y[j]), z0[j], np.nan)[rows, cols]
                ax.imshow(
                    a, cmap=scale, norm=bounds, interpolation="nearest", origin="upper"
                )
                cells = added[rows, cols]
                # Trace the exact square boundaries. The pixels just beyond radar
                # coverage must remain visibly separate from the counted cells.
                lines = []
                for k in (0, 1):
                    edge = np.diff(cells, axis=k, prepend=False, append=False)
                    for row, col in zip(*np.nonzero(edge), strict=True):
                        lines.append(
                            [(col - 0.5, row - 0.5), (col - 0.5 + 1 - k, row - 0.5 + k)]
                        )
                ax.add_collection(
                    LineCollection(lines, colors="#0e2937", linewidths=1.65)
                )
                ax.add_collection(
                    LineCollection(lines, colors="white", linewidths=0.95)
                )
                known = np.isfinite(a[cells])
                ax.text(
                    0.038,
                    0.955,
                    f"{int((a[cells] >= 20).sum())} of {int(known.sum())}",
                    va="top",
                    ha="left",
                    color="white",
                    fontsize=10,
                    fontweight="bold",
                    transform=ax.transAxes,
                    bbox={
                        "boxstyle": "round,pad=.32",
                        "fc": "#102334",
                        "ec": "#8ca6b8",
                        "lw": 0.6,
                        "alpha": 0.94,
                    },
                )
                ax.set_axis_off()
        key_left = 0.04
        for i, (c, label) in enumerate(
            zip(
                colors + ["#778694"],
                ["<5", "5", "10", "15", "20", "25", "30", "35", "40", "50+", "No data"],
                strict=True,
            )
        ):
            x = key_left + i * 0.077
            fig.add_artist(
                Rectangle(
                    (x, 0.065),
                    0.076,
                    0.012,
                    facecolor=c,
                    edgecolor="none",
                    transform=fig.transFigure,
                )
            )
            text(x + 0.038, 0.051, label, 9, ink, "normal", "center")
        text(0.958, 0.071, "dBZ", 9, ink, "bold", "right")
        text(
            0.04,
            0.022,
            f"Counts show outlined cells reaching 20 dBZ. We selected these {int(added.sum())} because only the candidate forecast that intensity in the last hour.",
            9,
            muted,
        )
        fig.savefig(path, dpi=145, facecolor=page)
        plt.close(fig)


def run(root: Path) -> None:
    folder = root / "unified/timing-stability"
    sample = archive.read(folder / "centered.json", IMPACT)
    for item in sample["separated"]["two_hour20"]["largest_increases"]:
        y, old, prior, new = example(root, item)
        LOG.info("%s %s", item["site"], describe(y, old, prior, new))
        path = folder / (item["site"].lower() + "-timing.png")
        draw(item, y, old, new, path)
        LOG.info("Saved %s %s", path, digest(path))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    run(ap.parse_args().root)
