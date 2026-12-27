"""Plot three fixed quantiles of paired changes, using the sealed numerical grids.

These are illustrations of organized weather where both versions predicted
echoes. The full decision includes missed storms and dry weather as well.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_moisture import following_archive as af
from scripts.fart_moisture import following_verify as verify
from scripts.fart_moisture import metrics
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
PERCENTILES = (10, 50, 90)
BOTH = (verify.REFERENCE, verify.CANDIDATE)


def select(x: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """Rank cases with substantial echoes on both sides by change in 33 km FSS."""
    score = x["scores"][:, BOTH, 1]
    keep = (
        (x["lead"] - x["offset"] >= 36)
        & (x["size"][:, 0] >= 112)
        & (score[:, :, 2] >= 100).all(axis=1)
        & (score[:, :, 5] > 0).all(axis=1)
    )
    rows = np.flatnonzero(keep)
    if len(rows) < 3:
        raise ValueError("Too few eligible storms for illustrations")
    fss = score[rows, :, 4] / score[rows, :, 5]
    rank = np.argsort(fss[:, 1] - fss[:, 0], kind="stable")
    chosen = rank[np.rint((len(rank) - 1) * np.asarray(PERCENTILES) / 100).astype(int)]
    return rows[chosen], fss[chosen], len(rows)


def examples(folder: Path) -> tuple[list, int]:
    summary = json.loads((folder / "summary.json").read_bytes())
    source = folder / "verified.npz"
    if summary["scores"] != sha(source):
        raise ValueError("Scores changed")
    with np.load(source, allow_pickle=False) as data:
        info = json.loads(str(data["info"]))
        x = {k: data[k] for k in ("scores", "lead", "offset", "size", "name", "valid")}
    lock = summary["registration"]
    files = verify.complete(folder / "issued/complete.json", lock, summary["forecasts"])
    plan = af.episode_cache.roster(folder, "future")
    indices = {
        (s, j["valid"] - n + 1, j["lead"] - n + 1): i
        for i, (s, j, n) in enumerate(plan)
    }
    choices, score, count = select(x)
    out = []
    for row, values in zip(choices, score, strict=True):
        site = str(x["name"][row])
        valid, lead, offset = (int(x[k][row]) for k in ("valid", "lead", "offset"))
        i = indices[site, valid - offset, lead - offset]
        b = i - i % af.BATCH
        saved = verify.load(folder / "issued", b, plan[b : b + af.BATCH], files, lock)
        item = saved[(i - b) * af.WINDOW + offset]
        obs = verify.observed(
            folder, site, valid, tuple(item["at"].tolist()), 13 + offset
        )
        if obs is None or obs[1] != info["available"][f"{site}-{valid}"]:
            raise ValueError("Radar observation changed")
        y = obs[2]
        fields = item["maps"][list(BOTH)]
        match = metrics.Match(y, fields[0])
        check = np.stack([match.score(f) for f in fields])
        np.testing.assert_allclose(
            check, x["scores"][row, list(BOTH)], rtol=1e-10, atol=1e-10
        )
        masked = np.where(np.isfinite(y), np.stack([*fields, y]), np.nan)
        out.append((site, valid, lead, values, masked))
    return out, count


def draw(folder: Path, out: Path) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Rectangle

    from scripts.fart_moisture import maps

    rows, count = examples(folder)
    ink, muted = "#eaf2f7", "#b2c4d5"
    empty, unknown = "#102331", "#344956"
    colors = ListedColormap(maps.COLORS[3:])
    colors.set_under(empty)
    colors.set_bad(unknown)
    norm = BoundaryNorm(maps.LEVELS[3:], colors.N, clip=False)
    fig = plt.figure(figsize=(11, 11.7), facecolor="#081520")

    def label(
        x: float,
        y: float,
        t: str,
        size: int = 11,
        c: str = ink,
        weight: str = "normal",
        align: str = "left",
    ) -> None:
        fig.text(x, y, t, ha=align, va="center", color=c, fontsize=size, weight=weight)

    label(0.025, 0.963, "Where did FART place the echoes?", 21, ink, "bold")
    label(
        0.026,
        0.925,
        "Composite reflectivity at 20 dBZ and above   /   3 km grid   /   Same radar coverage in each row",
        11,
        muted,
    )
    for i, title in enumerate(("Current FART", "Trial", "Observed radar")):
        label(0.359 + 0.25 * i, 0.881, title, 13, ink, "bold", "center")
    for j, (site, valid, lead, scores, fields) in enumerate(rows):
        y = 0.634 - 0.241 * j
        label(0.025, y + 0.190, f"{site}  ·  F{lead:02d}", 14, ink, "bold")
        label(0.025, y + 0.161, instant(valid).strftime("%d %b %Y  %HZ"), 10, muted)
        label(0.025, y + 0.117, "33 km score", 10, muted)
        label(0.025, y + 0.091, f"{scores[0]:.3f}  →  {scores[1]:.3f}", 13, ink, "bold")
        label(0.025, y + 0.052, f"{PERCENTILES[j]}th percentile", 10, muted)
        label(0.025, y + 0.032, "of score change", 10, muted)
        for i, f in enumerate(fields):
            a = fig.add_axes((0.239 + 0.25 * i, y, 0.24, 0.226))
            im = a.imshow(
                f[10:118, 10:118],
                cmap=colors,
                norm=norm,
                interpolation="nearest",
                origin="upper",
            )
            a.set_axis_off()
    cb = fig.colorbar(
        im,
        cax=fig.add_axes((0.026, 0.110, 0.507, 0.013)),
        orientation="horizontal",
        ticks=range(20, 81, 10),
    )
    cb.ax.tick_params(colors=muted, labelsize=9, length=0)
    cb.outline.set_visible(False)
    label(0.55, 0.116, "dBZ", 10, ink)
    for x, c, t in ((0.61, empty, "Below 20 dBZ"), (0.80, unknown, "Unscored")):
        fig.add_artist(
            Rectangle(
                (x, 0.107),
                0.019,
                0.018,
                facecolor=c,
                edgecolor=muted,
                lw=0.6,
                transform=fig.transFigure,
            )
        )
        label(x + 0.028, 0.116, t, 10, ink)
    label(
        0.025,
        0.060,
        f"Selected by rank from {count:,} organized cases with ≥100 echo cells in both forecasts at F36–38, F48–50 or F58–60.",
        10,
        muted,
    )
    label(
        0.025,
        0.035,
        "The full test includes missed storms and dry sites. Gray areas fall outside usable data for that scan.",
        10,
        muted,
    )
    fig.savefig(out, dpi=135, metadata={"Software": "WX Viewer"})
    plt.close(fig)
    LOG.info("Saved %s from %d comparable site hours", out, count)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    draw(args.folder, args.out)
