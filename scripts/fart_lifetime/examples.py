"""Three consecutive forecast times with radar, chosen after the locked score.

Keep the identification rule independent of the number of wins. Use complete
primary late trajectories and rank changes across the whole three-hour path.
All measured cases, including misses, remain in the actual decision.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.fart_lifetime import issue, roster, verify, weather
from scripts.fart_moisture import following_verify, sequence_run
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
PERCENTILES = (10, 50, 90)


def rank(data: dict) -> tuple[int, list[dict]]:
    """Rank visible storms by the change in their pooled 33 km fractions score."""
    selected = data["primary"] & (data["base"] >= 36)
    paths = {}
    for i in np.flatnonzero(selected):
        key = (str(data["site"][i]), int(data["start"][i]), int(data["base"][i]))
        k = int(data["offset"][i])
        by_hour = paths.setdefault(key, {})
        if k in by_hour or not 0 <= k <= 2:
            raise ValueError("Invalid case timing")
        by_hour[k] = i
    results = []
    for (site, start, base), rows in sorted(paths.items()):
        if len(rows) != 3:
            continue
        indices = [rows[t] for t in range(3)]
        scores = data["scores"][indices, :, 1]
        visible = (data["system"][indices] >= 100) & (scores[:, :, 2] >= 100).all(
            axis=1
        )
        if not visible.any() or not data["edits"][indices, :, 0].any():
            continue
        num, den = scores[:, :, 4:6].sum(axis=0).T
        if (den <= 0).any():
            continue
        ref, test = num / den
        results.append(
            {
                "site": site,
                "start": start,
                "base": base,
                "r29": float(ref),
                "candidate": float(test),
                "change": float(test - ref),
            }
        )
    results.sort(key=lambda item: item["change"])
    n = len(results)
    if n < 10:
        raise ValueError("Too few complete visible storms")
    return n, [
        results[round((n - 1) * p / 100)] | {"percentile": p} for p in PERCENTILES
    ]


def extract(folder: Path, digest: str, dest: Path) -> None:
    """Read three cases only after the forecast, comparison and recount agree."""
    sample, scores = folder / "sample", folder / "decision"
    decision = verify.checked(scores / "decision.json", digest)
    audit = json.loads((scores / "audit.json").read_bytes())
    if audit["decision"] != digest or audit["maps"] != decision["compared"]:
        raise ValueError("Missing independent confirmation")
    registration = verify.checked(sample / "lock.json", decision["lock"])
    info, files = verify.forecast(sample, registration["issued"])
    if verify.registration(registration["issued"], info) != registration:
        raise ValueError("Different forecast version")
    path = scores / "pairs.npz"
    if sha(path) != decision["scores"]:
        raise ValueError("Incorrect scores")
    with np.load(path, allow_pickle=False) as f:
        if str(f["lock"]) != decision["lock"]:
            raise ValueError("Different comparison")
        total, chosen = rank(
            {
                k: f[k]
                for k in (
                    "primary",
                    "base",
                    "start",
                    "site",
                    "offset",
                    "system",
                    "scores",
                    "edits",
                )
            }
        )
    found = verify.availability(sample)
    plan = roster.order(sample)
    indices = {
        (s, j["issue"] + j["base"], j["base"]): i for i, (s, j, _) in enumerate(plan)
    }
    panels = []
    for case in chosen:
        site, stamp, base = (case[k] for k in ("site", "start", "base"))
        i = indices[site, stamp, base]
        j = i - i % weather.BATCH
        name = weather.filename(j)
        cases = issue.read(
            sample / "issued" / name,
            plan[j : j + weather.BATCH],
            sequence_run.digest(info),
            files[name],
        )
        hours = []
        for offset, row in enumerate(cases[i - j]):
            scan = following_verify.observed(
                sample, site, stamp + offset, tuple(row["at"].tolist()), 13 + offset
            )
            if scan is None or scan[1] != found.get(f"{site}-{stamp + offset}"):
                raise ValueError("Radar verification failed")
            radar = scan[2]
            pair = np.where(np.isfinite(radar), row["maps"], np.nan)
            hours.append(np.concatenate([pair, radar[None, :, :]], axis=0))
        panels.append(np.stack(hours))
    metadata = {"decision": digest, "eligible": total, "chosen": chosen}
    with dest.open("xb") as f:
        np.savez_compressed(
            f, meta=json.dumps(metadata, sort_keys=True), maps=np.stack(panels)
        )
    LOG.info("Examples %s · %s", metadata, sha(dest))


def draw(source: Path, digest: str, dest: Path) -> None:
    """Place the same radar mask over all methods at each time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    from scripts.fart_moisture.maps import COLORS, LEVELS

    if sha(source) != digest:
        raise ValueError("Unexpected case selection")
    with np.load(source, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        panels = f["maps"]
    if panels.shape != (3, 3, 3, 128, 128) or not np.all(
        np.isfinite(panels) == np.isfinite(panels[:, :, :1])
    ):
        raise ValueError("Unmatched maps")
    pale, dim, bright, base, missing = (
        "#f3f8ff",
        "#afc4db",
        "#62dbc2",
        "#0d1928",
        "#263349",
    )
    cm = ListedColormap(COLORS)
    cm.set_under("#08121d")
    cm.set_over(COLORS[-1])
    cm.set_bad(missing)
    norm = BoundaryNorm(LEVELS, cm.N)
    for item, cube in zip(meta["chosen"], panels, strict=True):
        p = item["percentile"]
        fig, axes = plt.subplots(3, 3, figsize=(10.8, 10.9), facecolor=base)
        fig.subplots_adjust(
            left=0.141, right=0.979, bottom=0.104, top=0.843, hspace=0.045, wspace=0.036
        )
        fig.text(
            0.036,
            0.957,
            "FART    /    ECHO DEVELOPMENT     •     3 KM",
            color=bright,
            fontsize=11,
            weight="bold",
        )
        label = f"{item['site']} radar   ·   {p}th percentile of placement change"
        fig.text(0.036, 0.915, label, color=pale, fontsize=19, weight="bold")
        score = f"20 dBZ score in 33 km squares     r29   {item['r29']:.3f}      Trial   {item['candidate']:.3f}      Change   {item['change']:+.3f}"
        fig.text(0.036, 0.883, score, color=dim, fontsize=12)
        for i in range(3):
            for j in range(3):
                ax = axes[i, j]
                ax.imshow(cube[i, j], interpolation="nearest", cmap=cm, norm=norm)
                ax.set_axis_off()
                if i == 0:
                    ax.set_title(
                        ("FART r29", "Growth and clearing", "Observed radar")[j],
                        color=pale,
                        fontsize=12,
                        weight="bold",
                        pad=7,
                    )
                if j == 0:
                    moment = datetime.fromtimestamp((item["start"] + i) * 3600, UTC)
                    ax.text(
                        -0.063,
                        0.55,
                        f"F{item['base'] + i:02d}",
                        va="center",
                        ha="right",
                        color=bright,
                        fontsize=14,
                        weight="bold",
                        transform=ax.transAxes,
                    )
                    ax.text(
                        -0.063,
                        0.414,
                        moment.strftime("%b %d\n%HZ"),
                        va="center",
                        ha="right",
                        color=dim,
                        fontsize=11,
                        transform=ax.transAxes,
                    )
        cb = fig.colorbar(
            axes[0, 0].images[0],
            cax=fig.add_axes([0.154, 0.068, 0.65, 0.014]),
            orientation="horizontal",
            ticks=[5, 10, 20, 30, 40, 50, 60, 70, 80],
        )
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=dim, length=0, labelsize=9)
        fig.text(0.094, 0.07, "dBZ", color=dim, fontsize=10)
        fig.legend(
            handles=[Patch(facecolor=missing, label="No data")],
            loc="center right",
            bbox_to_anchor=(0.966, 0.072),
            labelcolor=dim,
            frameon=False,
            fontsize=10,
        )
        caption = f"384 km square   •   UTC, 2026   •   Matched radar coverage   •   Selected from {meta['eligible']:,} visible three-hour sequences"
        fig.text(0.5, 0.014, caption, ha="center", color=dim, fontsize=10)
        fig.savefig(dest / f"fart-lifetime-{p}-20261227.png", dpi=128)
        plt.close(fig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "draw"))
    parser.add_argument("source", type=Path)
    parser.add_argument("digest")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    (extract if args.step == "extract" else draw)(args.source, args.digest, args.out)
