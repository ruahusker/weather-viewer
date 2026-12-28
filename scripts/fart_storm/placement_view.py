"""Build a self-contained, offline storm timing and placement comparison."""

from __future__ import annotations

import argparse
import base64
import json
import logging
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, box, shape

from pipeline.plains import extended_grid as grid
from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import archive, cases, clock_replay, phase, placement_run
from scripts.fart_storm import displacement as d
from scripts.fart_storm import placement_report as report

LOG = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_suffix(".html")
REPORT = REPO / "docs/fart-storm-placement-20261228.json"
ORDER = ("late", "missing", "early", "displaced", "on_time", "false")
CLOCK = "4ce093b1f428e53301a4943e62c94949c7d3651b63a6ea34298ac46167878d05"


def select(data: dict, ticks: list) -> list:
    """Upper median by observed area in each illustrative category, or forecast area for false alarms."""
    groups = {k: [] for k in ORDER}
    for t in ticks:
        a = data["phase"][t]
        gauges = data["gauge"][t]["gauges"]
        pos = data["base"][t]
        for j in np.flatnonzero((a["r6_k"] == 1) & (a["r6_lead"] >= 36)):
            i = int(a["r6_row"][j])
            b = int(np.flatnonzero((pos["row"] == i) & (pos["k"] == 1))[0])
            hours = a["r6_scores"][j]
            wet, pred = map(int, hours[6, 1:3])
            fss = hours[:, 4] / np.maximum(hours[:, 5], 1.0e-8)
            peak = int(fss.argmax() - 6)
            angles = pos["angles"][b]
            s = angles[:, 0] / np.maximum(angles[:, 1], 1.0e-8)
            confirmed = gauges[
                (gauges[:, 2] == i)
                & (gauges[:, 4] == 1)
                & (gauges[:, 5] >= 0.01)
                & (gauges[:, 7] >= 20)
            ]
            large = a["r6_system"][j] >= 121
            categories = {
                "missing": large
                and len(confirmed) > 0
                and a["r6_support"][j, 0, 4] == wet
                and a["r6_opportunity"][j, 3, 4] == wet,
                "on_time": large and fss[6] > 0.45 and peak == 0,
                "displaced": large and pred >= 121 and s.max() - s[0] > 0.12,
                "early": large and peak <= -2 and fss.max() - fss[6] > 0.15,
                "late": large and peak >= 2 and fss.max() - fss[6] > 0.15,
                "false": wet == 0 and pred >= 121,
            }
            for tag, eligible in categories.items():
                if eligible:
                    groups[tag].append((pred if tag == "false" else wet, t, i, j, b))
    records = []
    for tag, items in groups.items():
        if not items:
            raise ValueError(f"Missing example for {tag}")
        _, t, i, j, b = sorted(items)[len(items) // 2]
        records.append((tag, len(items), t, i, j, b))
    return records


def encode(a: np.ndarray) -> str:
    """Simple byte runs. Echo values use half-dBZ bins, preserving all thresholds."""
    if a.dtype != np.uint8:
        raise ValueError("Expected bytes")
    x = a.ravel()
    # Split long runs at most every 255 samples, including all-clear maps.
    cuts = np.union1d(
        np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1, len(x)],
        np.arange(255, len(x), 255),
    )
    pairs = np.column_stack((x[cuts[:-1]], np.diff(cuts))).astype("u1")
    if not np.array_equal(np.repeat(pairs[:, 0], pairs[:, 1]), x):
        raise ValueError("Invalid compression")
    return base64.b64encode(pairs.tobytes()).decode("ascii")


def values(x: np.ndarray) -> np.ndarray:
    return np.where(~np.isfinite(x), 255, np.clip(np.floor(x * 2), 0, 254)).astype("u1")


def linework(at: tuple) -> list:
    """Clip the viewer's own state and coastline layers to the 384 km tile."""
    domain = box(0, 0, 128, 128)
    lines = []
    for name in ("states", "coastline", "lakes"):
        path = REPO / "web/static" / f"boundaries_{name}.json"
        for raw in json.loads(path.read_text())["features"]:
            geom = shape(raw["geometry"])
            if geom.geom_type in ("Polygon", "MultiPolygon"):
                geom = geom.boundary
            for line in getattr(geom, "geoms", [geom]):
                if not isinstance(line, LineString):
                    continue
                x, y = grid.transform().transform(*np.asarray(line.coords).T[:2])
                path = LineString(
                    np.column_stack(
                        [
                            (x - grid.LEFT) / grid.SPACING - at[1] + 64,
                            (grid.TOP - y) / grid.SPACING - at[0] + 64,
                        ]
                    )
                )
                if not path.intersects(domain):
                    continue
                clip = path.intersection(domain)
                for part in getattr(clip, "geoms", [clip]):
                    if isinstance(part, LineString) and part.length > 0.1:
                        lines.append(
                            np.asarray(part.simplify(0.12).coords).round(2).tolist()
                        )
    return lines


def example(
    root: Path, info: dict, data: dict, inputs: list, clock: dict, key: tuple
) -> dict:
    from pipeline.radar.config import NEXRAD_SITES

    tag, n, t, i, j, b = key
    site, start = cases.pairs(info, t)[i]
    h = int(start) + 1
    at = tuple(info["centers"][site])
    checks = []
    for parent, receipt, name in inputs:
        f = parent / f"{t}.npz"
        if digest(f) != receipt["files"][str(t)]:
            raise ValueError("Changed example")
        with np.load(f, allow_pickle=False) as z:
            archive.aligned(z, info, t, receipt["method"])
            checks.append(z[name][i])
    base, obs, dry = checks
    extra = phase.load(root, info, t, clock)[i]
    x = phase.seq({0: base, **{k: v[0] for k, v in extra.items()}}, 1, 6)
    allowed = phase.seq({0: ~dry, **{k: v[1] for k, v in extra.items()}}, 1, 6)
    y = obs[1]
    mask = np.isfinite(y)
    truth = values(y)
    fields = values(x)
    measured = (truth >= 40) & (truth != 255)
    scores = np.stack([d.counts(measured, p >= 40, mask) for p in fields])
    if not np.allclose(scores, data["phase"][t]["r6_scores"][j], rtol=0, atol=1.0e-9):
        raise ValueError("Display changed a time score")
    transform = d.projection(at)
    shift = d.Shift.make(mask, np.ones_like(mask), transform)
    angles = shift.score(measured, fields[6] >= 40)
    if not np.allclose(angles, data["base"][t]["angles"][b], rtol=0, atol=1.0e-9):
        raise ValueError("Display changed a position score")
    centers = np.zeros(mask.size, "u1")
    centers[shift.target] = 1
    gauges = data["gauge"][t]["gauges"]
    confirmed = gauges[
        (gauges[:, 2] == i)
        & (gauges[:, 4] == 1)
        & (gauges[:, 5] >= 0.01)
        & (gauges[:, 7] >= 20)
    ]
    loc = NEXRAD_SITES["K" + site]

    def ratios(a: np.ndarray) -> list:
        return [round(float(p / q), 6) if q > 0 else None for p, q in a]

    return {
        "type": tag,
        "eligible": n,
        "t": int(t),
        "lead": h,
        "radar": "K" + site,
        "place": f"{loc['name']}, {loc['state']}",
        "issue": instant(t).strftime("%b %d, %Y · %HZ"),
        "hour": instant(t + h).strftime("%b %d · %HZ"),
        "time": ratios(scores[:, 4:]),
        "position": ratios(angles[:, :2]),
        "offset": np.rint(np.asarray(d.POSITIONS) @ transform.T).astype(int).tolist(),
        "gauges": len(confirmed),
        "north": transform[:, 1].tolist(),
        "lines": linework(at),
        "data": encode(
            np.concatenate(
                [
                    truth[None],
                    fields,
                    allowed.astype("u1"),
                    centers.reshape(1, 128, 128),
                ]
            )
        ),
    }


def build(root: Path, destination: Path) -> None:
    from pipeline.palettes import reflectivity_table

    summary = archive.read(REPORT)
    if (
        summary["code"] != digest(Path(report.__file__))
        or summary["pins"] != report.PINS
        or summary["analysis"]["phase"]["clock"] != CLOCK
    ):
        raise ValueError("Stale report")
    info = cases.load(root, "fit", clock_replay.PLAN)
    data, _, ticks, _ = report.assemble(root)
    archive_root = clock_replay.path(root).parent.parent
    inputs = []
    for kind, pin, field in (
        ("control", clock_replay.CONTROL, "base"),
        ("labels", placement_run.LABELS, "y"),
        ("control", clock_replay.CONTROL, "dry"),
    ):
        path = archive_root / kind
        inputs.append((path, archive.read(path / "receipt.json", pin), field))
    clock = phase.source(root, CLOCK, info)
    examples = [
        example(root, info, data, inputs, clock, k) for k in select(data, ticks)
    ]
    bounds, colors = reflectivity_table()
    if bounds != list(range(5, 81, 5)) or len(colors) != 15:
        raise ValueError("Unexpected reflectivity palette")
    trend = {}
    for key in ("all", "pilot", "other"):
        row = summary[key]
        trend[key] = {
            "space": row["r29a"]["shift_fss"],
            "time": row["time"]["6"]["fss"]["value"],
            "nTime": row["time"]["6"]["scans"],
            "nSpace": row["r29a"]["scans"],
            "near": row["r29a"]["distance"][0],
        }
    out = {
        "cases": examples,
        "colors": colors,
        "positions": d.POSITIONS,
        "trend": trend,
        "digest": digest(REPORT),
    }
    template = TEMPLATE.read_text()
    if template.count("/*WX_DATA*/") != 1:
        raise ValueError("Invalid viewer template")
    html = template.replace(
        "/*WX_DATA*/",
        json.dumps(out, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c"),
    )
    tmp = destination.with_suffix(".part")
    tmp.write_text(html)
    tmp.replace(destination)
    LOG.info(
        "Verified %d cases in %s. SHA256 %s",
        len(examples),
        destination,
        digest(destination),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.output)
