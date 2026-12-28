"""Build a standalone offline viewer for an already scored FART comparison.

The report contains small raster previews, the raw scores and no remote resources.
It is independent of the public weather site.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import archive, evidence

LOG = logging.getLogger(__name__)
TEMPLATE = Path(__file__).with_name("review.html")
NODATA = "#273547"
CLEAR = "#0b121c"
HIT = "#58dfae"
FALSE = "#ff8769"
MISS = "#b6a1ff"


def png(a: np.ndarray, colors: list[str]) -> str:
    """Use identical discrete display colors for all three sources."""
    if a.shape != (128, 128) or a.dtype != np.uint8 or a.max() >= len(colors):
        raise ValueError("Uncolored raster")
    img = Image.fromarray(a)
    img.putpalette(b"".join(bytes.fromhex(c[1:]) for c in colors))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def frames(row: dict, data: np.ndarray, bounds: list, colors: list) -> list:
    """Mask all panels to the same measured pixels. Preserve the raw 20 dBZ cut."""
    if data.shape != (3, 3, 128, 128) or not np.isfinite(data[:, :2]).all():
        raise ValueError("Missing radar illustration")
    result = []
    for h, hour in enumerate(data):
        valid = np.isfinite(hour[2])
        truth = valid & (hour[2] >= 20)
        blocks = []
        for k, array in enumerate(hour):
            shown = valid & (array >= 20)
            stats = [int(a.sum()) for a in (valid, truth, shown, shown & truth)]
            if k < 2 and stats != row["counts"][h][k]:
                raise ValueError("Map and statistics disagree")
            palette = [NODATA, CLEAR, *colors]
            ids = (1 + np.searchsorted(bounds[:-1], array, side="right")).astype("u1")
            ids[~valid] = 0
            wet_only = np.where(valid & ~shown, 1, ids).astype("u1")
            flag = np.select(
                [~valid, truth & shown, shown, truth], [0, 2, 3, 4], default=1
            )
            if k == 2:
                flag = np.where(truth, 4, flag)
            blocks.append(
                [
                    png(ids, palette),
                    png(wet_only, palette),
                    png(flag.astype("u1"), [NODATA, CLEAR, HIT, FALSE, MISS]),
                ]
            )
        result.append(blocks)
    return result


def scenes(late: dict) -> list:
    """Describe outcomes within the three measured size classes after scoring."""
    rows = []
    for key in ("organized", "small", "dry"):
        entry = late["systems"][key]
        before, after = entry["counts"]
        change = after[3] - before[3]
        if before[:2] != after[:2]:
            raise ValueError("Different measured area")
        rows.append(
            {
                "scans": entry["frames"],
                "observed": before[1],
                "hits": change,
                "false": after[2] - before[2] - change,
            }
        )
    counts = late["thresholds"]["20"]["counts"]
    observed = sum(r["observed"] for r in rows)
    if sum(r["scans"] for r in rows) != late["frames"] or counts["observed_echo"] != [
        observed,
        observed,
    ]:
        raise ValueError("Missing scene or measurement")
    for field, key in (("hits", "hit"), ("false", "false")):
        if sum(r[field] for r in rows) != counts[key][1] - counts[key][0]:
            raise ValueError("Scene changes do not match the full score")
    return rows


def payload(folder: Path, pin: str) -> dict:
    meta = archive.read(folder / "examples.json", pin)
    report = archive.read(folder / "report.json", meta["report"])
    audit = archive.read(folder / "recount.json", meta["recount"])
    arrays = folder / "examples.npz"
    if (
        meta["source"] != digest(Path(evidence.__file__))
        or meta["file"] != digest(arrays)
        or audit["report"] != meta["report"]
        or audit["measured_frames"] != report["count"]
        or set(audit["days"]) != set(report["files"])
    ):
        raise ValueError("Inconsistent comparison")
    comparison = {
        key: r["late"]["thresholds"]["20"]["fss33"]["candidate"]
        for key, r in report["arms"].items()
        if key in ("alone", "opposite", "physics")
    }
    return assemble(
        meta,
        arrays,
        report["arms"]["physics"],
        audit,
        report["independent"],
        comparison,
    )


def assemble(
    meta: dict,
    arrays: Path,
    arm: dict,
    audit: dict,
    independent: bool,
    comparison: dict,
) -> dict:
    """Attach matching evidence to one scored forecast comparison."""
    from pipeline.palettes import reflectivity_table

    if arrays.is_symlink() or meta["file"] != digest(arrays):
        raise ValueError("Changed review examples")
    meta = {**meta, "illustrations": [dict(row) for row in meta["illustrations"]]}
    bounds, colors = reflectivity_table()
    with np.load(arrays, allow_pickle=False) as z:
        if str(z["report"]) != meta["report"]:
            raise ValueError("Different experiment")
        for row, tile in zip(meta["illustrations"], z["tiles"], strict=True):
            row["frames"] = frames(row, tile, bounds, colors)

    def scores(v: dict) -> dict:
        return {**v["thresholds"]["20"], "frames": v["frames"]}

    bands = {
        k: scores(v)
        for k, v in arm["bands"].items()
        if k != "13-15" and "thresholds" in v
    }
    return {
        **meta,
        "independent": independent,
        "count": audit["measured_frames"],
        "late": scores(arm["late"]),
        "equalArea": arm["late"]["equal_area20"],
        "scenes": scenes(arm["late"]),
        "days": audit["days"],
        "bands": bands,
        "assessment": arm["summary"],
        "alternatives": comparison,
        "motion": [arm["late"][k] for k in ("movement20", "two_hour20")],
        "palette": list(zip(bounds[:-1], colors, strict=True)),
        "background": [NODATA, CLEAR],
        "edits": [HIT, FALSE, MISS],
    }


def render(folder: Path, pin: str) -> Path:
    return write(folder, payload(folder, pin))


def write(folder: Path, data: dict) -> Path:
    text = TEMPLATE.read_text()
    marker = "__VERIFICATION__"
    if text.count(marker) != 1:
        raise ValueError("Invalid template")
    out = folder / "review.html"
    encoded = json.dumps(
        data, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    tmp = out.with_suffix(".part")
    if tmp.is_symlink() or out.is_symlink():
        raise ValueError("Unexpected linked review")
    tmp.write_text(text.replace(marker, encoded))
    tmp.replace(out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--examples", required=True)
    a = p.parse_args()
    LOG.info("Review %s", render(a.folder, a.examples))
