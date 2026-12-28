"""Assemble a portable document for inspecting representative radar sequences.

Keep all numerical comparisons in the separate, previously sealed report.
The gallery is intentionally biased towards heavy coverage and large changes.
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

from pipeline.radar.config import NEXRAD_SITES
from scripts.fart_astra import archive, diagnosis, verify
from scripts.fart_astra import runner as r

LOG = logging.getLogger(__name__)
CUTS = (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70)


def candidates(y: np.ndarray, x: np.ndarray) -> list[int | None]:
    """Locate three-hour groups with no missing hour. Use the center to choose."""
    obs = y[1::3]
    ok = np.isfinite(obs)
    active = (x[:, 1::3] >= 20) & ok[None]
    complete = np.isfinite(y.reshape(-1, 3, 128, 128)).any((2, 3)).all(1)
    cover = np.count_nonzero(active, axis=(2, 3)).max(0)
    changed = np.count_nonzero(active[1] ^ active[2], axis=(1, 2))
    indices = [diagnosis.example(y)]
    for weight in (cover, changed):
        target = np.where(complete, weight, 0)
        indices.append(int(np.argmax(target)) * 3 if np.max(target) else None)
    return indices


def field(y: np.ndarray, x: np.ndarray) -> tuple:
    """Convert native dBZ to threshold bins only. Index 0 denotes outside support."""
    codes = np.stack((y, *x))
    ok = np.isfinite(y)
    if not np.isfinite(codes[:, ok]).all():
        raise ValueError("Forecast does not cover radar")
    codes = np.where(
        ok[None], 1 + np.searchsorted(CUTS, codes, side="right"), 0
    ).astype("u1")
    if not np.array_equal(codes >= 5, ok[None] & (np.stack((y, *x)) >= 20)):
        raise ValueError("20 dBZ coding mismatch")
    pixels = codes.transpose(1, 2, 0, 3).reshape(3 * 128, 4 * 128)
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "PNG", optimize=True)
    with Image.open(io.BytesIO(out.getvalue())) as image:
        if not np.array_equal(pixels, np.array(image)):
            raise ValueError("Palette loss")
    return base64.b64encode(out.getvalue()).decode("ascii"), codes


def export(j: Path, pin: str) -> str:
    base = j / "unified/qc/astra/batch"
    diagnostics = r.read(base / "diagnosis.json", pin)
    summary = r.read(base / "report.json", diagnostics["receipt"])
    if diagnostics["code"] != r.sha(Path(diagnosis.__file__)):
        raise ValueError("Different selection")
    dates = []
    scenes = []
    for t in archive.CALENDAR:
        name = r.stamp(t)
        ids, h, y, x, _ = verify.atlas(j, summary["forecasts"], t)
        selected = candidates(y, x)
        if selected[0] != diagnostics["examples"][name]["scene"]:
            raise ValueError("Changed example")
        by_index = {}
        for i in selected:
            if i is None or i in by_index:
                continue
            group = slice(i, i + 3)
            if (
                i % 3
                or not np.all(ids[group] == ids[i])
                or not np.array_equal(h[group], np.arange(3) + h[i])
            ):
                raise ValueError("Broken sequence")
            src = "K" + str(ids[i])
            loc = NEXRAD_SITES.get(src)
            city = (loc["name"] + ", " + loc["state"]) if loc else src
            raw, codes = field(y[group], x[:, group])
            by_index[i] = len(scenes)
            scenes.append(
                {
                    "radar": src,
                    "place": city,
                    "start": int(h[i]),
                    "image": raw,
                    "valid": [r.stamp(t + int(lead)) for lead in h[group]],
                    "check": (codes >= 5).sum(axis=(2, 3)).tolist(),
                }
            )
        d = summary["dates"][name]
        values = d["thresholds"]["20"]["values"]
        dates.append(
            {
                "key": name,
                "n": d["frames"],
                "examples": [by_index.get(i) for i in selected],
                "fss": [values[k]["fss33"] for k in verify.NAMES],
            }
        )
    template = Path(__file__).with_name("review.html")
    data = json.dumps(
        {
            "dates": dates,
            "scenes": scenes,
            "levels": CUTS,
            "all": {
                "n": summary["bands"]["all"]["frames"],
                "fss": [
                    summary["bands"]["all"]["thresholds"]["20"]["values"][k]["fss33"]
                    for k in verify.NAMES
                ],
            },
        },
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    page = template.read_text()
    if page.count("/*EVIDENCE*/null") != 1:
        raise ValueError("Template changed")
    out = base / "review.html"
    out.write_text(page.replace("/*EVIDENCE*/null", data))
    return r.save(
        base / "review.json",
        {
            "diagnosis": pin,
            "scenes": len(scenes),
            "issues": len(dates),
            "code": r.sha(Path(__file__)),
            "template": r.sha(template),
            "output": r.sha(out),
            "bytes": out.stat().st_size,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("j", type=Path)
    p.add_argument("pin")
    LOG.info("Comparison review %s", export(**vars(p.parse_args())))
