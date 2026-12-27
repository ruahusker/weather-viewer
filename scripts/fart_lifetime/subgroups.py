"""Describe regional, seasonal and size differences on already opened cases.

A diagnostic only. Condition the time comparisons on the size of the first
radar echo. A subsequent decrease must not move a pair into another group.
The size is the largest 8-connected component within the radar footprint.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.storm_spatial import ANTENNAS
from scripts.fart_lifetime import review, weather
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def groups(sites: np.ndarray, valid: np.ndarray, size: np.ndarray) -> dict:
    if sites.shape != size.shape or valid.shape != size.shape or (size < 0).any():
        raise ValueError("Misaligned echo descriptors")
    longitude = np.array([ANTENNAS[s][0] for s in sites])
    months = valid.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12 + 1
    summer = (months >= 4) & (months <= 9)
    return {
        "all": np.ones(size.shape, dtype=bool),
        "west": longitude <= -110,
        "central": (longitude > -110) & (longitude <= -90),
        "east": longitude > -90,
        "apr_sep": summer,
        "oct_mar": ~summer,
        "clear": size == 0,
        "small": (size > 0) & (size < 36),
        "medium": (size >= 36) & (size < 400),
        "large": size >= 400,
    }


def change(a: np.ndarray, b: np.ndarray) -> float | None:
    """A missing denominator does not imply an event rate of zero."""
    if np.any(b <= 0):
        return None
    v = a / b
    return float(v[1] - v[0])


def summarize(data: dict) -> dict:
    site, stamp, base, offset = (data[k] for k in ("site", "start", "base", "offset"))
    size = data["system"]
    single = groups(site, stamp + offset, size)
    previous = dict(zip(zip(site, stamp, base, offset, strict=True), size, strict=True))
    if len(previous) != len(size):
        raise ValueError("Duplicate scan")
    names, starts, leads, ends, spans = (
        data["pair_" + k] for k in ("site", "start", "base", "offset", "span")
    )
    sizes = np.array(
        [previous[key] for key in zip(names, starts, leads, ends - spans, strict=True)]
    )
    pairs = groups(names, starts + ends - spans, sizes)
    records = {}
    for name in single:
        keep = single[name] & (base >= 36)
        scores = data["scores"][keep, :, 1].sum(0)
        n, y, p, h, c, s = scores[:, :6].T
        if n[0] != n[1] or y[0] != y[1]:
            raise ValueError("Not a paired comparison")
        entry = {
            "instances": int(keep.sum()),
            "scans": len(set(zip(site[keep], (stamp + offset)[keep], strict=True))),
            "fss": change(c, s),
            "far": change(p - h, p),
            "false_extra": change(1000 * (p - h), n - y),
            "detection": change(h, y),
            "csi": change(h, y + p - h),
        }
        for span in (1, 2):
            selected = pairs[name] & (leads >= 36) & (spans == span)
            counts = data["pair_common"][selected].sum(0)
            entry[str(span)] = {
                key: {"support": int(row[0]), "change": change(row[1:], row[0])}
                for key, row in zip(
                    ("lingering", "retained", "new", "false_new"), counts, strict=True
                )
            }
        records[name] = entry
    return records


def run(source: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    with np.load(source, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if (
            meta["source"] != review.STUDY
            or meta["limit"]
            or len(z["site"]) != 17560
            or not z["primary"].all()
        ):
            raise ValueError("Use the completed previous study only")
        result = summarize(dict(z))
    weather.keyfile(
        out,
        {
            "source": sha(source),
            "study": review.STUDY,
            "rule": meta["rule"],
            "results": result,
        },
    )
    LOG.info("Opened cases %s, %s scans", source.parent.name, result["all"]["scans"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    run(options.source, options.out)
