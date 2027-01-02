"""Compare full-grid replays within observed radar coverage only.

This case is for inspection, never checkpoint selection. The offshore box
has a substantial unobserved area. Report that explicitly for every hour.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as eg
from scripts.r38_verify import ARMS, BANDS, pick, summary, verify
from scripts.r38_windows import CENTERS, OBS, Radar, indices, issue_hour, labels

STAMP = "2027010108"
LOG = logging.getLogger(__name__)


def sampling(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map both the forecasts and independent observations to identical indices."""
    with np.load(folder / "domain.npz") as g:
        rr, cc, inside = g["rows"], g["cols"], g["area"]
    cells = np.full(eg.mask().shape, -1, np.int32)
    cells[rr, cc] = np.arange(rr.size)
    rows, cols = indices()
    return cells[rows[OBS], cols[OBS]], inside, cells


def observed(
    root: Path, folder: Path, last: int, *, stamp: str = STAMP
) -> tuple[Radar, np.ndarray, np.ndarray]:
    """Mask observations beyond the recorded issue horizon and available grid."""
    if not 1 <= last <= 18:
        raise ValueError("Expected one to eighteen observed hours")
    index, inside, _ = sampling(folder)
    o = labels(root, stamp)
    keep = slice(0, last + 1)
    obs = Radar(
        o.dbz[keep, :, 16:-16, 16:-16].copy(),
        o.ceiling[keep],
        o.distance[OBS],
        o.times[keep],
    )
    obs.dbz[:, index < 0] = -128
    if not obs.times[-1].any():
        raise ValueError("No observations yet at requested end hour")
    return obs, index, inside


def frame(obs: Radar, index: np.ndarray, cells: int, h: int) -> np.ndarray:
    """Prefer the closer beam where two sites overlap, leave all other water unknown."""
    out = np.full(cells, np.nan, "f")
    values = obs.dbz[h]
    ok = (index >= 0) & (values > -100)
    order = np.argsort(obs.distance[ok])
    ids = index[ok][order]
    unique, first = np.unique(ids, return_index=True)
    out[unique] = values[ok][order[first]]
    return out


def check_time(data, stamp: str, h: int) -> None:
    """Only the original 08Z archive predates explicit issue stamps."""
    tick = issue_hour(stamp)
    if int(data["hour"]) != h or (
        int(data["issue"]) != tick if "issue" in data else stamp != STAMP
    ):
        raise ValueError("Mismatched Pacific forecast verification time")


def score(root: Path, name: str, last: int, *, stamp: str = STAMP) -> dict:
    folder = root / "case" / name
    obs, index, inside = observed(root, folder, last, stamp=stamp)
    forecasts = []
    coverage = []
    for h in range(1, last + 1):
        with np.load(folder / f"f{h:02}.npz") as data:
            check_time(data, stamp, h)
            if data["dbz"].shape != (3, len(inside)):
                raise ValueError("Unexpected replay frame")
            z = data["dbz"].astype("f")
        forecasts.append(z[:, index.clip(0)])
        meas = frame(obs, index, len(inside), h)
        known = inside & np.isfinite(meas)
        info = {
            "hour": h,
            "box": int(inside.sum()),
            "observed": int(known.sum()),
            "observed_percent": round(100 * known.sum() / int(inside.sum()), 2),
        }
        for k in (5, 20, 35):
            info[str(k)] = {
                "box_fraction": (z[:, inside] >= k).mean(1).round(6).tolist(),
                "covered_forecast": (z[:, known] >= k).sum(1).tolist(),
                "covered_measured": int((meas[known] >= k).sum()),
            }
        coverage.append(info)
    predictions = np.stack(forecasts, 1)
    obs_box = Radar(obs.dbz.copy(), obs.ceiling, obs.distance, obs.times)
    obs_box.dbz[:, ~inside[index.clip(0)]] = -128
    report = {
        "issue": stamp,
        "arms": ARMS,
        "last": last,
        "scans": (obs.times[1:] > 0).sum(0).tolist(),
        "sites": list(CENTERS),
        "coverage": coverage,
    }
    for key, data in (("all", obs), ("box", obs_box)):
        results = verify(data, predictions)[None]
        groups = {**BANDS, **{f"F{h:02}": (h, h) for h in range(1, last + 1)}}
        result = {
            k: summary(pick(results, lo, min(last, hi)))
            for k, (lo, hi) in groups.items()
            if lo <= last
        }
        report[key] = result
        for tag in BANDS:
            if tag in result:
                a = result[tag]["20"]
                LOG.info(
                    "%s %s %s F%02d hits %s FSS %s FAR %s clear false %s",
                    name,
                    key,
                    tag,
                    min(last, BANDS[tag][1]),
                    a["hits"],
                    a["fss33"],
                    a["far"],
                    a["false_per_1000"],
                )
    (folder / f"observed-f{last:02}.json").write_text(
        json.dumps(report, allow_nan=False, indent=2)
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--stamp", default=STAMP)
    opt = p.parse_args()
    cv2.setNumThreads(1)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name in opt.names:
        score(opt.root, name, opt.last, stamp=opt.stamp)


if __name__ == "__main__":
    main()
