"""Private, outcome-blind adjustment of odds over non-overlapping periods.

At two adjacent three-hour periods A,B, keep FART's six-hour probability
S of their union. For each half the hourly chances give a lower and upper
bound. The solution is the nearest point to the proposed pair in squared
distance inside that rectangle and on or above the line A + B = S.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_moisture import points
from scripts.fart_windows import extract as ex
from scripts.fart_windows import fit, gauges, instruments, verify

LOG = logging.getLogger(__name__)
PREVIEW = "b30c6d90e32300e7267db75b1be8d15bca05f81e79b7bcd51dba0988c7e6fc25"
REFERENCE = "5e9a5ce1fd2653cdb0ddc6028682f3ca69d70c5d8e97350361927288340dbe42"
TOL = 1e-10


def matrix(p: np.ndarray) -> np.ndarray:
    if p.ndim != 3 or p.shape[1] % 2:
        raise ValueError("Expected pairs of periods")
    return p.reshape(p.shape[0], -1, 2, p.shape[-1])


def joint(three: np.ndarray, six: np.ndarray) -> np.ndarray:
    """Return neither, earlier alone, later alone and both, in that order."""
    pair = matrix(three)
    a, b = pair[:, :, 0], pair[:, :, 1]
    if a.shape != six.shape or not np.isfinite(a + b + six).all():
        raise ValueError("Window support")
    probs = np.stack((1.0 - six, six - b, six - a, a + b - six), axis=2)
    if probs.min() < -TOL or probs.max() > 1 + TOL:
        raise ValueError("Inconsistent event chances")
    return np.clip(probs, 0.0, 1.0)


def project(
    hourly: np.ndarray, three: np.ndarray, six: np.ndarray, *, published: bool = False
) -> tuple:
    if any(
        x.ndim != 3 or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1
        for x in (hourly, three, six)
    ):
        raise ValueError("Invalid probability")
    n, h, sites = hourly.shape
    if h % 6 or three.shape != (n, h // 3, sites) or six.shape != (n, h // 6, sites):
        raise ValueError("Expected aligned hourly, three and six hour probabilities")
    hours = hourly.astype("d").reshape(n, h // 6, 2, 3, sites)
    lo = hours.max(3)
    sums = hours.sum(3)
    cap = np.minimum(1.0, sums.sum(2))
    total = np.clip(six.astype("d"), lo.max(2), cap)
    storage = float(np.max(np.abs(six - total)))
    # The viewer stores each percentage rounded independently to 0.01 points.
    if storage > (0.00036 if published else 1.0e-6):
        raise ValueError("Inconsistent official bounds exceed storage precision")
    hi = np.minimum(sums, total[:, :, None])
    before = matrix(three.astype("d"))
    fit0 = np.clip(before, lo, hi)
    below = fit0.sum(2) < total
    # Project onto A+B=S with the segment endpoints imposed by each half.
    left = np.maximum(lo[:, :, 0], total - hi[:, :, 1])
    right = np.minimum(hi[:, :, 0], total - lo[:, :, 1])
    # If the lower bounds already imply overlap, the line may not
    # intersect the rectangle. Such pairs already satisfy the inequality.
    if (below & (left > right + TOL)).any():
        raise ValueError("Empty feasible interval")
    best = np.clip(0.5 * (before[:, :, 0] + total - before[:, :, 1]), left, right)
    first = np.where(below, best, fit0[:, :, 0])
    second = np.where(below, total - best, fit0[:, :, 1])
    target = np.stack((first, second), axis=2)
    if (target < lo - TOL).any() or (target > hi + TOL).any():
        raise ValueError("Hourly bounds")
    aligned = np.clip(target.reshape(three.shape), 0.0, 1.0)
    if not np.allclose(joint(aligned, total).sum(2), 1.0, rtol=0, atol=TOL):
        raise ValueError("Invalid total probability")
    delta = np.abs(aligned - three)
    summary = {
        "pairs": int(total.size),
        "roundoff_max": storage,
        "original_short_above_six": int((before.max(2) > total + 1.0e-6).sum()),
        "original_sum_below_six": int((before.sum(2) < total - 1.0e-6).sum()),
        "changed_slots": int((delta > 1.0e-6).sum()),
        "over_five_points": int((delta > 0.05).sum()),
        "mean_abs_change": float(delta.mean()),
        "max_abs_change": float(delta.max()),
    }
    return aligned, total, summary


def independent(root: Path) -> str:
    """Recover six-hour fields by replaying the same inputs, with exact hourly checks."""
    folder = ex.home(root) / "independent"
    rec = f.check(folder / "forecast.json", REFERENCE)
    if rec["source"] != f.hash_file(Path(instruments.__file__)) or rec[
        "data"
    ] != f.hash_file(folder / "forecast.npz"):
        raise ValueError("Unrecognized external forecast")
    original = f.check(ex.home(root) / "2026/forecasts.json", gauges.LABEL_PINS[2026])
    if original["source"] != f.hash_file(Path(ex.__file__)):
        raise ValueError("Changed forecast path")
    roster = rec["instruments"]
    grid = points.SiteGrid(
        points.Weights(),
        {"rows": [o["row"] for o in roster], "cols": [o["col"] for o in roster]},
    )
    with np.load(folder / "forecast.npz", allow_pickle=False) as z:
        dates = z["issued"]
        hours = z["hourly"]
    values = []
    for index, stamp in enumerate(dates):
        t = int(stamp)
        if (
            f.hash_file(ex.drivers.archive(root, t))
            != original["clocks"][str(t)]["driver"]
        ):
            raise ValueError("Different weather")
        hourly, six, _ = ex.predict(root, t, grid)
        if not np.array_equal(hours[index], hourly[:, 0].astype("f")):
            raise ValueError("Changed hourly forecast at an independent gauge")
        values.append(six[::6])
    pin = f.arrays(
        folder / "six.npz", {"six": np.stack(values).astype("f"), "dates": dates}
    )
    return f.record(
        folder / "replay.json",
        {
            "original": REFERENCE,
            "hours_matched": int(hours.size),
            "data": pin,
            "code": f.hash_file(Path(__file__)),
        },
    )


def prepare(root: Path, external: str) -> str:
    """No outcome paths are needed. Save all adjusted probabilities before scoring."""
    w = ex.home(root)
    issue = f.check(w / "issued.json", verify.ISSUE)
    if issue["code"] != f.hash_file(Path(fit.__file__)) or issue[
        "forecast"
    ] != f.hash_file(w / "issued.npz"):
        raise ValueError("Unrecognized archive forecast")
    h = w / "independent"
    orig = f.check(h / "forecast.json", REFERENCE)
    extended = f.check(h / "replay.json", external)
    ctl = f.check(w / "current/sample.json", PREVIEW)
    if (
        orig["data"] != f.hash_file(h / "forecast.npz")
        or extended["code"] != f.hash_file(Path(__file__))
        or extended["data"] != f.hash_file(h / "six.npz")
        or extended["original"] != REFERENCE
        or ctl["fit"] != verify.ISSUE
        or ctl["sample"] != f.hash_file(w / "current/sample.npz")
        or ctl["source"] != f.hash_file(Path(__file__).with_name("live_case.py"))
    ):
        raise ValueError("Forecast receipts changed")
    vals = {}
    stamps = {}
    with np.load(w / "issued.npz", allow_pickle=False) as z:
        x, s, stamps["asos"] = project(
            z["w1_forecast"], z["w3_forecast"], z["w6_forecast"]
        )
        vals.update(asos=x, asos6=s, dates=z["issues"])
    with (
        np.load(h / "forecast.npz", allow_pickle=False) as y,
        np.load(h / "six.npz", allow_pickle=False) as a,
    ):
        if not np.array_equal(y["issued"], vals["dates"]) or not np.array_equal(
            a["dates"], vals["dates"]
        ):
            raise ValueError("Misaligned dates")
        x, s, stamps["crn"] = project(y["hourly"], y["chance"], a["six"])
        vals.update(crn=x, crn6=s)
    with np.load(w / "current/sample.npz", allow_pickle=False) as c:
        x, s, stamps["sample"] = project(
            c["pop_1h"][None], c["chance"][None], c["pop_6h"][None, ::6], published=True
        )
        vals.update(sample=x, sample6=s)
    folder = w / "aligned"
    folder.mkdir(exist_ok=True)
    pin = f.arrays(folder / "prediction.npz", vals)
    return f.record(
        folder / "prediction.json",
        {
            "data": pin,
            "archive": verify.ISSUE,
            "crn": REFERENCE,
            "sample": PREVIEW,
            "six": external,
            "built": datetime.now(UTC).isoformat(),
            "stats": stamps,
            "source": f.hash_file(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["independent", "prepare"])
    p.add_argument("--external")
    args = p.parse_args()
    result = (
        independent(args.root)
        if args.action == "independent"
        else prepare(args.root, args.external)
    )
    LOG.info("Forecast receipt %s", result)
