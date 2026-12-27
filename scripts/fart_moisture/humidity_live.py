"""Rehearse the frozen 500 hPa forecast with actual local ATMS receipt times.

Never access the network from a weather prediction. Keep the issue clock
fixed while reusing the current weather publisher's stored pressure anchors.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from pipeline import atms_feed as feed
from pipeline.plains import extended_grid as grid
from pipeline.plains.archive import catalog
from pipeline.plains.observations import hour
from scripts.fart_moisture import humidity_fit as fit
from scripts.fart_moisture import humidity_verify as verify
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.microwave_swaths import Pass, sample
from scripts.fart_moisture.national import archive
from scripts.fart_moisture.orbit_swaths import winds
from scripts.fart_moisture.orbit_weather import sites

LOG = logging.getLogger(__name__)
HOUR = timedelta(hours=1)
LEADS = np.arange(1, 17)
TAPER = np.array([0.50] + [1.0] * 12 + [0.75, 0.50, 0.25], "f")


def available(source: Path, at: datetime) -> tuple[list[Pass], dict]:
    if at.tzinfo != UTC or at.minute or at.second or at.microsecond:
        raise ValueError("Expected UTC initialization hour")
    passes = []
    record = {}
    for sat in feed.atms.MONIKER:
        parts = []
        for lag in range(8, 0, -1):
            f = source / feed.filename(sat, at - lag * HOUR)
            if not f.is_file():
                continue
            meta, p = feed.restore(f)
            if not meta.get("updated"):
                continue
            start = []
            for g in meta["files"]:
                when = datetime.fromisoformat(g["begin"])
                seen = datetime.fromisoformat(g["local_receipt"])
                # A late recovery of an old granule cannot enter an earlier forecast.
                age = (at - when) / HOUR
                start.append(age if seen <= at and 0 < age <= 8 else np.nan)
            index = p[:, 0].astype(int)
            ages = np.asarray(start)[index]
            take = np.isfinite(ages)
            if not take.any():
                continue
            record[f.name] = [
                g
                for i, g in enumerate(meta["files"])
                if np.isfinite(start[i]) and g["points"]
            ]
            parts.append((p[take], ages[take].astype("f")))
        if parts:
            points, age = (np.concatenate(items) for items in zip(*parts, strict=True))
            passes.extend(Pass.split(int(sat[1:]), points, age))
    return passes, record


def compute(source: Path, stamp: datetime, anchors: np.ndarray, fits: tuple) -> dict:
    if anchors.shape != (85, 88, 8, 5) or not np.isfinite(anchors).all():
        raise ValueError("Expected FART upper-air anchors")
    positions = np.asarray(sites()["coordinates"])
    passes, receipt = available(source, stamp)
    features = []
    for h in LEADS:
        vector = winds(anchors[h], positions[:, 2])[1]
        features.append(sample(passes, positions[:, :2], vector, int(h)))
    obs = np.stack(features)
    d = fit.predictors(
        anchors[LEADS], positions, np.full(len(LEADS), hour(stamp)), LEADS, obs
    )
    rule = fit.recipes()[verify.plan.SELECTED]
    delta = rule.delta(anchors[LEADS], d, fits) * TAPER[:, None, None]
    if (
        np.any(delta[obs[..., 0] == 0] != 0.0)
        or not np.isfinite(delta).all()
        or np.max(abs(delta)) > rule.limit + 0.001
    ):
        raise ValueError("Unexpected moisture increment")
    return {
        "issue": hour(stamp),
        "leads": LEADS,
        "met": obs,
        "delta": delta,
        "receipt": json.dumps(receipt, sort_keys=True),
    }


def generate(root: Path, stamp: str, fits: tuple, feed_dir: Path) -> None:
    folder = root / "issued" / stamp
    at = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    if at.strftime("%Y%m%d%H") != stamp or not "2026122700" <= stamp <= "2026122710":
        raise ValueError("Outside this pilot")
    out = root / "humidity" / "live"
    out.mkdir(exist_ok=True)
    dest = out / (stamp + ".npz")
    if dest.exists():
        raise FileExistsError(dest)
    weather = folder / "aloft.npy"
    anchors = np.load(weather, allow_pickle=False)
    ids = json.loads((folder / "observations.json").read_bytes())["radiosondes"]
    # The manifest lists reporting balloons. Forecasts use every anchor,
    # including the stations without a currently available observation.
    canonical = [x["id"] for x in catalog()["balloons"]]
    if ids != [x for x in canonical if x in ids]:
        raise ValueError("Different stations")
    geographic = sites()
    pixels = grid.indices()[geographic["rows"], geographic["cols"]]
    weights = np.load(folder / "projection.npy", mmap_mode="r")[pixels]
    with np.load(root / "humidity" / "weather.npz", allow_pickle=False) as z:
        if (
            geographic != json.loads(str(z["sites"]))
            or np.any(pixels < 0)
            or not np.array_equal(weights[:, :13].ravel(), z["indices"])
            or not np.array_equal(weights[:, 13:].ravel(), z["coefficients"])
        ):
            raise ValueError("Different pressure grid")
    t = time.monotonic()
    result = compute(feed_dir, at, anchors, fits)
    elapsed = time.monotonic() - t
    ready = datetime.now(UTC)
    if ready < at:
        raise ValueError("Future issue")
    archive(
        dest,
        **result,
        generated=ready.isoformat(),
        weather=sha(weather),
        selection=verify.PIN,
        code=sha(Path(__file__)),
        elapsed=elapsed,
    )
    use = result["met"][..., 0] > 0.5
    change = result["delta"][..., 1]
    LOG.info(
        "%s %.3fs %.1f pct (%d of 88 at 12Z) |increment| %.2f C, timely 12Z %s, %s",
        stamp,
        elapsed,
        use.mean() * 100,
        use[11 - at.hour].sum(),
        abs(change).mean(),
        ready < at.replace(hour=11),
        sha(dest),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamps", nargs="+")
    p.add_argument("--feed", type=Path, default=Path("data/observations/atms"))
    a = p.parse_args()
    coeff = verify.plan.verify(a.root / "humidity", verify.DECISION, verify.PIN)
    for s in a.stamps:
        generate(a.root, s, coeff, a.feed)
