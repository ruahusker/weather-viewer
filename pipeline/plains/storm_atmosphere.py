"""Compute exact hourly storm predictors from the time-separated FART networks.

Balloon launches obey the ordinary observation delay. The forecast history is
indexed at issue time. The independent replay of identical stations provides
a cross-check on the decoder and on older network and calibration cutoffs.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .archive import catalog
from .calibration import Calibration
from .coverage import HORIZON, NATIONAL, ROOT
from .forecast import Forecaster, constrain, interpolate_profiles
from .interpolation import Analysis
from .network import FIELDS
from .records import History, coordinates
from .reforecast import HOURS, Replay
from .release import digest
from .storm_dates import schedule
from .verification import station_pixels

LOG = logging.getLogger(__name__)


def produce(
    design: np.ndarray,
    idx: np.ndarray,
    replay: Replay,
    weights: Path,
    surface: np.ndarray,
    aloft: np.ndarray,
) -> None:
    meta = replay.meta
    members = (
        [weights / "best.pt"]
        if len(meta["members"]) == 1
        else [weights / f"member-{i}.pt" for i in (1, 2, 3)]
    )
    if (
        meta["members"] != [digest(p) for p in members]
        or digest(weights / "terrain.npy") != meta["terrain"]
        or digest(weights / "calibration.npz") != meta["calibration"]
    ):
        raise ValueError("Unexpected FART replay weights")
    model = Forecaster(members)
    correction = Calibration.load(weights / "calibration.npz")
    end = max([correction.cutoff + 1, *(m["end"] for m in model.meta)])
    if end != meta["trained_until"] or any(
        m["split"] > replay.start for m in model.meta
    ):
        raise ValueError("The network and observation windows overlap")
    terrain = np.load(weights / "terrain.npy")
    grid = Analysis(
        model.ids,
        station_pixels(catalog()["surface"], replay.ids),
        softness=meta["softness"],
        upper=False,
    )
    checked = 0
    for first, last, block in replay.blocks():
        chosen = idx[(design[idx, 1] >= first) & (design[idx, 1] < last)]
        if not len(chosen):
            continue
        records = History.load(
            int(design[chosen, 1].min()) - 48, int(design[chosen, 1].max())
        )
        for start in range(0, len(chosen), 8):
            rows = chosen[start : start + 8]
            issues = design[rows, 1]
            leads = design[rows, 2]
            window = records.inputs(issues)
            # Predict every requested lead from a single pre-issue history.
            f, profiles = model.predict(window, np.arange(13))
            issue_row = np.arange(len(rows))
            aloft[rows] = interpolate_profiles(window, profiles)[issue_row, leads]
            pick = np.column_stack((np.zeros_like(leads), leads))
            valid = issues[:, None] + pick
            fields = f[issue_row[:, None], pick]
            point = grid.surface(
                fields.reshape(-1, *f.shape[-2:]), valid.ravel(), terrain
            )
            pred = correction.apply(
                constrain(point.reshape(len(rows), 2, len(replay.ids), -1)),
                pick,
                valid,
                grid.layout,
            )
            surface[rows] = pred
            for r in rows:
                issue, lead = design[r, 1:]
                if lead in HOURS:
                    truth = block[issue - first, np.searchsorted(HOURS, lead)].astype(
                        "f"
                    )
                    if not np.allclose(
                        surface[r, 1].astype("f"), truth, rtol=0.003, atol=0.012
                    ):
                        raise ValueError(
                            f"Station replay changed for {design[r].tolist()}"
                        )
                    checked += 1
    LOG.info(
        "%s, %d hourly replays, %d matching sparse lead checks",
        weights.name,
        len(idx),
        checked,
    )


def run() -> None:
    if not NATIONAL or HORIZON != 60:
        raise ValueError("Expected the original national FART time axis")
    train = ROOT / "training"
    with np.load(train / "blend" / "storm-weather.npz") as src:
        design = schedule()
        if not np.array_equal(src["design"], design) or tuple(src["fields"]) != FIELDS:
            raise ValueError("Unexpected sample calendar")
        meta = json.loads(str(src["meta"]))
        ids = src["ids"]
    balloons = coordinates(catalog()["balloons"])
    air = np.full((len(design), len(balloons), 8, 5), np.nan, np.float32)
    weather = np.full((len(design), 2, len(ids), len(FIELDS)), np.nan, np.float16)
    for report, (directory, weights) in zip(
        meta,
        (
            ("strict18/replay", train / "strict18"),
            ("blend/replay", ROOT / "releases" / "fart-conus-v2a"),
            ("blend/test_replay", ROOT / "releases" / "fart-conus-v2a"),
        ),
        strict=True,
    ):
        replay = Replay(train / directory, independent=report["stage"] != "development")
        if not np.array_equal(replay.ids, ids) or any(
            replay.meta[k] != v for k, v in report.items() if k != "stage"
        ):
            raise ValueError("Replay changed")
        idx = np.flatnonzero(
            (design[:, 1] >= replay.start) & (design[:, 1] + design[:, 2] < replay.end)
        )
        produce(design, idx, replay, weights, weather, air)
    if not np.isfinite(air).all() or not np.isfinite(weather).all():
        raise ValueError("Incomplete storm context")
    dest = train / "blend" / "storm-context.npz"
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(
            f,
            design=design,
            fields=FIELDS,
            ids=ids,
            meta=json.dumps(meta),
            xyz=coordinates(catalog()["surface"])[ids],
            weather=weather,
            balloons=balloons,
            aloft=air,
        )
    dest.with_suffix(".tmp").replace(dest)
    LOG.info("Hourly context %s %s", dest, digest(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run()
