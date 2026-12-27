"""Project saved ATMS adjustments onto public 500 hPa station profiles.

The station pilot is prospective. Make a sealed, time-stamped prediction
before the balloon cutoff. A separate scoring step can then read only the
new observed 12 UTC flight. Do not count repeated leads of one flight as
independent confirmations.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from pipeline.plains import profiles
from pipeline.plains.grids import Reader
from pipeline.plains.observations import hour
from pipeline.plains.products import rh
from scripts.fart_moisture import humidity_live as live
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive

LOG = logging.getLogger(__name__)
FLIGHT = datetime(2026, 12, 27, 12, tzinfo=UTC)
CUTOFF = FLIGHT - timedelta(hours=1)
LEVEL = live.fit.K
LIMIT = 5.0
N = 18


def change(
    ground: np.ndarray, upper: np.ndarray, weights: np.ndarray, delta: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same above-ground, dew point and projection guards as the locked test."""
    if (
        upper.shape != (N, len(weights), 8, 5)
        or ground.shape != (N, len(weights), 6)
        or weights.shape != (len(weights), 26)
        or delta.shape != (N - 2, 88, 2)
        or any(not np.isfinite(q).all() for q in (ground, upper, weights, delta))
        or np.max(abs(delta)) > LIMIT + 0.001
        or np.any(weights[:, :13] != weights[:, :13].astype(int))
        or np.any((weights[:, :13] < 0) | (weights[:, :13] >= 88))
        or np.max(abs(weights[:, 13:].sum(1) - 1.0)) > 1.0e-4
    ):
        raise ValueError("Invalid 500 hPa pilot projection")
    shifts = np.zeros((N, len(weights), 2), "f")
    shifts[1:-1] = (
        (delta[:, weights[:, :13].astype(int)] * weights[None, :, 13:, None])
        .sum(2)
        .clip(-LIMIT, LIMIT)
    )
    t = upper[..., LEVEL, 0]
    d = upper[..., LEVEL, 1]
    ok = (
        (ground[..., 0] > 500.0)
        & (upper[..., LEVEL, 4] > ground[..., 5])
        & (d <= t + LIMIT)
    )
    shifted = ok[..., None] & (shifts != 0.0)
    candidate = np.where(
        shifted, np.minimum(t[..., None], d[..., None] + shifts), d[..., None]
    )
    if (
        np.any(
            candidate[shifted]
            > np.broadcast_to(t[..., None], candidate.shape)[shifted] + 0.001
        )
        or np.max(abs(candidate - d[..., None])) > LIMIT + 0.001
    ):
        raise ValueError("Out-of-bounds moisture increment")
    dew = np.concatenate([d[..., None], candidate], axis=-1)
    return rh(t[..., None], dew), dew, ok


def verify_clock(stamp: str, when: datetime) -> int:
    t = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    lead = hour(FLIGHT) - hour(t)
    if (
        not (t <= when < CUTOFF)
        or not 2 <= lead <= 12
        or stamp != t.strftime("%Y%m%d%H")
    ):
        raise ValueError("Outside this prospective trial")
    return lead


def station_profiles(
    rd: Reader, pixels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ground = []
    upper = []
    for cell in pixels:
        g, u, _ = profiles.pressure_anchors(rd, int(cell), 0, N)
        ground.append(g)
        upper.append(u)
    raw = np.load(rd.folder / "projection.npy", mmap_mode="r", allow_pickle=False)
    return np.stack(ground, 1), np.stack(upper, 1), raw[pixels]


def project(root: Path, stamp: str) -> None:
    at = datetime.now(UTC)
    lead = verify_clock(stamp, at)
    rd = Reader(root / "issued", stamp)
    path = root / "humidity" / "live" / (stamp + ".npz")
    dest = path.parent / "projected" / path.name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        raise FileExistsError(str(dest))
    positions = live.sites()
    cells = live.grid.indices()[positions["rows"], positions["cols"]]
    if np.any(cells < 0) or len(np.unique(cells)) != len(positions["ids"]):
        raise ValueError("Incorrect balloon coordinates")
    ground, upper, weights = station_profiles(rd, cells)
    with np.load(path, allow_pickle=False) as z:
        generated = datetime.fromisoformat(str(z["generated"]))
        if (
            verify_clock(stamp, generated) != lead
            or generated > at
            or str(z["selection"]) != live.verify.PIN
            or str(z["code"]) != sha(Path(live.__file__))
            or str(z["weather"]) != sha(rd.folder / "aloft.npy")
            or not np.array_equal(z["leads"], live.LEADS)
            or z["issue"] + lead != hour(FLIGHT)
        ):
            raise ValueError("Forecast not sealed")
        for files in json.loads(str(z["receipt"])).values():
            for source in files:
                if datetime.fromisoformat(source["local_receipt"]) > FLIGHT - timedelta(
                    hours=lead
                ):
                    raise ValueError("Delayed observation")
        humidity, dew, valid = change(ground, upper, weights, z["delta"])
        use = z["met"][lead - 1, positions["ids"], 0] > 0.5
    ready = datetime.now(UTC)
    verify_clock(stamp, ready)
    archive(
        dest,
        stamp=stamp,
        lead=lead,
        source=sha(path),
        generated=ready.isoformat(),
        code=sha(Path(__file__)),
        sites=json.dumps(positions, sort_keys=True),
        dew=dew,
        humidity=humidity,
        eligible=valid,
        use=use,
    )
    LOG.info(
        "%s F%02d %d stations %d local footprints, %d changed values, %s",
        stamp,
        lead,
        len(cells),
        use.sum(),
        np.sum(dew[lead, :, 0] != dew[lead, :, 2]),
        sha(dest),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamps", nargs="+")
    a = p.parse_args()
    for stamp in a.stamps:
        project(a.root, stamp)
