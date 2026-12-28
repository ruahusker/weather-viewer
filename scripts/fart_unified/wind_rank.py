"""Forecast-only two-hour ranking on every lead using original FART predecessors.

Compare the native hourly 6 km steering with projected FART pressure winds
without changing the eligible lead range, intensities or radar evidence.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import archive, physics
from scripts.fart_unified import (
    arrays,
    choices,
    history_maps,
    lagged,
    parcel,
    satellite,
    supply,
    supply_extent,
    supply_maps,
    timing_paths,
    transport,
    wind_archive,
    window_maps,
)

LOG = logging.getLogger(__name__)
ARMS = supply_maps.ARMS[1:-1]


def pressure(
    old: np.ndarray, current: np.ndarray, mask: np.ndarray, v: np.ndarray, m: np.ndarray
) -> tuple:
    """Use the identical 33 km box test with the pressure-level velocity."""
    if (
        old.shape != (128, 128)
        or current.shape != old.shape
        or mask.shape != old.shape
        or mask.dtype != bool
    ):
        raise ValueError("Missing forecast geography")
    ids = np.flatnonzero(mask & (old >= 20))
    if not len(ids):
        return ids, np.empty((4, 0), bool), np.empty((0, 4), "f")
    speed, valid = wind_archive.expand(v, m)
    tracks = [
        transport.origin(),
        *(transport.departure(speed, valid, rev)[1] for rev in (False, True)),
    ]
    pos = np.stack([p.reshape(-1, 2)[ids] for p in tracks], 1)
    z = np.stack((mask, mask & (old >= 20)), -1).astype("f")
    field = cv2.boxFilter(
        z, cv2.CV_32F, (11, 11), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    values = parcel.sample(field, pos)
    good = values[..., 0] == 121
    paired = good.all(1)
    along = good[:, :2].all(1)
    scores = np.column_stack((current.ravel()[ids], values[..., 1] / 121))
    return ids, np.stack((paired, paired, along, along & ~paired)), scores


def prepare(path: Path, method: str, info: dict, row: choices.Pair) -> tuple:
    with np.load(path, allow_pickle=False) as z:
        archive.aligned(z, info, row.t, method)
        if not np.array_equal(row.s[::3], z["site"]) or not np.array_equal(
            row.h[::3], z["lead"]
        ):
            raise ValueError("Unmatched physics")
        return z["x"][..., supply.WIND].astype("f"), z["mask"], z["at"], z["offset"]


def predict(
    row: choices.Pair, history: np.ndarray, weather: tuple, native: bool
) -> dict:
    row.validate(row.m)
    n = len(row.h)
    if (
        history.shape != (n, 2, 128, 128)
        or history.dtype != np.uint8
        or n % 3
        or (np.diff(row.h.reshape(-1, 3), axis=1) != 1).any()
        or (row.s.reshape(-1, 3) != row.s[::3, None]).any()
    ):
        raise ValueError("Clock or history changed")
    ix = np.flatnonzero(row.h >= supply_maps.START)
    if np.any((history[ix, 0] != lagged.UNKNOWN) != row.mask[ix]):
        raise ValueError("Unknown forecast area at a long lead")
    if native:
        wind, valid, position, offset = weather
        if wind.shape != (n // 3, 5, parcel.SIZE, parcel.SIZE, 2):
            raise ValueError("Expected wind over all five hours")
    else:
        idx, uv, known = weather
        if not np.array_equal(idx, ix):
            raise ValueError("Changed pressure leads")
    maps = {k: row.m.copy() for k in ARMS}
    for z, i in enumerate(ix):
        old = history[i, 0]
        mask = row.mask[i]
        previous = np.where(mask, old.astype("f") / 4, 0)
        if not np.any(mask & (old >= 80)):
            continue
        current = row.m[i]
        b = np.stack([previous, row.b[i]])
        c = np.stack([previous, current])
        if native:
            block, which = divmod(int(i), 3)
            pred = supply_extent.predict(
                b,
                c,
                mask,
                wind[block, which : which + 3],
                valid[block],
                position[block],
                offset[block],
            )
        else:
            pred = pressure(previous, current, mask, uv[z], known[z])
        out = supply_maps.project(int(row.h[i]), b, c, mask, pred)
        if (
            np.any((out >= 5) != (current >= 5))
            or np.any((out >= 20).sum((1, 2)) != (current >= 20).sum())
            or not np.array_equal(out[-1], out[-2])
        ):
            raise ValueError("Unplanned intensity change")
        for k, value in zip(ARMS, out[1:-1], strict=True):
            maps[k][i] = value
    for m in maps.values():
        row.validate(m)
    return maps


def issue(root: Path, g: str, pin: str, native: bool) -> None:
    if (
        g not in history_maps.PRIOR
        or (native and g == "triplets")
        or wind_archive.START != supply_maps.START
    ):
        raise ValueError("Historical launches required")
    cv2.setNumThreads(1)
    source = history_maps.Forecasts(root, g)
    if native:
        ref = source.ref
        records = archive.complete(root, ref.info, satellite.PLANS[g], "physics", pin)
        if set(map(int, records)) != set(source.issues):
            raise ValueError("Unpaired launches")
    else:
        winds = wind_archive.Source(root, g, pin, source.issues)
    prefix = "flow6-" if native else "level-"
    method = {
        "native": native,
        "pressure_or_physics": pin,
        "gentle": timing_paths.CENTER[g],
        "history": history_maps.PRIOR[g],
        "source": digest(Path(__file__)),
        "modules": {
            mod.__name__: digest(Path(mod.__file__))
            for mod in (
                history_maps,
                lagged,
                parcel,
                supply,
                supply_extent,
                supply_maps,
                transport,
                wind_archive,
                physics,
            )
        },
    }
    targets = {
        k: window_maps.Writer(root, g, prefix + k, {**method, "rank": k}, source.issues)
        for k in ARMS
    }
    for j, t in enumerate(source.issues, 1):
        row, prior = source.get(t)
        if arrays.training_split(t, row.h) != (2024 if g == "extra" else 2025):
            raise ValueError("Wrong forecast year")
        if native:
            src, _, key = archive.check(
                root, ref.info, satellite.PLANS[g], t, "physics", records[str(t)]
            )
            fields = prepare(src, key, ref.info, row)
        else:
            fields = winds.get(row)
        preds = predict(row, prior, fields, native)
        for k, writer in targets.items():
            writer.save(row, preds[k])
        if j == 1 or j % 8 == 0:
            LOG.info("Full-window %s %s %s/%s", prefix, g, j, len(source.issues))
    for wr in targets.values():
        wr.finish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=history_maps.PRIOR)
    arg = parser.add_mutually_exclusive_group(required=True)
    arg.add_argument("--physics")
    arg.add_argument("--pressure")
    a = parser.parse_args()
    issue(a.root, a.group, a.physics or a.pressure, bool(a.physics))
