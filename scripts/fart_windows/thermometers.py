"""Recover identical station temperatures for post-hoc timing comparisons."""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_astra import (
    archive,
    runner,
    schedule,
    seal,
    verify,
)
from scripts.fart_astra import station_compare as station
from scripts.fart_moisture import points
from scripts.fart_moisture.surface_pairs import Observations
from scripts.fart_windows import extract, gauges

LOG = logging.getLogger(__name__)
STATION = "3404ae920fcb25805715dd30d83589028f1341950b3dcbb7d303b1a8ccccc14a"
SEAL = "9b6d100b1ec956f55caaba03da587a1d0794986c44aeb626827466c267356798"
MODELS = ("fart", "program", "astra")
HOURS = 60


def recount(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Match the first six original statistics in Celsius at each hour."""
    if (
        p.shape != (3, HOURS, y.shape[-1])
        or y.shape != p.shape[1:]
        or not np.isfinite(p).all()
    ):
        raise ValueError("Invalid station alignment")
    err = p - y[None]
    valid = np.isfinite(y)[None]

    def total(z: np.ndarray) -> np.ndarray:
        return np.where(valid, np.broadcast_to(z, p.shape), 0).sum(-1, dtype="d")

    return np.stack(
        [total(x) for x in (valid, np.abs(err), err, err**2, y, p)], axis=-1
    ).swapaxes(0, 1)


def load(root: Path, pin: str) -> dict:
    folder = extract.home(root) / "temperature"
    meta = f.check(folder / "temperatures.json", pin)
    data = folder / "temperatures.npz"
    if (
        meta["code"] != f.hash_file(Path(__file__))
        or meta["reference"] != STATION
        or f.hash_file(data) != meta["data"]
    ):
        raise ValueError("Unexpected station forecast collection")
    with np.load(data, allow_pickle=False) as block:
        return dict(block)


def run(root: Path) -> str:
    batch, receipt, plan = verify.locked(root, SEAL)
    counts = f.check(batch / "station-counts.json", STATION)
    drivers = f.check(root / "storm/reserve/stations-receipt.json", station.DRIVERS)
    if (
        counts["code"] != f.hash_file(Path(station.__file__))
        or counts["seal"] != SEAL
        or counts["counts"] != f.hash_file(batch / "station-counts.npz")
        or f.hash_file(Path("data/plains/conus/sites.json")) != schedule.CATALOG
    ):
        raise ValueError("Changed station comparison")
    ids = np.array(plan["station_ids"])
    gauges_ok = np.array(plan["gauges"])
    i, k = np.unravel_index(plan["station_pixels"], runner.SHAPE)
    grid = points.SiteGrid(points.Weights(), {"rows": i.tolist(), "cols": k.tolist()})
    obs = Observations(2026, ids)
    ref = gauges.forecasts(root, 2026)
    stamps = np.array(archive.CALENDAR)
    if not np.array_equal(ref["ids"], ids) or not np.array_equal(ref["issues"], stamps):
        raise ValueError("Mismatch with gauge network")
    with np.load(batch / "station-counts.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(stamps, z["dates"])
        reference = z["values"][:, :, :, station.ORDER.index("temp"), :6]
    readings = []
    predictions = []
    diffs = []
    for row, t0 in enumerate(stamps):
        t = int(t0)
        at = t - obs.start
        now, fart = station.guide(root, t, drivers["files"][str(t)], grid)
        if (
            at < 23
            or at + 60 >= len(obs.data)
            or not np.array_equal(now, obs.data[at], equal_nan=True)
        ):
            raise ValueError("Changed initial observation")
        raw = obs.data[at + 1 : at + 61, ids].astype("d")
        flags = obs.gauge[at + 1 : at + 61, ids] & gauges_ok
        if (
            hashlib.sha256(raw.tobytes() + flags.tobytes()).hexdigest()
            != counts["stations"][str(t)]
        ):
            raise ValueError("Changed reports")
        previous = obs.data[at - 23 : at + 1, ids, 0].astype("d")
        c = (np.concatenate([previous, raw[:, :, 0]]) - 32) / 1.8
        readings.append(c)
        fields = [fart[:, 0]]
        for mode in seal.MODES:
            path = batch / "results" / mode / runner.stamp(t) / "sample.npz"
            _, a = seal.ensure_arrays(path, receipt["records"][str(t)][mode]["sample"])
            fields.append(station.recovery(a)[:, 0])
        forecast = np.stack(fields)
        predictions.append(forecast)
        result = recount(c[24:], forecast)
        np.testing.assert_allclose(result, reference[row], atol=1e-8, rtol=0)
        diffs.append(float(np.max(np.abs(result - reference[row]))))
        LOG.info(
            "Thermometer replay %02d/%02d %s", row + 1, len(stamps), runner.stamp(t)
        )
    folder = extract.home(root) / "temperature"
    folder.mkdir(exist_ok=True)
    values = {
        "temperature": np.stack(readings),
        "dates": stamps,
        "ids": ids,
        "forecast": np.stack(predictions),
    }
    digest = f.arrays(folder / "temperatures.npz", values)
    return f.record(
        folder / "temperatures.json",
        {
            "reference": STATION,
            "programs": SEAL,
            "data": digest,
            "units": "C",
            "models": MODELS,
            "readings_at": ["-23", "60"],
            "forecasts_at": ["1", "60"],
            "issues": len(stamps),
            "stations": len(ids),
            "paired": int(reference[:, :, 0, 0].sum()),
            "max_difference": max(diffs),
            "rechecked": int(reference.size),
            "code": f.hash_file(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    LOG.info("Temperatures %s", run(p.parse_args().root))
