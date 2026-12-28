"""Stream previously unused surface launch hours through the pinned FART ensemble.

Only the surface branch is consumed. Its weather variables are produced before
the separate upper-air adjustment at the long-range transition. Never pass
station outcomes into the issued calculation.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from scripts.fart_agent import files as f
from scripts.fart_analysis import drivers
from scripts.fart_moisture import forecasts, points
from scripts.fart_windows import cooling, instruments
from scripts.fart_windows import extract as ex
from scripts.fart_windows import new_dates as nd

LOG = logging.getLogger(__name__)


def separate(previous: np.ndarray) -> np.ndarray:
    """Greedy calendar uses only launch times, independently of measurements."""
    ts = np.arange(
        np.datetime64("2026-01-03T02", "h").astype(int),
        np.datetime64("2026-12-20T23", "h").astype(int),
        4,
    )
    if previous.ndim != 1 or np.unique(previous).size != 194:
        raise ValueError("Prior clocks")
    eligible = ts[(abs(ts[:, None] - previous) > 60).all(1)]
    result = []
    for h in eligible:
        if not result or h - result[-1] > 84:
            result.append(h)
    if len(result) != 31:
        raise ValueError("Wrong issue calendar")
    return np.array(result)


def times(root: Path) -> np.ndarray:
    old = np.r_[ex.dates(2026, ex.sites(root)), nd.calendar(root, "separate")]
    return separate(old)


def sites(root: Path, extra: bool) -> tuple:
    roster = ex.sites(root)
    rows, cols = np.unravel_index(roster["station_pixels"], ex.SHAPE)
    other = instruments.inventory() if extra else []
    if extra and len(other) != nd.CRN:
        raise ValueError("Independent sites changed")
    grid = points.SiteGrid(
        points.Weights(),
        {
            "cols": cols.tolist() + [s["col"] for s in other],
            "rows": rows.tolist() + [s["row"] for s in other],
        },
    )
    return grid, np.array(roster["station_ids"]), other


def digest(values: list[np.ndarray]) -> str:
    h = hashlib.sha256()
    for field in values:
        x = np.ascontiguousarray(field)
        h.update(str((x.dtype.str, x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def replay(root: Path, ts: np.ndarray, extra: bool) -> tuple:
    anchor = f.check(root / "drivers.json", ex.DRIVERS)
    if (
        anchor["device"] != "mps"
        or anchor["batch"] != 4
        or anchor["torch"] != str(torch.__version__)
        or anchor["forecast_source"] != f.hash_file(Path(forecasts.__file__))
        or drivers.HORIZON != 60
    ):
        raise ValueError("M5 model or environment mismatch")
    grid, ids, other = sites(root, extra)
    data = forecasts.Inputs(int(ts.min() - 16), int(ts.max()))
    engine = forecasts.Frozen("mps")
    samples = []
    initial = []
    seals = {}
    for b in range(0, len(ts), 4):
        block = ts[b : b + 4]
        window = data.hist.inputs(block)
        if not np.array_equal(window.hours - window.age, drivers.clocks(block)[-1]):
            raise ValueError("Unexpected sounding time")
        surface, anchors, upper = engine.predict(data, block, drivers.HOURS)
        for j, h in enumerate(block):
            t = int(h)
            obs = window.surface[j, 0]
            recent = window.upper[j, 0]
            w = drivers.Window(np.array([t]), obs[None, None], recent[None, None])
            raw, air = [
                drivers.interpolate_profiles(w, q[None])[0]
                for q in (anchors[j], upper[j])
            ]
            w0 = grid.begin(obs[None], t, drivers.HOURS, surface[j], raw, air)
            fields = []
            for lead in range(1, 61):
                _, _, (x, _, _) = grid.prepare(
                    w0, t, lead, surface[j, lead], raw[lead], air[lead], True
                )
                fields.append(x[:, nd.CHOICE].T.copy())
            samples.append(np.stack(fields, axis=1).astype("f"))
            initial.append(obs[ids][:, [0, 8]])
            seals[str(t)] = {
                "launch": digest([obs, recent]),
                "prediction": digest([surface[j], anchors[j], upper[j]]),
                "sounding": int(t - window.age[j]),
            }
        LOG.info("Projected %s / %s", len(samples), len(ts))
    out = np.stack(samples)
    if (
        out.shape != (len(ts), len(nd.FIELDS), 60, len(ids) + len(other))
        or not np.isfinite(out).all()
        or np.any((out[:, 5:] < 0) | (out[:, 5:] > 1))
    ):
        raise ValueError("Incomplete station fields")
    return {
        "fields": out,
        "ids": ids,
        "issues": ts,
        "start": np.stack(initial).astype("f"),
    }, {
        "external": other,
        "sources": seals,
        "drivers": ex.DRIVERS,
        "code": f.hash_file(Path(__file__)),
        "grid": f.hash_file(Path(points.__file__)),
        "torch": str(torch.__version__),
    }


def location(root: Path) -> Path:
    return ex.home(root) / "duration"


def run(root: Path, proof: str | None = None) -> str:
    d = location(root)
    d.mkdir(parents=True, exist_ok=True)
    if proof is None:
        m, z = nd.read(root, "training", cooling.TRAIN)
        a, b = replay(root, z["issues"][:8], False)
        np.testing.assert_array_equal(a["ids"], z["ids"])
        np.testing.assert_array_equal(a["start"], z["start"][:8])
        if b["grid"] != m["grid"]:
            raise ValueError("Changed interpolation")
        errs = np.max(np.abs(a["fields"] - z["fields"][:8]), axis=(0, 2, 3))
        LOG.info("Maximum differences %s", errs)
        if errs.max() > 0.001 or errs[-2:].max() > 1.0e-5:
            raise ValueError("Different station predictions")
        return f.record(
            d / "check.json",
            dict(
                b,
                archive=cooling.TRAIN,
                maximum=dict(zip(nd.FIELDS, errs.tolist(), strict=True)),
                count=int(a["fields"].size),
            ),
        )
    verified = f.check(d / "check.json", proof)
    if (
        verified["code"] != f.hash_file(Path(__file__))
        or verified["archive"] != cooling.TRAIN
    ):
        raise ValueError("Not the tested forecast")
    z, m = replay(root, times(root), True)
    sig = f.arrays(d / "weather.npz", z)
    return f.record(
        d / "weather.json",
        dict(
            m,
            check=proof,
            data=sig,
            issued=datetime.now(UTC).isoformat(),
            dates=z["issues"].tolist(),
            fields=nd.FIELDS,
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--proof")
    torch.set_num_threads(1)
    LOG.info("Replay %s", run(**vars(parser.parse_args())))
