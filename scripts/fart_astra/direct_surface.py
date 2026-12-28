"""Extra ASOS checks for the two locked 2026-12-28 direct trials.

Use the station reports tied to the original score, with the initial
observations from the actual forecast packet as the persistence reference.
All comparisons here are secondary and cannot change an issued grid.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import logging
from datetime import timedelta
from pathlib import Path

import numpy as np

from scripts.fart_agent import evaluate as metrics
from scripts.fart_agent import files as f
from scripts.fart_astra import (
    audit,
    direct,
    observations,
    prevalid,
    prospective,
    reference,
    score,
)

LOG = logging.getLogger(__name__)
MM_PER_IN = 25.4
MPS = 0.44704
CALM = MPS
FIELDS = ("temp", "dew", "speed", "gust", "mslp", "rain")
OBSERVED = "observed"
NAMES = (*direct.NAMES, OBSERVED)
LEVELS = (0.01, 0.1)


def paired(y: np.ndarray, p: dict, valid: np.ndarray | None = None) -> tuple:
    """Clip all arms to precisely the same finite report locations."""
    if set(p) != set(direct.NAMES) or np.isinf(y).any():
        raise ValueError("Missing arm or invalid observation")
    common = np.isfinite(y)
    for k, v in p.items():
        if (
            v.shape != y.shape
            or np.isinf(v).any()
            or (k != "hold" and np.isnan(v).any())
        ):
            raise ValueError("Missing prediction")
        common &= np.isfinite(v)
    if valid is not None:
        if valid.shape != y.shape or valid.dtype != np.bool_:
            raise ValueError("Bad subset")
        common &= valid
    return y[common], {k: v[common] for k, v in p.items()}


def scalar(y: np.ndarray, p: dict) -> dict:
    a, b = paired(y, p)
    return {k: metrics.summary(a, v) for k, v in b.items()}


def wet(y: np.ndarray, p: dict, inches: float) -> dict:
    """Use the native 0.01 inch reporting convention at a common mm cutoff."""
    a, b = paired(y, p)
    if inches not in LEVELS or (a < 0).any() or any((v < 0).any() for v in b.values()):
        raise ValueError("Unknown precipitation threshold or negative water")
    threshold = inches * MM_PER_IN
    # Catch the nearest float32 representation of an exact reporting threshold.
    on = np.round(a, 6) >= threshold
    result = {}
    for k, v in {**b, "dry": np.zeros_like(a)}.items():
        called = np.round(v, 6) >= threshold
        hits = int(np.sum(on & called))
        false = int(np.sum(~on & called))
        missed = int(on.sum()) - hits
        result[k] = {
            "reports": int(a.size),
            "observed": int(on.sum()),
            "forecast": int(called.sum()),
            "hits": hits,
            "missed": missed,
            "false": false,
            "pod": metrics.divide(hits, hits + missed),
            "far": metrics.divide(false, hits + false),
            "csi": metrics.divide(hits, hits + false + missed),
            "wet": metrics.summary(a[on], v[on]),
            "all": metrics.summary(a, v),
        }
    return result


def components(speed: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Wind from north has negative v. Missing direction is valid only when calm."""
    if (
        speed.shape != direction.shape
        or not np.isfinite(speed).all()
        or np.any(speed < 0)
        or np.isinf(direction).any()
    ):
        raise ValueError("Bad speed or direction")
    if ((direction < 0) | (direction > 360)).any():
        raise ValueError("Invalid wind bearing")
    theta = np.deg2rad(direction)
    return np.stack([-speed * np.sin(theta), -speed * np.cos(theta)], axis=-1)


def vectors(data: dict) -> dict:
    """Site speed and bearing reconstruct r29a, east and north are supplied elsewhere."""
    if set(data) != set(NAMES):
        raise ValueError("Missing vector series")
    winds = {}
    for name, q in data.items():
        s = q["speed"]
        v = (
            components(s, q["direction"])
            if name == "r29a"
            else np.stack([q["u"], q["v"]], axis=-1)
        )
        if (
            v.shape != s.shape + (2,)
            or np.isinf(v).any()
            or np.isinf(s).any()
            or np.any(s < 0)
        ):
            raise ValueError("Malformed wind")
        winds[name] = np.where((s < CALM)[..., None], 0.0, v)
    y = winds[OBSERVED]
    eligible = np.isfinite(y).all(axis=-1)
    if any(v.shape != y.shape for v in winds.values()):
        raise ValueError("Different wind supports")
    ok = np.logical_and.reduce([np.isfinite(v).all(axis=-1) for v in winds.values()])
    use = ok & (np.linalg.norm(y, axis=-1) >= 5 * MPS)
    for name in direct.NAMES:
        use &= np.linalg.norm(winds[name], axis=-1) >= CALM
    report = {}
    for name in direct.NAMES:
        v = winds[name]
        diff = np.linalg.norm(v[ok] - y[ok], axis=-1)
        obs, fc = y[use], v[use]
        turn = fc[:, 0] * obs[:, 1] - fc[:, 1] * obs[:, 0]
        dot = (obs * fc).sum(axis=1)
        deg = np.degrees(np.abs(np.arctan2(turn, dot)))
        report[name] = {
            "observed": int(eligible.sum()),
            "n": int(diff.size),
            "mean_error_mps": float(diff.mean()) if diff.size else None,
            "bearing_n": int(deg.size),
            "mean_angle_deg": float(deg.mean()) if deg.size else None,
            "missing_noncalm": int((eligible & ~np.isfinite(v).all(axis=-1)).sum()),
        }
    return report


def comparison(data: dict) -> dict:
    def predictions(k: str) -> dict:
        return {n: data[n][k] for n in direct.NAMES}

    y = data[OBSERVED]
    return {
        "continuous": {k: scalar(y[k], predictions(k)) for k in FIELDS},
        "wind": vectors(data),
        "liquid": {str(d): wet(y["rain"], predictions("rain"), d) for d in LEVELS},
    }


def totals(data: dict, h: int) -> dict:
    """A gap anywhere in a gauge series excludes it from that lead's total."""
    y = data[OBSERVED]["rain"][:h].sum(axis=0)
    pred = {k: data[k]["qpf"][h - 1] for k in direct.PAIR}
    pred["hold"] = h * data["hold"]["rain"][0]
    return {str(d): wet(y, pred, d) for d in LEVELS}


def observed(x: np.ndarray, valid: np.ndarray) -> dict:
    out = score.surface(x, valid)
    out.update(u=x[:, 2].astype("d") * MPS, v=x[:, 3].astype("d") * MPS)
    return out


def read_pinned(source: Path, sig: str, folder: Path) -> np.ndarray:
    """Keep an exact copy of the station revision used for this comparison."""
    if len(sig) != 64 or any(c not in "0123456789abcdef" for c in sig):
        raise ValueError("Bad observation signature")
    path = folder / (sig + ".npy")
    if path.is_symlink() or source.is_symlink():
        raise ValueError("Linked report")
    raw = (path if path.exists() else source).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sig:
        raise ValueError("Surface data changed. Use the updated main score")
    x = np.load(io.BytesIO(raw), allow_pickle=False)
    if x.ndim != 2 or x.shape[1] != 16 or np.isinf(x).any():
        raise ValueError("Bad surface data")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    if f.hash_file(path) != sig:
        raise ValueError("Surface archive not preserved")
    return x


def extract(lab: Path, report: Path, proof: str, data: Path) -> tuple:
    ev = direct.Evidence(lab, report, proof)
    home = report.parent
    base = f.check(home / "reference.json", ev.score["control"])
    packet = lab / "raw" / ev.stamp / "weather.npz"
    receipt = f.check(home / "sealed.json", ev.score["seal"])
    if ev.score["scorer"] != f.hash_file(Path(score.__file__)):
        raise ValueError("Scoring code changed")
    if ev.stamp == prospective.ISSUE:
        manifest = f.check(home / "manifest.json", receipt["manifest"])
        obs = manifest["inputs"]
        if ev.score["hours"] > 24 or ev.score["seal"] != prevalid.SEALED:
            raise ValueError("Outside the prospective comparison")
        prevalid.run(home, ev.score["control"])
    else:
        obs = audit.OBS
    sensors = f.check(packet.parent / "receipt.json", obs)
    if sensors["packet"] != f.hash_file(packet):
        raise ValueError("Observation packet changed")
    ids, pixels, gauges = score.indices(
        data / "sites.json", sensors["sources"]["catalog"]
    )
    with np.load(packet, allow_pickle=False) as z:
        start = observed(z["asos"][-1, ids], gauges)
    for k in (*score.UNIT, "direction"):
        loc = ev.reader.storage.path(reference.MET[k])
        if f.hash_file(loc) != base["files"][loc.name]:
            raise ValueError("Station grid altered")
    times = []
    for h, s in enumerate(ev.score["sources"], start=1):
        at = ev.at + timedelta(hours=h)
        if at.isoformat() != s["time"]:
            raise ValueError("Different verification time")
        name = f"out/f{h:03}.npz"
        file = lab / "lab" / name
        if f.hash_file(file) != ev.files[name]:
            raise ValueError("Forecast changed")
        q = audit.take(
            file, ev.mask, ["u", "v", "temp", "dew", "rain", "qpf", "mslp", "gust"]
        )
        q["speed"] = np.hypot(q["u"], q["v"])
        source = data / "live/surface" / (at.strftime(observations.LEX) + ".npy")
        y = read_pinned(source, s["surface"], home.parent / "surface")
        points = {
            "astra": {k: v[pixels].astype("d") for k, v in q.items()},
            "r29a": {
                k: score.convert(k, ev.reader._row(reference.MET[k], h)[pixels]).astype(
                    "d"
                )
                for k in (*score.UNIT, "direction")
            },
            "observed": observed(y[ids], gauges),
            "hold": start,
        }
        times.append(points)
    _, baseline = score.aggregate([{} for _ in times], times)
    if baseline != ev.score["stations"]:
        raise ValueError("Failed to reproduce the original stations")
    all_data = {
        key: {k: np.stack([t[key][k] for t in times]) for k in times[0][key]}
        for key in NAMES
    }
    return all_data, ev.stamp, obs


def run(
    lab: Path, report: Path, proof: str, data: Path = Path("data/plains/conus")
) -> str:
    measured, stamp, obs = extract(lab, report, proof, data)
    hours = len(measured[OBSERVED]["temp"])
    by_lead = {}
    for start, end in direct.BANDS:
        if start > hours:
            break
        cut = min(end, hours)
        band = {
            name: {k: v[start - 1 : cut] for k, v in a.items()}
            for name, a in measured.items()
        }
        by_lead[f"{start}-{cut}"] = comparison(band)
    return f.record(
        report.with_name("surface-" + report.name),
        {
            "report": proof,
            "inputs": obs,
            "source": f.hash_file(Path(__file__)),
            "issue": stamp,
            "hours": hours,
            "units": score.UNIT,
            "calm_mps": CALM,
            "direction_minimum_observed_mps": 5 * MPS,
            "paired": comparison(measured),
            "bands": by_lead,
            "totals": {
                str(h): totals(measured, h)
                for h in sorted({1, 3, 6, 12, 18, 24, hours})
                if h <= hours
            },
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("proof")
    LOG.info("Direct station comparison %s", run(**vars(parser.parse_args())))
