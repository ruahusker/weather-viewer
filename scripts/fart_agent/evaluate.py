"""Read-only comparison after the prospective Northeast experiment has been sealed.

No forecasts from this module can enter the packet or either solver. Report
every timestamp with the same radar and gauge support across all arms.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains import grids
from scripts.fart_agent import files as f
from scripts.fart_agent import issue
from scripts.fart_storm.recount import windows

LOG = logging.getLogger(__name__)
PLAN = "681766b54719d00ba0cb9027e53cd792fd9c8a56558d45727475dad9f1bec97c"
SNAP = "9ef280c7bd81b3769af742d161588aace04a8dd779cb82436a0be9dd7b8f2af2"
START = f.initial(f.ISSUE)
MAPS = {
    "reflectivity": "reflectivity",
    "refl_1km": "refl_1km",
    "precip": "precip_mm",
    "temp_2m": "temp_c",
    "dewpoint_2m": "dew_c",
}
RADAR = {"reflectivity": "composite", "refl_1km": "km"}
THRESHOLDS = (5, 20, 35)
NAMES = ("r29a", *issue.ARMS)
SCORED = ("precip_mm", "temp_c", "dew_c")


def sealed(home: Path, proof: str) -> tuple[dict, dict]:
    r = f.check(home / f"sealed-{f.ISSUE}.json", proof)
    if (
        r["issue"] != f.ISSUE
        or r["plan"] != PLAN
        or not START <= datetime.fromisoformat(r["received"]) < f.END
    ):
        raise ValueError("Only the prospective, sealed forecast is eligible")
    a = issue.verify(home, f.ISSUE, r["forecast"], PLAN, r["sensors"], r["choices"])
    return r, a


def convert(key: str, field: np.ndarray) -> np.ndarray:
    if key not in MAPS or not np.isfinite(field).all():
        raise ValueError("Invalid reference field")
    if key in ("temp_2m", "dewpoint_2m"):
        return (field - 32) / 1.8
    if key == "precip":
        return field * 25.4
    return field


def reference(home: Path, proof: str, data: Path) -> str:
    r, _ = sealed(home, proof)
    now = datetime.now(UTC)
    if not datetime.fromisoformat(r["received"]) <= now < START + timedelta(hours=1):
        raise ValueError("Cannot capture a prospective control after verification")
    base = data / "plains/conus/promotion/r29a"
    if f.hash_file(base / "snapshot.sha256") != SNAP:
        raise ValueError("Changed release")
    for module in (
        "publish",
        "refl_gen",
        "echo_blend",
        "storm_model",
        "winter",
        "precip",
        "products",
    ):
        source = Path("plains") / (module + ".py")
        if f.hash_file(base / source) != f.hash_file(Path("pipeline") / source):
            raise ValueError("Published source mismatch")
    read = grids.Reader(data / "plains/grids", f.ISSUE)
    ids = grid.indices()[f.window(f.N)]
    if not read.extended or ids.min() < 0:
        raise ValueError("Different forecast geometry")
    arrays = {}
    dates = {}
    for key, dest in MAPS.items():
        if not set(f.HOURS).issubset(read.hours[key]):
            raise ValueError("Operational output incomplete")
        times = []
        rows = []
        for h in f.HOURS:
            image = data / "rendered/plains" / f.ISSUE / key / f"f{h:02d}.webp"
            rendered = datetime.fromtimestamp(image.stat().st_mtime, UTC)
            if not START <= rendered <= now or rendered >= START + timedelta(hours=h):
                raise ValueError("Operational map too late")
            times.append(rendered.isoformat())
            rows.append(convert(key, read._row(key, h)[ids]))
        dates[key] = times
        arrays[dest] = np.stack(rows)
    return f.record(
        home / "reference.json",
        {
            "seal": proof,
            "release": SNAP,
            "rendered": dates,
            "capture": now.isoformat(),
            "source": f.hash_file(Path(__file__)),
            "reference": f.arrays(home / "reference.npz", arrays),
        },
    )


def forecasts(home: Path, proof: str, baseline: str) -> dict:
    _, arms = sealed(home, proof)
    b = f.check(home / "reference.json", baseline)
    path = home / "reference.npz"
    if (
        b["seal"] != proof
        or b["release"] != SNAP
        or b["reference"] != f.hash_file(path)
        or not START
        <= datetime.fromisoformat(b["capture"])
        < START + timedelta(hours=1)
    ):
        raise ValueError("Unrecognized operational control")
    with np.load(path, allow_pickle=False) as z:
        # Receipt keys are sorted for storage. Bind by name before the paired
        # scorer zips its counts to the registered control-first order.
        return {"r29a": dict(z), **{name: arms[name] for name in issue.ARMS}}


def observed(home: Path, when: datetime) -> tuple:
    if when - START not in (timedelta(hours=h) for h in f.HOURS) or datetime.now(
        UTC
    ) < when + timedelta(minutes=20):
        raise ValueError("Outside the radar evaluation times")
    t = when.strftime("%Y%m%d%H")
    p = home.parent / "handoff-20261228/radar" / f"radar-{t}.npz"
    pos = grid.indices()[f.window(f.N)]
    with np.load(p, allow_pickle=False) as z:
        sites = json.loads(str(z["sites"]))
        if str(z["stamp"]) != t or len(sites) < 65 or pos.min() < 0:
            raise ValueError("Unmatched radar")
        for site in sites.values():
            a, b = (datetime.fromisoformat(site[k]) for k in ("start", "end"))
            if (
                not when - timedelta(minutes=10)
                <= a
                < b
                <= when + timedelta(minutes=10)
            ):
                raise ValueError("Unmatched verification time")
        return {k: z[key][pos] for k, key in RADAR.items()}, f.hash_file(p)


def divide(a: float, b: float) -> float | None:
    return float(a / b) if b > 0 else None


def cells(actual: np.ndarray, field: np.ndarray, d: int) -> np.ndarray:
    if (
        actual.shape != field.shape
        or actual.ndim != 2
        or d not in THRESHOLDS
        or not np.isfinite(field).all()
        or np.isinf(actual).any()
    ):
        raise ValueError("Incomplete comparison")
    mask = np.isfinite(actual)
    a, b = mask & (actual >= d), mask & (field >= d)
    n = windows(mask)
    use = mask & (n >= 109)
    y = windows(a)[use] / n[use]
    p = windows(b)[use] / n[use]
    return np.array(
        [
            mask.sum(),
            a.sum(),
            b.sum(),
            (a & b).sum(),
            2 * (p * y).sum(),
            (y * y + p * p).sum(),
            use.sum(),
        ],
        dtype="d",
    )


def scores(counts: np.ndarray) -> dict:
    n, w, p, h, m, q, centers = counts
    if not (
        0 <= h <= min(p, w)
        and p + w - h <= n
        and 0 <= m <= q + 1.0e-6
        and 0 <= centers <= n
    ):
        raise ValueError("Invalid skill counts")
    return {
        "measured": int(n),
        "centers": int(centers),
        "observed": int(w),
        "forecast": int(p),
        "hits": int(h),
        "false": int(p - h),
        "per1000": divide(1000 * (p - h), n - w),
        "far": divide(p - h, p),
        "pod": divide(h, w),
        "csi": divide(h, p + w - h),
        "fss33": divide(m, q),
    }


def incremental(base: dict, arm: dict) -> dict:
    if any(base[k] != arm[k] for k in ("measured", "observed", "centers")):
        raise ValueError("Unpaired observations")
    delta = {
        k: None if base[k] is None or arm[k] is None else arm[k] - base[k]
        for k in ("fss33", "far", "per1000", "csi", "pod")
    }
    delta["within_limits"] = all(
        delta[k] is not None and delta[k] <= v for k, v in (("per1000", 3), ("far", 0))
    )
    return delta


def radar_summary(arms: dict, truth: list[dict]) -> dict:
    if tuple(arms) != NAMES or not 1 <= len(truth) <= 4:
        raise ValueError("Calendar or arms changed")
    card = {}
    for key in RADAR:
        row = {}
        for d in THRESHOLDS:
            z = np.array(
                [
                    [cells(y[key], arm[key][i], d) for arm in arms.values()]
                    for i, y in enumerate(truth)
                ]
            )
            q = {}
            for h, group in enumerate([*z, z.sum(0)]):
                s = {name: scores(a) for name, a in zip(NAMES, group, strict=True)}
                for a, b in (
                    ("r29a", "physics"),
                    ("r29a", "agent"),
                    ("physics", "agent"),
                ):
                    s[f"{b}-{a}"] = incremental(s[a], s[b])
                q[str(h + 1) if h < len(z) else "pooled"] = s
            row[str(d)] = q
        card[key] = row
    return card


def read_station(data: Path, t: datetime, ids: np.ndarray) -> tuple[dict, str]:
    path = data / "plains/conus/live/surface" / t.strftime("%Y%m%d%H.npy")
    signature = f.hash_file(path)
    if datetime.now(UTC) < t + timedelta(minutes=16):
        raise ValueError("Not available yet")
    z = np.load(path, allow_pickle=False)[ids].astype("d")
    if f.hash_file(path) != signature:
        raise ValueError("Reports changing during read")
    return {
        "precip_mm": np.round(z[:, 8], 2) * 25.4,
        "temp_c": (z[:, 0] - 32) / 1.8,
        "dew_c": (z[:, 1] - 32) / 1.8,
    }, signature


def summary(actual: np.ndarray, predicted: np.ndarray) -> dict:
    if (
        actual.shape != predicted.shape
        or not np.isfinite(predicted).all()
        or np.isinf(actual).any()
    ):
        raise ValueError("Inconsistent station cases")
    measured = np.isfinite(actual)
    error = predicted[measured] - actual[measured]
    return {
        "n": int(measured.sum()),
        "bias": float(error.mean()) if error.size else None,
        "mae": float(np.abs(error).mean()) if error.size else None,
        "observed_mean": float(actual[measured].mean()) if error.size else None,
        "forecast_mean": float(predicted[measured].mean()) if error.size else None,
    }


def stations(home: Path, proof: str, data: Path, arms: dict, when: list) -> tuple:
    r = f.check(home / f"sealed-{f.ISSUE}.json", proof)
    obs = f.packet(home, f.ISSUE, r["sensors"])
    station = obs["station"]
    path = data / "plains/conus/sites.json"
    if (
        f.hash_file(path)
        != f.check(home / f"observed-{f.ISSUE}.json", r["sensors"])["source"]["catalog"]
    ):
        raise ValueError("Station network changed")
    locations = json.loads(path.read_bytes())["surface"]
    x, y = station[:, :2].round().astype("i4").T - f.PAD
    ids = np.where(
        (x >= 0)
        & (x < f.N)
        & (y >= 0)
        & (y < f.N)
        & np.array([a["asos"] for a in locations])
    )[0]
    records = [read_station(data, t, ids) for t in when]
    scored = {}
    values = {"ids": ids}
    for k in SCORED:
        actual = np.stack([z[k] for z, _ in records])
        if k == "precip_mm":
            actual[:, [not locations[j]["gauge"] for j in ids]] = np.nan
        values[k] = actual
        rows = {}
        for name, a in arms.items():
            z = a[k][: len(when), y[ids], x[ids]]
            rows[name] = {
                str(i + 1): summary(s, t)
                for i, (s, t) in enumerate(zip(actual, z, strict=True))
            }
            rows[name]["pooled"] = summary(actual, z)
            if len(when) == 4 and k == "precip_mm":
                rows[name]["total"] = summary(actual.sum(0), z.sum(0))
        scored[k] = rows
    return scored, values, [sig for _, sig in records]


def evaluate(
    home: Path, proof: str, data: Path, baseline: str, hours: int, final: bool
) -> str:
    if hours not in f.HOURS:
        raise ValueError("Unknown horizon")
    when = [START + timedelta(hours=h) for h in range(1, hours + 1)]
    if final and (hours != 4 or datetime.now(UTC) < when[-1] + timedelta(minutes=73)):
        raise ValueError("Allow the last ASOS revision to arrive")
    arms = forecasts(home, proof, baseline)
    obs = [observed(home, t) for t in when]
    results = radar_summary(arms, [v for v, _ in obs])
    station, reports, hashes = stations(home, proof, data, arms, when)
    path = home / f.ISSUE / ("final" if final else f"through-{hours}")
    path.mkdir(exist_ok=True)
    reports.update({key: np.stack([v[key] for v, _ in obs]) for key in RADAR})
    return f.record(
        path / "report.json",
        {
            "seal": proof,
            "reference": baseline,
            "revised": final,
            "hours": hours,
            "station_files": hashes,
            "radar_files": [s for _, s in obs],
            "source": f.hash_file(Path(__file__)),
            "as_of": when[-1].isoformat(),
            "verification": f.arrays(path / "observed.npz", reports),
            "radar": results,
            "stations": station,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("proof")
    p.add_argument("--data", type=Path, default=Path("data"))
    cmd = p.add_subparsers(dest="action", required=True)
    cmd.add_parser("capture")
    test = cmd.add_parser("compare")
    test.add_argument("baseline")
    test.add_argument("hours", type=int)
    test.add_argument("--final", action="store_true")
    opts = vars(p.parse_args())
    fn = reference if opts.pop("action") == "capture" else evaluate
    LOG.info("Evidence %s", fn(**opts))
