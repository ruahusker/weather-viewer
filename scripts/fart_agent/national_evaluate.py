"""Score the sealed national issue. No forecast program imports this module.

Keep the verification mask on the original 3 km grid. Use all common measured
cells for the direct counts, including locations that had weak radar support
when the forecasts were made. Compare the weather decisions first.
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
from scripts.fart_agent import continental, contrast, issue
from scripts.fart_agent import evaluate as e
from scripts.fart_agent import files as f
from scripts.fart_agent import national_issue as ni
from scripts.fart_agent import national_packet as n
from scripts.fart_unified.handoff_placement import placement

LOG = logging.getLogger(__name__)
PLAN = "cc66865ad81e5dc774781b6875e91504478e12e26d95fde6937faba76bf0e73d"


def sealed(home: Path, proof: str) -> dict:
    seal = f.check(home / "sealed.json", proof)
    if (
        seal["issue"] != n.STAMP
        or seal["plan"] != PLAN
        or not n.START <= datetime.fromisoformat(seal["time"]) < n.END
    ):
        raise ValueError("Missing national seal")
    result = ni.verify(home, seal["forecast"], PLAN, seal["packet"], seal["action"])
    if datetime.fromisoformat(result["finish"]) > datetime.fromisoformat(seal["time"]):
        raise ValueError("Inconsistent delivery time")
    return seal


def geometry(home: Path, seal: dict) -> np.ndarray:
    active = grid.mask()
    with np.load(home / "observed.npz", allow_pickle=False) as z:
        if not np.array_equal(z["active"], active):
            raise ValueError("Different national domain")
    if not np.array_equal(grid.indices()[active], np.arange(n.COUNT)):
        raise ValueError("Reordered cells")
    if f.check(home / "observed.json", seal["packet"])["issue"] != n.STAMP:
        raise ValueError("Wrong observations")
    return active


def reference(home: Path, proof: str, data: Path) -> str:
    """Capture exactly the issued r29a values after both private arms are final."""
    seal = sealed(home, proof)
    geometry(home, seal)
    now = datetime.now(UTC)
    if not datetime.fromisoformat(seal["time"]) <= now < n.VALID[0]:
        raise ValueError("Outside the control capture window")
    base = data / "plains/conus/promotion/r29a"
    if f.hash_file(base / "snapshot.sha256") != e.SNAP:
        raise ValueError("Different operational release")
    for name in (
        "publish",
        "refl_gen",
        "echo_blend",
        "storm_model",
        "winter",
        "precip",
        "products",
    ):
        program = Path("plains") / (name + ".py")
        if f.hash_file(base / program) != f.hash_file(Path("pipeline") / program):
            raise ValueError("Operational module changed")
    read = grids.Reader(data / "plains/grids", n.STAMP)
    if not read.extended or read.cells != n.COUNT or read.ready < 4:
        raise ValueError("Incomplete issued r29a map")
    arrays = {}
    dates = {}
    for name, key in e.MAPS.items():
        rows = []
        dates[name] = []
        if not set(f.HOURS).issubset(read.hours[name]):
            raise ValueError("Missing operational hour")
        for h in f.HOURS:
            image = data / "rendered/plains" / n.STAMP / name / f"f{h:02d}.webp"
            at = datetime.fromtimestamp(image.stat().st_mtime, UTC)
            if not n.START <= at <= now:
                raise ValueError("Map unavailable before capture")
            dates[name].append(at.isoformat())
            rows.append(e.convert(name, read._row(name, h)))
        array = np.stack(rows)
        if array.shape != (4, n.COUNT):
            raise ValueError("Unexpected control grid")
        arrays[key] = array
    capture = datetime.now(UTC)
    if capture >= n.VALID[0]:
        raise ValueError("Comparison would not be prospective")
    return f.record(
        home / "reference.json",
        {
            "issue": n.STAMP,
            "seal": proof,
            "release": e.SNAP,
            "capture": capture.isoformat(),
            "rendered": dates,
            "source": f.hash_file(Path(__file__)),
            "reference": f.arrays(home / "reference.npz", arrays),
        },
    )


def forecasts(home: Path, proof: str, baseline: str) -> tuple:
    seal = sealed(home, proof)
    active = geometry(home, seal)
    r = f.check(home / "reference.json", baseline)
    path = home / "reference.npz"
    if (
        r["issue"] != n.STAMP
        or r["seal"] != proof
        or r["release"] != e.SNAP
        or r["reference"] != f.hash_file(path)
        or not datetime.fromisoformat(seal["time"])
        <= datetime.fromisoformat(r["capture"])
        < n.VALID[0]
    ):
        raise ValueError("Unmatched control")
    with np.load(path, allow_pickle=False) as z:
        result = {"r29a": dict(z)}
    for name in issue.ARMS:
        with np.load(home / "forecast" / (name + ".npz"), allow_pickle=False) as z:
            result[name] = {k: z[k] for k in (*e.RADAR, *e.SCORED, "coverage")}
    if not np.array_equal(
        result["physics"]["temp_c"], result["agent"]["temp_c"]
    ) or not np.array_equal(result["physics"]["dew_c"], result["agent"]["dew_c"]):
        raise ValueError("Unexpected thermal adjustment")
    return active, result, seal


def observe(home: Path, t: datetime) -> tuple[dict, str]:
    if t not in n.VALID or datetime.now(UTC) < t + timedelta(minutes=20):
        raise ValueError("Radar not eligible")
    stamp = t.strftime("%Y%m%d%H")
    path = home.parent / "handoff-20261228/radar" / f"radar-{stamp}.npz"
    pin = f.hash_file(path)
    with np.load(path, allow_pickle=False) as z:
        sites = json.loads(str(z["sites"]))
        if str(z["stamp"]) != stamp or len(sites) < 65:
            raise ValueError("Unmatched radar")
        for s in sites.values():
            a, b = (datetime.fromisoformat(s[k]) for k in ("start", "end"))
            if not t - timedelta(minutes=10) <= a < b <= t + timedelta(minutes=10):
                raise ValueError("Radar outside verification window")
        fields = {key: z[name].astype("f") for key, name in e.RADAR.items()}
    if pin != f.hash_file(path) or any(
        v.shape != (n.COUNT,) or np.isinf(v).any() or not np.isfinite(v).any()
        for v in fields.values()
    ):
        raise ValueError("Corrupt reference radar")
    return fields, pin


def expand(
    active: np.ndarray, values: np.ndarray, missing: float = np.nan
) -> np.ndarray:
    """Restore distance between cells across inactive edges before computing FSS."""
    if (
        active.ndim != 2
        or active.dtype != bool
        or values.ndim not in (1, 2)
        or values.shape[-1] != active.sum()
    ):
        raise ValueError("Grid registration failure")
    result = np.full((*values.shape[:-1], *active.shape), missing, dtype=values.dtype)
    result[..., active] = values
    return result


def same_area(actual: np.ndarray, fields: dict, raw: dict, t: datetime) -> dict:
    """Reduce the larger forecast to the smaller wet area. Use one tie order per valid time."""
    if t not in n.VALID or tuple(fields) != e.NAMES:
        raise ValueError("Unexpected pair")
    records = {}
    for control in ("physics", "r29a"):
        names = (control, "agent")
        x = np.stack([fields[key] for key in names])
        pair = placement(actual, x, int(t.strftime("%Y%m%d%H")))
        row = {}
        for d in e.THRESHOLDS:
            raw_stats = raw[str(d)]
            counts = np.asarray(pair[str(d)], dtype="d")
            if counts[0, 1, 2] != counts[1, 1, 2]:
                raise ValueError("Matched areas differ")
            area = {}
            for name, (original, matched) in zip(names, counts, strict=True):
                target = raw_stats[name]
                if e.scores(np.append(original, target["centers"])) != target:
                    raise ValueError("Inconsistent independent recount")
                area[name] = e.scores(np.append(matched, target["centers"]))
            change = contrast.changes(actual, *x, d)
            for v in ("hits", "false"):
                if (
                    change[v + "_added"] - change[v + "_removed"]
                    != raw_stats["agent"][v] - raw_stats[control][v]
                ):
                    raise ValueError("Unpaired changes")
            row[str(d)] = {"changes": change, "equal_area": area}
        records["agent-" + control] = row
    return records


def radar(active: np.ndarray, arms: dict, obs: list[dict]) -> tuple[dict, dict]:
    if tuple(arms) != e.NAMES or not 1 <= len(obs) <= 4:
        raise ValueError("Changed calendar")
    pred = {
        name: {k: expand(active, arm[k][: len(obs)], -32.0) for k in e.RADAR}
        for name, arm in arms.items()
    }
    truth = [{k: expand(active, z[k]) for k in e.RADAR} for z in obs]
    raw = e.radar_summary(pred, truth)
    contrasts = {}
    for key in e.RADAR:
        detail = {}
        for i, y in enumerate(truth):
            hour = str(i + 1)
            scores = {str(d): raw[key][str(d)][hour] for d in e.THRESHOLDS}
            fields = {name: arm[key][i] for name, arm in pred.items()}
            pair = same_area(y[key], fields, scores, n.VALID[i])
            common = contrast.support(
                y[key],
                np.stack([fields[k] for k in issue.ARMS]),
                np.stack(
                    [expand(active, arms[k]["coverage"][i], 0.0) for k in issue.ARMS]
                ),
            )
            detail[hour] = {"paired": pair, "coverage": common}
        contrasts[key] = detail
    return raw, contrasts


def station_index(stations: np.ndarray, catalog: list[dict], ids: np.ndarray) -> tuple:
    """Use each in-domain ASOS once, with nearest cell center and no border snap."""
    if (
        stations.ndim != 2
        or len(stations) != len(catalog)
        or not np.isfinite(stations[:, :2]).all()
    ):
        raise ValueError("Unmatched station geography")
    x, y = stations[:, :2].round().astype("i4").T - f.PAD
    use = np.flatnonzero(
        (x >= 0)
        & (y >= 0)
        & (x < ids.shape[1])
        & (y < ids.shape[0])
        & np.array([s["asos"] for s in catalog], dtype=bool)
    )
    pos = ids[y[use], x[use]]
    return use[pos >= 0], pos[pos >= 0]


def weather(arms: dict, observed: dict, cells: np.ndarray) -> dict:
    if tuple(arms) != e.NAMES or set(observed) != set(e.SCORED) or np.any(cells < 0):
        raise ValueError("Missing paired weather data")
    rows = {}
    for k, actual in observed.items():
        if not 1 <= len(actual) <= 4 or actual.shape != (len(actual), len(cells)):
            raise ValueError("Station calendar mismatch")
        scores = {}
        for name, arm in arms.items():
            forecast = arm[k][: len(actual), cells]
            s = {
                str(i + 1): e.summary(y, v)
                for i, (y, v) in enumerate(zip(actual, forecast, strict=True))
            }
            s["pooled"] = e.summary(actual, forecast)
            if k == "precip_mm" and len(actual) == 4:
                # Deliberately propagate even one missing gauge hour.
                s["total"] = e.summary(actual.sum(0), forecast.sum(0, dtype="d"))
            scores[name] = s
        rows[k] = scores
    return rows


def stations(home: Path, data: Path, seal: dict, arms: dict, when: tuple) -> tuple:
    packet = f.check(home / "observed.json", seal["packet"])
    path = data / "plains/conus/sites.json"
    if f.hash_file(path) != packet["source"]["catalog"]:
        raise ValueError("Station network changed")
    catalog = json.loads(path.read_bytes())["surface"]
    with np.load(home / "observed.npz", allow_pickle=False) as z:
        points, _ = continental.locate(z)
    ids, cells = station_index(points, catalog, grid.indices())
    records = [e.read_station(data, t, ids) for t in when]
    observed = {k: np.stack([s[k] for s, _ in records]) for k in e.SCORED}
    observed["precip_mm"][:, [not catalog[i]["gauge"] for i in ids]] = np.nan
    return (
        weather(arms, observed, cells),
        dict(observed, ids=ids, cells=cells),
        [sig for _, sig in records],
    )


def compare(
    home: Path, proof: str, data: Path, baseline: str, hours: int, final: bool
) -> str:
    if hours not in f.HOURS or (
        final
        and (hours != 4 or datetime.now(UTC) < n.VALID[-1] + timedelta(minutes=73))
    ):
        raise ValueError("Invalid hour or premature ASOS revision")
    when = n.VALID[:hours]
    obs = [observe(home, t) for t in when]
    active, arms, seal = forecasts(home, proof, baseline)
    station, reports, hashes = stations(home, data, seal, arms, when)
    stats, extra = radar(active, arms, [z for z, _ in obs])
    reports.update({key: np.stack([z[key] for z, _ in obs]) for key in e.RADAR})
    dst = home / ("final" if final else f"through-{hours}")
    dst.mkdir(exist_ok=True)
    return f.record(
        dst / "report.json",
        {
            "issue": n.STAMP,
            "seal": proof,
            "reference": baseline,
            "revised": final,
            "hours": hours,
            "valid": [t.isoformat() for t in when],
            "station_files": hashes,
            "radar_files": [p for _, p in obs],
            "source": f.hash_file(Path(__file__)),
            "verification": f.arrays(dst / "observed.npz", reports),
            "radar": stats,
            "stations": station,
            "contrast": extra,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("proof")
    parser.add_argument("--data", type=Path, default=Path("data"))
    actions = parser.add_subparsers(dest="cmd", required=True)
    actions.add_parser("capture")
    score = actions.add_parser("compare")
    score.add_argument("baseline")
    score.add_argument("hours", type=int)
    score.add_argument("--final", action="store_true")
    args = vars(parser.parse_args())
    fn = reference if args.pop("cmd") == "capture" else compare
    LOG.info("Verification %s", fn(**args))
