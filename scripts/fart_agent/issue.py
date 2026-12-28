"""Run the four-hour demonstration once, with no path to weather model products."""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from pipeline import weather_indices
from pipeline.plains import thermo, winter
from scripts.fart_agent import choices, environment, motion, transport, water
from scripts.fart_agent import files as f

LOG = logging.getLogger(__name__)
ARMS = ("physics", "agent")
RULES = {
    "primary": "F04 composite 20 dBZ FSS in 11 x 11 cells, measured center and at least 109/121 measured. Compare agent minus physics, and both versus r29a.",
    "scope": "192 x 192 Albers cells centered on row 368 column 1552, 3 km. Every measured cell. No border exclusion based on an arm.",
    "timing": "2026-12-28 17Z issue. Both forecasts locked on Vibe by 17:50 UTC. Valid hours 18, 19, 20, 21 UTC. Radar volumes can end up to 10 minutes after nominal time.",
    "safeguards": "At 20 dBZ, require at most three extra false cells per 1000 clear cells and no worsening of the false share versus r29a. Record separately versus physics. Show F04 and pooled F01-04.",
    "secondary": "Both reflectivities at 5/20/35 dBZ. Hits, CSI, detection, false share, FSS33. Gauge MAE and bias for hourly precipitation in mm and four-hour totals, and 2 m temperature and dew point at ASOS. No tuning or release.",
    "sample": "One ongoing storm complex selected by 16Z observed coverage. Report a missing hour as unavailable. No general skill inference and no replacement of service.",
    "inputs": "ASOS, radiosondes, radar and static terrain. No model products or analyses. The agent gets observations only. Use one locked decision list in the same numerical program.",
}


def program() -> dict:
    modules = (
        choices,
        environment,
        motion,
        transport,
        water,
        f,
        thermo,
        winter,
        weather_indices,
    )
    return {m.__name__: f.hash_file(Path(m.__file__)) for m in modules} | {
        "issue": f.hash_file(Path(__file__))
    }


def register(home: Path, stamp: str) -> str:
    initial = f.initial(stamp)
    if stamp == f.ISSUE and (
        datetime.now(UTC) >= initial or (home / f"observed-{stamp}.json").exists()
    ):
        raise ValueError("The program must be locked before the prospective input")
    return f.record(
        home / f"plan-{stamp}.json",
        {
            "issue": stamp,
            "program": program(),
            "tests": RULES,
            "center": f.CENTER,
            "size": f.N,
            "forecast": list(f.HOURS),
            "arms": ARMS,
            "rehearsal": stamp == f.DRESS,
        },
    )


def validate(fields: dict, stats: dict) -> None:
    need = {
        "reflectivity",
        "refl_1km",
        "precip_mm",
        "total_mm",
        "snow_water_mm",
        "snow10_mm",
        "kuchera_mm",
        "temp_c",
        "dew_c",
        "wet_c",
        "ratio",
        "coverage",
        "density",
    }
    if set(fields) != need or any(
        x.shape != (4, f.N, f.N) or x.dtype != np.float32 or not np.isfinite(x).all()
        for x in fields.values()
    ):
        raise ValueError("Invalid forecast fields")
    for name in (
        "precip_mm",
        "snow_water_mm",
        "ratio",
        "coverage",
        "snow10_mm",
        "kuchera_mm",
    ):
        if fields[name].min() < 0:
            raise ValueError("Negative water, snow, coverage or ratio")
    for bigger, smaller in (
        ("reflectivity", "refl_1km"),
        ("precip_mm", "snow_water_mm"),
        ("temp_c", "wet_c"),
        ("wet_c", "dew_c"),
    ):
        if np.any(fields[bigger] < fields[smaller] - 1.0e-5):
            raise ValueError("Inconsistent diagnostic")
    if fields["coverage"].max() > 1.00001 or fields["density"].min() <= 0:
        raise ValueError("Unsupported particle coverage")
    water_mm = fields["snow_water_mm"]
    for key, increments in [
        ("total_mm", fields["precip_mm"]),
        ("snow10_mm", 10 * water_mm),
        ("kuchera_mm", water_mm * fields["ratio"]),
    ]:
        if not np.allclose(
            fields[key],
            np.cumsum(increments, axis=0, dtype="d"),
            atol=2.0e-5,
            rtol=1.0e-6,
        ):
            raise ValueError("Broken accumulation")
    if len(stats["hours"]) != 4 or any(
        row["lead"] != h
        or row["residual_per_cell_mm"] > 1.0e-7
        or row["exchange_error_mm"] > 1.0e-6
        or abs(
            stats["volume_initial_mm"]
            + row["net_boundary_mm"]
            - row["released_mm"]
            - row["volume_left_mm"]
        )
        > 1.0e-7 * f.SIZE**2
        for h, row in enumerate(stats["hours"], 1)
    ):
        raise ValueError("Invalid water accounting")


def plan(home: Path, stamp: str, pin: str) -> None:
    spec = f.check(home / f"plan-{stamp}.json", pin)
    if (
        spec["issue"] != stamp
        or spec["program"] != program()
        or spec["tests"] != RULES
        or spec["center"] != list(f.CENTER)
        or spec["arms"] != list(ARMS)
        or spec["size"] != f.N
    ):
        raise ValueError("Different program or comparison")


def valid_time(stamp: str) -> datetime:
    now = datetime.now(UTC)
    if stamp == f.ISSUE and not f.initial(stamp) <= now < f.END:
        raise ValueError("Outside prospective window")
    return now


def load_decisions(path: Path) -> dict:
    def unique(pairs: list) -> dict:
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError("Repeated decision key")
            result[k] = v
        return result

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def execute(home: Path, stamp: str, spec: str, sensors: str, decision: str) -> str:
    cv2.setNumThreads(1)
    start = time.monotonic()
    plan(home, stamp, spec)
    issued = valid_time(stamp)
    path = home / f"bands-{stamp}.json"
    if f.hash_file(path) != decision:
        raise ValueError("Different choices")
    data = f.packet(home, stamp, sensors)
    bands = choices.validate(load_decisions(path), stamp, sensors, data["radar"][-1, 0])
    dest = home / stamp
    dest.mkdir(exist_ok=True)
    if (dest / "issued.json").exists() or (home / f"sealed-{stamp}.json").exists():
        raise ValueError("Forecast already issued")
    air = environment.analyze(data)
    echo = motion.analyze(data["radar"], air)
    result = {
        "issue": stamp,
        "started": issued.isoformat(),
        "plan": spec,
        "sensors": sensors,
        "choices": decision,
        "setup_seconds": time.monotonic() - start,
        "arms": {},
        "numpy": np.__version__,
        "cv2": cv2.__version__,
    }
    for name in ARMS:
        before = time.monotonic()
        fields, stats = water.drive(data, air, echo, [] if name == "physics" else bands)
        validate(fields, stats)
        solve = time.monotonic() - before
        sha = f.arrays(dest / f"{name}.npz", fields)
        result["arms"][name] = {"stats": stats, "fields": sha, "seconds": solve}
        LOG.info("%s %s, %.2f seconds", name, sha, solve)
    result["total_seconds"] = time.monotonic() - start
    result["finished"] = valid_time(stamp).isoformat()
    return f.record(dest / "issued.json", result)


def verify(
    home: Path, stamp: str, pin: str, spec: str, sensors: str, decision: str
) -> dict:
    plan(home, stamp, spec)
    data = f.packet(home, stamp, sensors)
    path = home / f"bands-{stamp}.json"
    issued = f.check(home / stamp / "issued.json", pin)
    if (
        issued["plan"] != spec
        or issued["issue"] != stamp
        or issued["sensors"] != sensors
        or issued["choices"] != decision
        or f.hash_file(path) != decision
        or set(issued["arms"]) != set(ARMS)
    ):
        raise ValueError("Wrong forecast evidence")
    choices.validate(load_decisions(path), stamp, sensors, data["radar"][-1, 0])
    out = {}
    for name, arm in issued["arms"].items():
        file = home / stamp / f"{name}.npz"
        if f.hash_file(file) != arm["fields"]:
            raise ValueError("Changed forecast")
        with np.load(file, allow_pickle=False) as z:
            out[name] = dict(z)
        validate(out[name], arm["stats"])
    return out


def seal(
    home: Path, stamp: str, pin: str, spec: str, sensors: str, decision: str
) -> str:
    verify(home, stamp, pin, spec, sensors, decision)
    received = valid_time(stamp)
    issued = f.check(home / stamp / "issued.json", pin)
    a, b = map(datetime.fromisoformat, [issued["started"], issued["finished"]])
    if stamp == f.ISSUE and not f.initial(stamp) <= a <= b <= received < f.END:
        raise ValueError("Unverified issue timing")
    return f.record(
        home / f"sealed-{stamp}.json",
        {
            "issue": stamp,
            "forecast": pin,
            "plan": spec,
            "sensors": sensors,
            "choices": decision,
            "received": received.isoformat(),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("stamp", choices=[f.DRESS, f.ISSUE])
    cmds = parser.add_subparsers(dest="command", required=True)
    cmds.add_parser("register")
    for key in ("execute", "seal"):
        p = cmds.add_parser(key)
        if key == "seal":
            p.add_argument("pin")
        for name in ("spec", "sensors", "decision"):
            p.add_argument(name)
    opts = vars(parser.parse_args())
    fn = {"register": register, "execute": execute, "seal": seal}[opts.pop("command")]
    LOG.info("Evidence %s", fn(**opts))
