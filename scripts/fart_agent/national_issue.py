"""Preregister, issue and independently seal the 18Z continental trial.

The signed result is permanently distinct from the earlier Northeast case.
The verifier and the graphics tools are separate downstream programs.
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from pipeline import weather_indices
from pipeline.plains import thermo, winter
from scripts.fart_agent import (
    continental,
    environment,
    footprint,
    issue,
    motion,
    packet,
    transport,
    water,
)
from scripts.fart_agent import files as f
from scripts.fart_agent import national_packet as n
from scripts.fart_agent import national_water as w

LOG = logging.getLogger(__name__)
RULES = {
    "scope": "2026122818 national active mask. F01-04 valid 19,20,21,22 UTC. Require both forecasts on Vibe before 18:50 UTC.",
    "observation": "Raw NEXRAD windows ending by HH:10, ASOS as of HH:25 through 18Z, observed 12Z soundings, terrain and geography. No forecasts.",
    "actions": "One list of up to ten observed bands. Velocity adjustment <=15 km/h, widths 65 to 260 km, condensation factors .5 to 1.5. Each decision covers four hours. Same inputs in both arms.",
    "primary": "F04 20 dBZ composite Fractions Skill Score, 11x11 on the 3 km Albers raster. Center measured and at least 109 measured cells. Compare agent with physics. Compare to r29a separately after sealing.",
    "safety": "For 20 dBZ, false share cannot increase and extra false forecast cells must not exceed three per 1000 measured clear. Include all measured cells for direct counts.",
    "secondary": "Score every hour, pooled, 5 and 35 dBZ, 1 km, equal-area placement, hourly ASOS precip, total where all four reports exist, temperature and dew point. No promotion from one event.",
    "separation": "Do not consult forecast products, the Northeast scores, or any 19Z or later reports before the national seal. The two trials overlap in space and time, so their results are correlated.",
}


def program() -> dict:
    items = (
        f,
        footprint,
        issue,
        continental,
        environment,
        motion,
        transport,
        water,
        packet,
        n,
        w,
        weather_indices,
        thermo,
        winter,
    )
    return {m.__name__: f.hash_file(Path(m.__file__)) for m in items} | {
        "national_issue": f.hash_file(Path(__file__)),
    }


def register(home: Path) -> str:
    now = datetime.now(UTC)
    if (
        now >= n.START
        or (home / "observed.json").exists()
        or (home / "forecast").exists()
    ):
        raise ValueError("Register before the new cycle")
    return f.record(
        home / "plan.json",
        {
            "issue": n.STAMP,
            "time": now.isoformat(),
            "rules": RULES,
            "program": program(),
            "arms": list(issue.ARMS),
            "hours": list(f.HOURS),
            "shape": list(n.SHAPE),
        },
    )


def check_plan(home: Path, pin: str) -> None:
    p = f.check(home / "plan.json", pin)
    if (
        p["issue"] != n.STAMP
        or datetime.fromisoformat(p["time"]) >= n.START
        or p["program"] != program()
        or p["rules"] != RULES
        or p["arms"] != list(issue.ARMS)
        or p["hours"] != list(f.HOURS)
        or p["shape"] != list(n.SHAPE)
    ):
        raise ValueError("Changed national program")


def launch(home: Path, plan: str, packet_pin: str, action: str) -> tuple:
    check_plan(home, plan)
    z = n.read(home, packet_pin)
    path = home / "bands.json"
    if f.hash_file(path) != action:
        raise ValueError("Changed choices")
    bands = w.validate(issue.load_decisions(path), n.STAMP, packet_pin, z)
    return z, bands


def validate(stats: dict) -> None:
    if stats["cells"] != n.COUNT or len(stats["steps"]) != len(f.HOURS):
        raise ValueError("Incomplete national result")
    for h, row in enumerate(stats["steps"], 1):
        err = row["initial"] + row["boundary"] - row["left"] - row["released"]
        size = (n.SHAPE[0] + 2 * f.PAD) * (n.SHAPE[1] + 2 * f.PAD)
        if (
            row["lead"] != h
            or row["holes"] != 0
            or row["min_density"] <= 0
            or row["residual"] > 1e-7
            or row["coupling"] > 1e-6
            or abs(err) > 1e-7 * size
            or not np.isfinite(list(row.values())).all()
        ):
            raise ValueError("National water or particle checks failed")


def execute(home: Path, plan: str, packet_pin: str, action: str) -> str:
    from scripts.fart_agent import cost

    cv2.setNumThreads(1)
    start = n.clock()
    before = time.monotonic()
    z, bands = launch(home, plan, packet_pin, action)
    folder = home / "forecast"
    if (home / "sealed.json").exists() or (folder / "issued.json").exists():
        raise ValueError("Already issued")
    folder.mkdir(exist_ok=True)
    inputs = w.setup(z)
    record = {
        "issue": n.STAMP,
        "start": start.isoformat(),
        "plan": plan,
        "packet": packet_pin,
        "action": action,
        "arms": {},
        "setup": time.monotonic() - before,
        "numpy": np.__version__,
        "cv2": cv2.__version__,
    }
    for name in issue.ARMS:
        timer = time.monotonic()
        fields, stats = w.advance(
            z["active"], inputs, [] if name == "physics" else bands
        )
        validate(stats)
        calc = time.monotonic() - timer
        proof = f.arrays(folder / f"{name}.npz", fields)
        record["arms"][name] = {
            "file": proof,
            "stats": stats,
            "solve": calc,
            "store": time.monotonic() - timer - calc,
        }
        LOG.info("Stored %s, calculated in %.2f s", name, calc)
        del fields
    record["finish"] = n.clock().isoformat()
    record["total"] = time.monotonic() - before
    record["peak_mib"] = cost.usage()
    return f.record(folder / "issued.json", record)


def verify(home: Path, pin: str, plan: str, packet_pin: str, action: str) -> dict:
    r = f.check(home / "forecast/issued.json", pin)
    if (
        r["issue"] != n.STAMP
        or r["plan"] != plan
        or r["packet"] != packet_pin
        or r["action"] != action
        or set(r["arms"]) != set(issue.ARMS)
    ):
        raise ValueError("Different issued trial")
    launch(home, plan, packet_pin, action)
    created = datetime.fromisoformat(
        f.check(home / "observed.json", packet_pin)["time"]
    )
    if (
        not n.START
        <= created
        <= datetime.fromisoformat(r["start"])
        < datetime.fromisoformat(r["finish"])
        < n.END
    ):
        raise ValueError("Missing forecast lead time")
    for name in issue.ARMS:
        row = r["arms"][name]
        path = home / "forecast" / f"{name}.npz"
        if f.hash_file(path) != row["file"]:
            raise ValueError("Altered national output")
        validate(row["stats"])
        with np.load(path, allow_pickle=False) as z:
            w.validate_fields(dict(z), n.COUNT)
    return r


def seal(home: Path, pin: str, plan: str, packet_pin: str, action: str) -> str:
    n.clock()
    r = verify(home, pin, plan, packet_pin, action)
    now = n.clock()
    if datetime.fromisoformat(r["finish"]) > now:
        raise ValueError("Run still in progress")
    return f.record(
        home / "sealed.json",
        {
            "issue": n.STAMP,
            "time": now.isoformat(),
            "plan": plan,
            "packet": packet_pin,
            "action": action,
            "forecast": pin,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    actions = parser.add_subparsers(dest="cmd", required=True)
    actions.add_parser("register")
    for cmd in ("execute", "seal"):
        sub = actions.add_parser(cmd)
        if cmd == "seal":
            sub.add_argument("pin")
        for key in ("plan", "packet_pin", "action"):
            sub.add_argument(key)
    opts = vars(parser.parse_args())
    func = {"register": register, "execute": execute, "seal": seal}[opts.pop("cmd")]
    LOG.info("Receipt %s", func(**opts))
