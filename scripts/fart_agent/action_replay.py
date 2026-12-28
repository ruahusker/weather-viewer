"""Attribute the locked agent's effect to movement and condensation.

Counterfactuals are diagnostics, excluded from forecast selection. Only
the original packet and actions are used. Store only the three scored
precipitation quantities and the associated calculation checks.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_agent import edge_issue
from scripts.fart_agent import files as f
from scripts.fart_agent import national_issue as reg
from scripts.fart_agent import national_packet as n
from scripts.fart_agent import national_water as w

LOG = logging.getLogger(__name__)
FACTORS = ("motion", "condensation")
SAVE = ("reflectivity", "refl_1km", "precip_mm")
RULE = {
    "purpose": "Explain the previously frozen agent minus physics scores. No additional forecast choices and no promotion.",
    "changes": "Neutralize only the multiplier or only both velocity components. Keep all widths, overlaps, times, physics and weather exactly fixed.",
    "accounting": "For each metric average each factor's effect with the other factor off and on. Report both contrasts, their interaction, and check the two averaged effects sum to the original agent difference.",
    "score": "Both radar layers at 5, 20 and 35 dBZ, 33 km FSS and hit and false counts, ASOS hourly and cumulative error. Primary explanation is composite F04 at 20 dBZ.",
    "deadline": "Complete both diagnostics before 18:50 UTC. Use only original 18Z observations and decisions.",
}


def factors(choices: list[w.Decision], name: str) -> list[w.Decision]:
    if name not in FACTORS or not choices:
        raise ValueError("Unknown intervention")
    items = []
    for band in choices:
        values = band.hours.copy()
        if name == "motion":
            values[:, 2] = 1.0
        else:
            values[:, :2] = 0.0
        items.append(replace(band, hours=values))
    return items


def register(home: Path) -> str:
    s = edge_issue.original(home)
    now = n.clock()
    if datetime.fromisoformat(s["time"]) >= now:
        raise ValueError("Original not finished")
    root = home / "attribution"
    root.mkdir(exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Cannot replace attribution")
    return f.record(
        root / "plan.json",
        {
            "original": edge_issue.ORIGINAL,
            "action": s["action"],
            "start": now.isoformat(),
            "rule": RULE,
            "program": f.hash_file(Path(__file__)),
        },
    )


def check(home: Path, plan: str) -> tuple[dict, dict]:
    s = edge_issue.original(home)
    r = f.check(home / "attribution/plan.json", plan)
    if (
        r["original"] != edge_issue.ORIGINAL
        or r["action"] != s["action"]
        or r["rule"] != RULE
        or r["program"] != f.hash_file(Path(__file__))
        or not datetime.fromisoformat(s["time"])
        < datetime.fromisoformat(r["start"])
        < n.END
    ):
        raise ValueError("Unmatched attribution plan")
    return s, r


def run(home: Path, plan: str) -> str:
    s, _ = check(home, plan)
    root = home / "attribution"
    started = n.clock()
    if (root / "replayed.json").exists():
        raise ValueError("Attribution already available")
    cv2.setNumThreads(1)
    z, choices = reg.launch(home, s["plan"], s["packet"], s["action"])
    inputs = w.setup(z)
    record = {}
    for name in FACTORS:
        values, stats = w.advance(z["active"], inputs, factors(choices, name))
        reg.validate(stats)
        record[name] = {
            "stats": stats,
            "fields": f.arrays(root / (name + ".npz"), {k: values[k] for k in SAVE}),
        }
        del values
    return f.record(
        root / "replayed.json",
        {
            "plan": plan,
            "start": started.isoformat(),
            "finish": n.clock().isoformat(),
            "outputs": record,
        },
    )


def replay(home: Path, plan: str, receipt: str) -> dict:
    _, reg0 = check(home, plan)
    root = home / "attribution"
    r = f.check(root / "replayed.json", receipt)
    if (
        r["plan"] != plan
        or set(r["outputs"]) != set(FACTORS)
        or not datetime.fromisoformat(reg0["start"])
        < datetime.fromisoformat(r["start"])
        < datetime.fromisoformat(r["finish"])
        < n.END
    ):
        raise ValueError("Wrong replay time or outputs")
    for name in FACTORS:
        meta = r["outputs"][name]
        reg.validate(meta["stats"])
        path = root / (name + ".npz")
        if f.hash_file(path) != meta["fields"]:
            raise ValueError("Changed replay")
        with np.load(path, allow_pickle=False) as z:
            if set(z) != set(SAVE) or any(
                v.shape != (4, n.COUNT)
                or v.dtype != np.float32
                or not np.isfinite(v).all()
                for v in z.values()
            ):
                raise ValueError("Bad replay fields")
            if np.any(z["precip_mm"] < 0) or np.any(
                z["refl_1km"] > z["reflectivity"] + 1e-5
            ):
                raise ValueError("Inconsistent rain")
    return r


def seal(home: Path, plan: str, receipt: str) -> str:
    r = replay(home, plan, receipt)
    now = n.clock()
    if datetime.fromisoformat(r["finish"]) >= now:
        raise ValueError("Replay unfinished")
    return f.record(
        home / "attribution/checked.json",
        {"time": now.isoformat(), "plan": plan, "receipt": receipt},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    cmds.add_parser("register")
    cmds.add_parser("run").add_argument("plan")
    end = cmds.add_parser("seal")
    end.add_argument("plan")
    end.add_argument("receipt")
    args = vars(parser.parse_args())
    fn = {"register": register, "run": run, "seal": seal}[args.pop("cmd")]
    LOG.info("Receipt %s", fn(**args))
