"""Additional one-factor sensitivity, separate from both preregistered forecasts.

The hypothesis came from an artifact in the new forecast. The program has no
access to verification products through its inputs. Forecasts stay in their
own directory and cannot overwrite the original 18Z forecast files.
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_agent import cost, edge_field, issue
from scripts.fart_agent import files as f
from scripts.fart_agent import national_issue as reg
from scripts.fart_agent import national_packet as n
from scripts.fart_agent import national_water as w

LOG = logging.getLogger(__name__)
PLAN = "cc66865ad81e5dc774781b6875e91504478e12e26d95fde6937faba76bf0e73d"
ORIGINAL = "5f58e0bb5360690f42af91520ac9b44f4a89e3559941986658c0cb15ab55f7f8"
RULES = {
    "scope": "Supplementary experiment chosen after looking at the appearance of the 18Z maps. The official paired comparison remains unchanged.",
    "change": "Use a local screened Laplace extension for the radar rate in unmeasured cells. Keep all measured values, winds, physics and all ten observed band decisions fixed.",
    "pairs": "Compare changed physics control against original physics control and changed agent against original agent. Measure the agent contribution separately under the new fill.",
    "inputs": "Only the same sealed 18Z observation packet and the same recorded agent choices. No guidance products, later weather or revised observations.",
    "time": "Freeze the two extra outputs before 18:50 UTC, valid for the original four hours.",
    "score": "Compare 20 dBZ F04 33 km FSS under the original measured mask, changes in false rate per thousand clear <=3 and non-increasing false fraction. Check all hours, low level, 5/35, common wet area, common support and ASOS. No promotion.",
}


def program() -> dict:
    return {
        **reg.program(),
        "additional": f.hash_file(Path(__file__)),
        "extension": f.hash_file(Path(edge_field.__file__)),
    }


def original(home: Path) -> dict:
    s = f.check(home / "sealed.json", ORIGINAL)
    if (
        s["plan"] != PLAN
        or s["issue"] != n.STAMP
        or datetime.fromisoformat(s["time"]) >= n.END
    ):
        raise ValueError("Different original")
    reg.check_plan(home, PLAN)
    return s


def register(home: Path) -> str:
    s = original(home)
    now = n.clock()
    if datetime.fromisoformat(s["time"]) >= now:
        raise ValueError("Original still running")
    path = home / "edge"
    path.mkdir(exist_ok=True)
    if any(path.iterdir()):
        raise ValueError("Issue already started")
    return f.record(
        path / "plan.json",
        {
            "original": ORIGINAL,
            "time": now.isoformat(),
            "rules": RULES,
            "program": program(),
        },
    )


def check(home: Path, plan: str) -> dict:
    s = original(home)
    r = f.check(home / "edge/plan.json", plan)
    if (
        r["rules"] != RULES
        or r["original"] != ORIGINAL
        or r["program"] != program()
        or not datetime.fromisoformat(s["time"])
        < datetime.fromisoformat(r["time"])
        < n.END
    ):
        raise ValueError("Changed additional plan")
    return s


def run(home: Path, plan: str) -> str:
    s = check(home, plan)
    started = n.clock()
    path = home / "edge"
    if (path / "issued.json").exists() or (path / "sealed.json").exists():
        raise ValueError("Already supplied results")
    cv2.setNumThreads(1)
    since = time.monotonic()
    z, bands = reg.launch(home, PLAN, s["packet"], s["action"])
    inputs, details = edge_field.inputs(z, w.setup(z))
    report = {
        "start": started.isoformat(),
        "program": program(),
        "plan": plan,
        "input": details,
        "setup": time.monotonic() - since,
        "arms": {},
    }
    for name in issue.ARMS:
        mark = time.monotonic()
        fields, stats = w.advance(z["active"], inputs, bands if name == "agent" else [])
        reg.validate(stats)
        solve = time.monotonic() - mark
        proof = f.arrays(path / (name + ".npz"), fields)
        report["arms"][name] = {"file": proof, "stats": stats, "solve": solve}
        del fields
        LOG.info("Recorded %s in %.1f seconds", name, time.monotonic() - mark)
    report.update(
        finish=n.clock().isoformat(),
        total=time.monotonic() - since,
        peak_mib=cost.usage(),
    )
    return f.record(path / "issued.json", report)


def verify(home: Path, plan: str, issued: str) -> dict:
    check(home, plan)
    path = home / "edge"
    r = f.check(path / "issued.json", issued)
    if (
        r["plan"] != plan
        or r["program"] != program()
        or set(r["arms"]) != set(issue.ARMS)
    ):
        raise ValueError("Changed trial receipt")
    time0 = f.check(path / "plan.json", plan)["time"]
    if (
        not datetime.fromisoformat(time0)
        < datetime.fromisoformat(r["start"])
        < datetime.fromisoformat(r["finish"])
        < n.END
    ):
        raise ValueError("Unverified timing")
    for name in issue.ARMS:
        item = r["arms"][name]
        src = path / (name + ".npz")
        if f.hash_file(src) != item["file"]:
            raise ValueError("Changed output")
        reg.validate(item["stats"])
        with np.load(src, allow_pickle=False) as z:
            w.validate_fields(dict(z), n.COUNT)
    return r


def seal(home: Path, plan: str, issued: str) -> str:
    r = verify(home, plan, issued)
    now = n.clock()
    if datetime.fromisoformat(r["finish"]) >= now:
        raise ValueError("Not received")
    return f.record(
        home / "edge/sealed.json",
        {"plan": plan, "original": ORIGINAL, "issued": issued, "time": now.isoformat()},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    actions = p.add_subparsers(dest="action", required=True)
    actions.add_parser("register")
    actions.add_parser("run").add_argument("plan")
    sign = actions.add_parser("seal")
    sign.add_argument("plan")
    sign.add_argument("issued")
    args = vars(p.parse_args())
    func = {"register": register, "run": run, "seal": seal}[args.pop("action")]
    LOG.info("Receipt %s", func(**args))
