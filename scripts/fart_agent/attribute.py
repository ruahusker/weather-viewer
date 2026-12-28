"""Split the score change between motion and condensation at the locked settings."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.fart_agent import action_replay as a
from scripts.fart_agent import edge_issue
from scripts.fart_agent import evaluate as e
from scripts.fart_agent import files as f
from scripts.fart_agent import national_evaluate as ne
from scripts.fart_agent import national_packet as n

LOG = logging.getLogger(__name__)
ORDER = ("physics", "motion", "condensation", "agent")
METRICS = ("fss33", "hits", "false", "forecast", "far", "per1000", "csi", "pod")


def effects(x: dict) -> dict:
    """Average the change obtained in each of the two switch orders."""
    if set(x) != set(ORDER):
        raise ValueError("Incomplete two-factor comparison")
    if any(v is None for v in x.values()):
        return {"values": x, "motion": None, "condensation": None}
    if not np.isfinite(list(x.values())).all():
        raise ValueError("Invalid factor scores")
    b, m, c, z = (x[key] for key in ORDER)
    d1, d2 = m - b, z - c
    d3, d4 = c - b, z - m
    u, v = (d1 + d2) * 0.5, (d3 + d4) * 0.5
    if not np.isclose(u + v, z - b, rtol=1e-12, atol=1e-12):
        raise ValueError("Factors fail to reconstruct the total")
    return {
        "values": x,
        "motion_disabled_other": d1,
        "motion_enabled_other": d2,
        "condensation_disabled_other": d3,
        "condensation_enabled_other": d4,
        "motion": u,
        "condensation": v,
        "interaction": d2 - d1,
        "total": z - b,
    }


def split(metrics: tuple, pair: dict, original: dict) -> dict:
    rows = {**{k: original[k] for k in ("physics", "agent")}, **pair}
    key = "measured" if "measured" in original["agent"] else "n"
    common = (
        ("measured", "centers", "observed")
        if key == "measured"
        else ("n", "observed_mean")
    )
    if any(len({x[k] for x in rows.values()}) != 1 for k in common):
        raise ValueError("Mismatched observations across factors")
    return {k: effects({name: row[k] for name, row in rows.items()}) for k in metrics}


def score_radar(active: np.ndarray, arms: dict, truth: dict, reference: dict) -> dict:
    result = {}
    for key in e.RADAR:
        obs = ne.expand(active, truth[key])
        x = [ne.expand(active, arms[k][key][: len(obs)], -32.0) for k in a.FACTORS]
        tables = {}
        for d in e.THRESHOLDS:
            ref = reference[key][str(d)]
            stats = np.array(
                [[e.cells(y, v[i], d) for v in x] for i, y in enumerate(obs)]
            )
            table = {}
            for i, row in enumerate([*stats, stats.sum(0)]):
                h = str(i + 1) if i < len(obs) else "pooled"
                group = dict(zip(a.FACTORS, map(e.scores, row), strict=True))
                table[h] = split(METRICS, group, ref[h])
            tables[str(d)] = table
        result[key] = tables
    return result


def score_qpf(
    arms: dict, locations: np.ndarray, truth: np.ndarray, reference: dict
) -> dict:
    if truth.shape != (len(truth), len(locations)) or np.any(locations < 0):
        raise ValueError("Unmatched gauge roster")
    factors = {}
    for name, values in arms.items():
        q = values["precip_mm"][: len(truth), locations]
        row = {
            str(i + 1): e.summary(t, p)
            for i, (t, p) in enumerate(zip(truth, q, strict=True))
        }
        row["pooled"] = e.summary(truth, q)
        if len(truth) == 4:
            row["total"] = e.summary(truth.sum(0), q.sum(0, dtype="d"))
        factors[name] = row
    return {
        h: split(
            ("mae", "bias"),
            {k: t[h] for k, t in factors.items()},
            {k: t[h] for k, t in reference.items()},
        )
        for h in reference["agent"]
    }


def evaluate(home: Path, checked: str, report: str, hours: int, final: bool) -> str:
    if hours not in f.HOURS or (final and hours != 4):
        raise ValueError("Invalid phase")
    folder = "final" if final else f"through-{hours}"
    root = home / "attribution"
    s = f.check(root / "checked.json", checked)
    replay = a.replay(home, s["plan"], s["receipt"])
    if (
        not datetime.fromisoformat(replay["finish"])
        < datetime.fromisoformat(s["time"])
        < n.END
    ):
        raise ValueError("Invalid replay time")
    ref = f.check(home / folder / "report.json", report)
    observed = home / folder / "observed.npz"
    if (
        ref["seal"] != edge_issue.ORIGINAL
        or ref["issue"] != n.STAMP
        or ref["hours"] != hours
        or ref["revised"] != final
        or ref["verification"] != f.hash_file(observed)
        or ref["source"] != f.hash_file(Path(ne.__file__))
        or ref["valid"] != [t.isoformat() for t in n.VALID[:hours]]
    ):
        raise ValueError("Wrong primary weather")
    active = ne.geometry(home, edge_issue.original(home))
    arms = {}
    for key in a.FACTORS:
        with np.load(root / (key + ".npz"), allow_pickle=False) as z:
            arms[key] = dict(z)
    with np.load(observed, allow_pickle=False) as y:
        radar = score_radar(active, arms, {k: y[k] for k in e.RADAR}, ref["radar"])
        gauge = score_qpf(
            arms, y["cells"], y["precip_mm"], ref["stations"]["precip_mm"]
        )
    dst = root / folder
    dst.mkdir(exist_ok=True)
    return f.record(
        dst / "report.json",
        {
            "checked": checked,
            "original_report": report,
            "verification": ref["verification"],
            "source": f.hash_file(Path(__file__)),
            "hours": hours,
            "revised": final,
            "radar": radar,
            "precip_mm": gauge,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("checked")
    parser.add_argument("report")
    parser.add_argument("hours", type=int)
    parser.add_argument("--final", action="store_true")
    LOG.info("Receipt %s", evaluate(**vars(parser.parse_args())))
