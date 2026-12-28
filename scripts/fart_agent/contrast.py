"""Audit the contribution of weather-specific decisions in the four-hour trial.

Use the exact verification mask and compare equal predicted wet areas.
These explanations cannot substitute for the preregistered raw scores.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import atlas, evaluate, issue
from scripts.fart_agent import files as f
from scripts.fart_unified.handoff_placement import placement

LOG = logging.getLogger(__name__)


def changes(y: np.ndarray, control: np.ndarray, trial: np.ndarray, d: int) -> dict:
    """Account for every addition and removal, with observations missing separately."""
    if (
        d not in evaluate.THRESHOLDS
        or y.ndim != 2
        or control.shape != y.shape
        or trial.shape != y.shape
        or np.isinf(y).any()
        or not np.isfinite(control).all()
        or not np.isfinite(trial).all()
    ):
        raise ValueError("Unpaired changes")
    c, a = control >= d, trial >= d
    wet, dry = y >= d, y < d
    gain, loss = a & ~c, c & ~a
    return {
        "hits_added": int((gain & wet).sum()),
        "hits_removed": int((loss & wet).sum()),
        "false_added": int((gain & dry).sum()),
        "false_removed": int((loss & dry).sum()),
        "unmeasured_changes": int(((c != a) & ~np.isfinite(y)).sum()),
    }


def match(y: np.ndarray, fields: np.ndarray, raw: dict, hour: int) -> dict:
    """Compare the two trial branches at the smaller wet extent in each hour."""
    if hour not in f.HOURS:
        raise ValueError("Unexpected lead")
    paired = placement(y, fields, 2026122817 + hour)
    output = {}
    for d in evaluate.THRESHOLDS:
        key = str(d)
        row = raw[key][str(hour)]
        counts = np.asarray(paired[key], dtype="d")
        for name, z in zip(issue.ARMS, counts[:, 0], strict=True):
            card = row[name]
            if (
                list(z[:4])
                != [card[m] for m in ("measured", "observed", "forecast", "hits")]
                or evaluate.divide(z[4], z[5]) != card["fss33"]
            ):
                raise ValueError("Different scores on recount")
        change = changes(y, *fields, d)
        if (
            change["hits_added"] - change["hits_removed"]
            != row["agent"]["hits"] - row["physics"]["hits"]
            or change["false_added"] - change["false_removed"]
            != row["agent"]["false"] - row["physics"]["false"]
            or counts[0, 1, 2] != counts[1, 1, 2]
        ):
            raise ValueError("Changed cells do not reconcile")
        output[key] = {
            "changes": change,
            "equal_area": {
                name: evaluate.scores(np.append(z, row[name]["centers"]))
                for name, z in zip(issue.ARMS, counts[:, 1], strict=True)
            },
        }
    return output


def support(y: np.ndarray, fields: np.ndarray, origins: np.ndarray) -> dict:
    """Where is the starting radar pattern known in both branches?"""
    if (
        fields.shape != (2, *y.shape)
        or origins.shape != fields.shape
        or not np.isfinite(origins).all()
        or (origins < 0).any()
        or (origins > 1.00001).any()
    ):
        raise ValueError("Cannot establish common initial support")
    common = (origins >= 0.50).all(axis=0)
    rows = {}
    for key, region in (("both", common), ("one_or_both_weak", ~common)):
        # Direct cell diagnostics only. Masking neighbors would change FSS support.
        truth = np.where(region, y, np.nan)
        cells = {}
        for name, field in zip(issue.ARMS, fields, strict=True):
            n = evaluate.cells(truth, field, 20)
            stats = evaluate.scores(n)
            cells[name] = {
                k: stats[k]
                for k in (
                    "measured",
                    "observed",
                    "hits",
                    "false",
                    "pod",
                    "far",
                    "per1000",
                )
            }
        rows[key] = cells
    return rows


def analyze(home: Path, pin: str, current: int, revised: bool) -> str:
    if current not in f.HOURS or (revised and current != f.HOURS[-1]):
        raise ValueError("Invalid calendar")
    folder = home / f.ISSUE / ("final" if revised else f"through-{current}")
    report = f.check(folder / "report.json", pin)
    path = folder / "observed.npz"
    if (
        report["hours"] != current
        or report["revised"] != revised
        or report["verification"] != f.hash_file(path)
    ):
        raise ValueError("Unrecognized reference data")
    arms = evaluate.forecasts(home, report["seal"], report["reference"])
    with np.load(path, allow_pickle=False) as z:
        truth = {k: z[k] for k in evaluate.RADAR}
    rows = {}
    art = {}
    for key, actual in truth.items():
        if actual.shape != (current, f.N, f.N):
            raise ValueError("Different verification window")
        table = {}
        for i, y in enumerate(actual):
            a = np.stack([arms[n][key][i] for n in issue.ARMS])
            s = np.stack([arms[n]["coverage"][i] for n in issue.ARMS])
            table[str(i + 1)] = {
                "paired": match(y, a, report["radar"][key], i + 1),
                "coverage": support(y, a, s),
            }
            name = f"{key}-f{i + 1:02d}.png"
            product = atlas.strip(
                f.ISSUE,
                f"F{i + 1:02d}    ·    {18 + i} UTC    ·    Gray indicates missing radar",
                key,
                np.stack([arms["r29a"][key][i], *a, y]),
                [
                    "FART r29a",
                    "Physics alone",
                    "Agent decisions + physics",
                    "Observed radar",
                ],
            )
            art[name] = atlas.save(product, folder / name)
        rows[key] = table
    return f.record(
        folder / "contrast.json",
        {
            "source": f.hash_file(Path(__file__)),
            "verification": pin,
            "maps": art,
            "analysis": rows,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("pin")
    p.add_argument("current", type=int)
    p.add_argument("--revised", action="store_true")
    LOG.info("Changes %s", analyze(**vars(p.parse_args())))
