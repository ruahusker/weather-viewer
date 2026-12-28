"""Compare echo clustering on the signed development maps and native checks.

Use the original structure.terms calculation on every measured frame, holding
missing coverage fixed. Standardize to comparable echo fractions. The excess is
the frequency of a second active pixel minus the within-frame chance agreement.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, score
from scripts.fart_unified import (
    daily,
    daily_rescore,
    dry_diagnosis,
    polar_rescore,
    quality,
    satellite,
    structure,
    time_order,
    trial_decision,
)

LOG = logging.getLogger(__name__)
SHAPE = (len(structure.WIDTHS), len(structure.EDGES) - 1, 3, 4)


def frame(y: np.ndarray, b: np.ndarray, m: np.ndarray) -> np.ndarray:
    if np.isinf(y).any() or not np.isfinite(b).all() or not np.isfinite(m).all():
        raise ValueError("Unexpected data gaps")
    bins, rows = structure.terms(y, b, m)
    out = np.zeros(SHAPE, "d")
    for j, i in enumerate(bins):
        out[:, i, j] = rows[:, j]
    return out


def summarize(rows: np.ndarray, clock: np.ndarray) -> dict:
    """Use the prior common distribution and check its reported point estimates."""
    if (
        rows.shape != (len(clock), *SHAPE)
        or np.any(rows < 0)
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Unmatched or invalid counts")
    prior = structure.summarize(rows, clock)
    draws = quality.boot(clock // 168, rows.reshape(len(clock), -1)).reshape(-1, *SHAPE)
    out = {}
    for i, width in enumerate(structure.WIDTHS):
        d = draws[:, i]
        n = d[..., 0]
        # Reuse the original weights, excluding a bin only if a resample
        # contains zero usable wet centers in at least one of the three fields.
        w = n[0].min(axis=1) * (n > 0).all(axis=-1)
        mass = w.sum(1)
        keep = mass > 0
        if not keep[0] or not keep[1:].mean() >= 0.95:
            raise ValueError("Insufficient common coverage")
        z = (d[..., 1] - d[..., 2]) / np.maximum(1, n)
        org = (z * w[..., None]).sum(1)[keep] / mass[keep, None]
        gap = org[:, 1:] - org[:, :1]
        key = str(3 * width)
        source = prior[key]
        diff = np.abs(gap[:, 1]) - np.abs(gap[:, 0])
        if (
            mass[0] != source["centers"]
            or not np.allclose(
                quality.summary(org), source["excess"], atol=2e-9, rtol=0
            )
            or not np.allclose(
                np.array(source["excess_delta"])[:, 1:],
                quality.summary(gap),
                atol=2e-9,
                rtol=0,
            )
        ):
            raise ValueError("Clustering calculation no longer agrees")
        out[key] = {
            "wet_neighbor": source["wet_neighbor"],
            "excess": source["excess"],
            "centers": source["centers"],
            "draws": source["draws"],
            "gap": quality.summary(gap),
            "absolute_gap_change": quality.summary(diff),
        }
    return out


def audit(root: Path, group: str, signed: str) -> str:
    if group not in time_order.GROUPS:
        raise ValueError("Development dates only")
    qc = root / "unified/qc"
    screen = trial_decision.confirm(root, group, signed)
    split = group == "triplets"
    name = dry_diagnosis.CONTROL
    folder = qc / (f"daily-rescore-{name}" if split else f"rescore-{group}-{name}")
    receipt = archive.read(folder / "report.json", signed)
    policy = archive.read(folder / "method.json", receipt["signature"])
    dest = qc / f"structure-{group}"
    dest.mkdir(exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "report": signed,
            "name": name,
            "sample": group,
            "screens": time_order.TESTS,
            "widths": structure.WIDTHS,
            "edges": structure.EDGES,
            "draws": quality.DRAWS,
            "methods": ["radar", "r29a", name],
            "code": digest(Path(__file__)),
            "sources": {
                m.__name__: digest(Path(m.__file__))
                for m in (time_order, quality, structure, trial_decision)
            },
        },
    )
    if split:
        previous = np.asarray(
            cases.launches(cases.load(root, "fit", satellite.PLANS["fit"]))
        )
        use = daily_rescore.Measurements(root, policy["inventory"], policy["masks"])
    else:
        use = polar_rescore.Masks(root, group, policy["radar"])
    records = []
    for ix, (issue, site, leads, raw, b, m) in enumerate(
        time_order.windows(root, group), 1
    ):
        for i in range(0, len(leads), 3):
            h = int(leads[i])
            if h + 2 < 36:
                continue
            if not np.all(site[i : i + 3] == site[i]) or not np.array_equal(
                leads[i : i + 3], np.arange(3) + h
            ):
                raise ValueError("Incomplete radar window")
            far = bool(
                split and daily.distant(issue + leads[i : i + 3], previous).all()
            )
            for j in range(i, i + 3):
                t = issue + int(leads[j])
                s = str(site[j])
                y = raw[j]
                valid = np.isfinite(y)
                if split:
                    other = use.one(s, t, y)[daily_rescore.TESTS.index("rho90")]
                else:
                    event = use.get(s, t, y)[polar_rescore.TESTS.index("rho90")]
                    other = np.where(valid, 20.0 * event, np.nan)
                if leads[j] < 36 or not valid.any():
                    continue
                if (
                    not np.array_equal(valid, np.isfinite(other))
                    or ((other >= 20) & ~(y >= 20)).any()
                ):
                    raise ValueError("Unpaired observations")
                rows = np.stack([frame(v, b[j], m[j]) for v in (y, other)])
                total = np.asarray([valid.sum(), (y >= 20).sum(), (other >= 20).sum()])
                records.append((t if split else issue, far, total, rows))
        if ix % 30 == 0 or ix == 1:
            LOG.info("Organization %s %d launches %d frames", group, ix, len(records))
    if split:
        use.complete()
    else:
        use.validate()
    report = {}
    for part, key in enumerate(("all", "separate") if split else ("all",)):
        stamp, totals, arrays = zip(
            *[(t, n, a) for t, f, n, a in records if not part or f], strict=True
        )
        measured = np.sum(totals, 0)
        values = np.stack(arrays)
        report[key] = {}
        for j, kind in enumerate(time_order.TESTS):
            known = screen[key][kind]
            counts = known["twenty"]["counts"]
            if (
                len(stamp) != known["frames"]
                or counts["measured"] != [measured[0]] * 2
                or counts["observed_echo"] != [measured[j + 1]] * 2
            ):
                raise ValueError("Different calendar or radar")
            report[key][kind] = summarize(values[:, j], np.asarray(stamp))
    return freeze(dest / "report.json", {"method": method, "tests": report})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    score.setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=time_order.GROUPS)
    parser.add_argument("signed")
    LOG.info("Organization check %s", audit(**vars(parser.parse_args())))
