"""Score whole registered development samples from the same CPU issuance.

Report threshold changes relative to the signed earlier experiment separately.
Allow no missing forecast files. Verification radar is opened only after the
whole forecast set and input roster have passed their integrity checks.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, evaluation, score
from scripts.fart_unified import (
    arrays,
    compare,
    dry_diagnosis,
    portable_model,
    satellite,
    verification,
    window_maps,
)
from scripts.fart_unified import portable_pairs as pairs
from scripts.fart_unified import portable_weather as weather

LOG = logging.getLogger(__name__)


def validate(root: Path, group: str, pin: str) -> tuple:
    folder = root / "unified" / "portable-pairs-v3" / group
    if len(pin) != 64:
        raise ValueError("No map signature")
    spec = pairs.design(group)
    info = cases.load(root, group, spec["plan"])
    receipt = archive.read(folder / "receipt.json", pin)
    policy = archive.read(folder / "method.json", receipt["method"])
    original = pairs.sensor_set(root, info, root / "unified")
    if policy != {**spec, "sources": original} or set(receipt["files"]) != set(
        original
    ):
        raise ValueError("Roster, method or sources changed")
    for k, sig in receipt["files"].items():
        if pairs.completed(folder, receipt["method"], info, int(k)) != sig:
            raise ValueError("Partial or mixed forecast")
    return folder, info, receipt


def drift(
    root: Path,
    group: str,
    row: pairs.choices.Pair,
    dry: np.ndarray,
    ref: compare.Reference,
) -> dict:
    s, h, b, d = ref.load(row.t)
    if not np.array_equal(s, row.s) or not np.array_equal(h, row.h):
        raise ValueError("Different older forecast clocks")
    path = window_maps.folder(root, group, portable_model.NAME)
    record = archive.read(path / "receipt.json", dry_diagnosis.PINS[group])
    (s, h), m = arrays.read_file(path, record, row.t, "maps", (s, h))
    with np.load(path / f"{row.t}.npz", allow_pickle=False) as z:
        if not np.array_equal(row.mask[::3], z["mask"]):
            raise ValueError("Different older geometry")
    return {
        "base": weather.differences(b, row.b, row.mask),
        "candidate": weather.differences(m, row.m, row.mask),
        "dry": int(((d != dry) & row.mask).sum()),
    }


def evaluate(root: Path, group: str, pin: str) -> str:
    score.setup()
    folder, info, receipt = validate(root, group, pin)
    out = folder / "verification"
    out.mkdir(exist_ok=True)
    code = {
        "maps": pin,
        "group": group,
        "labels": arrays.OUTCOMES[group],
        "criteria": score.rules(),
        "reader": digest(Path(__file__)),
        "assessment": digest(Path(verification.__file__)),
        "prior_control": compare.CONTROLS[group],
        "prior_candidate": dry_diagnosis.PINS[group],
        "independent": False,
    }
    sig = freeze(out / "method.json", code)
    labels = arrays.receipt(root, group, "outcomes", arrays.OUTCOMES[group])
    if set(labels["files"]) != set(receipt["files"]):
        raise ValueError("Mismatched forecasts and outcome archive")
    ref = compare.Reference(root, group)
    done = {}
    for key, value in sorted(receipt["files"].items()):
        t = int(key)
        entry = out / f"{key}.json"
        dest = out / f"{key}.npz"
        if entry.exists():
            item = archive.read(entry)
            if (
                item["issue"] != t
                or item["signature"] != sig
                or item["sha"] != digest(dest)
            ):
                raise ValueError("Mismatched existing counts")
            done[key] = item
            continue
        row, dry = pairs.read_pair(
            folder / dest.name, value, info, t, receipt["method"]
        )
        delta = drift(root, group, row, dry, ref)
        _, y = arrays.read_file(
            root / "unified" / group / "outcomes", labels, t, "y", (row.s, row.h)
        )
        counts = verification.assess(
            info, t, row.s, row.h, row.mask[::3], row.b, row.m, y, dry
        )
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **counts)
        dest.with_suffix(".part").replace(dest)
        done[key] = {
            "issue": t,
            "signature": sig,
            "sha": digest(dest),
            "drift": delta,
            "frames": len(counts["base"]),
        }
        freeze(entry, done[key])
        LOG.info(
            "%s %d/%d, %s",
            group,
            len(done),
            len(receipt["files"]),
            delta["candidate"]["thresholds"]["20"],
        )
    report = evaluation.decision(verification.join(out, done), independent=False)
    score.show("reconstructed", report)
    return freeze(folder / "report.json", {"signature": sig, "files": done, **report})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=satellite.PLANS)
    p.add_argument("pin")
    a = p.parse_args()
    LOG.info("Reconstruction score %s", evaluate(a.root, a.group, a.pin))
