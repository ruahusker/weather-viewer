"""Independently compare the corrected 10Z sensor policy at viewer precision."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import continental_boundaries as boundaries
from scripts.fart_unified import portable_national as study

LOG = logging.getLogger(__name__)
RERUN = "9eb359facf015179b405a34e86f5405da4abd19b835b6add52729749461f26be"


def decode(
    folder: Path, audit: dict, h: int, key: str, base: np.ndarray, valid: np.ndarray
) -> np.ndarray:
    path = folder / f"{h:02d}.npz"
    meta = audit["hours"][str(h)]
    if digest(path) != meta["example"] or str(h) not in audit["hours"]:
        raise ValueError("Unknown sample")
    run, ci = study.run, study.ci
    field = np.full_like(base, run.draw.gen.CLEAR_DBZ)
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["method"]) != audit["method"]
            or int(z["lead"]) != h
            or z["constant"].dtype != run.grids.TYPE
            or z["constant"].shape != field[ci.EDGE].shape
        ):
            raise ValueError("Wrong sample type, lead or source")
        field[ci.EDGE] = run.grids.unpack("reflectivity", z["constant"])
    if run.fingerprint(field) != meta["maps"][key]["sha"] or not np.array_equal(
        run.draw.serialized(field, base, valid, h), field
    ):
        raise ValueError("Incomplete or changed map")
    return field


def run_check(root: Path) -> str:
    folder, meta, rows = study.report.load(root, study.PRIOR)
    study.report.check_rows(rows)
    old = folder.parent / "survival-constant"
    rerun = folder.parent / "matched-v3"
    one = archive.read(old / "audit.json", study.EARLIER)
    two = archive.read(rerun / "audit.json", RERUN)
    method = archive.read(rerun / "method.json", two["method"])
    if (
        method["code"] != digest(Path(study.__file__))
        or method["study"] != study.EARLIER
    ):
        raise ValueError("Changed issue path")
    valid = np.zeros(study.ci.SIZE, bool)
    valid[study.ci.EDGE] = study.ci.grid.mask()
    out = {}
    for h in range(12, 61):
        table = two["hours"][str(h)]["maps"]
        if (
            table["original"] != rows[h]["maps"]["original"]
            or table["old"] != one["hours"][str(h)]["maps"]["constant"]
        ):
            raise ValueError("Mixed archive")
        a, b, c = (table[k]["frames"] for k in ("original", "old", "new"))
        if b["5"] != c["5"] or any(a[t] != c[t] for t in ("35", "45")):
            raise ValueError("Changed visibility or intense area")
        if h <= 15 and table["new"] != table["original"]:
            raise ValueError("Handoff changed")
        if h not in study.run.EXAMPLE:
            continue
        ref = study.report.example(folder, meta["method"], h, rows[h], valid)[
            "original"
        ]
        x = decode(old, one, h, "constant", ref, valid)
        y = decode(rerun, two, h, "new", ref, valid)
        if not np.array_equal(x >= 5, y >= 5) or not np.array_equal(
            x[ref >= 35], y[ref >= 35]
        ):
            raise ValueError("Changed protected calls")
        data = {"original": ref, "old": x, "constant": y}
        audit = {**table, "constant": table["new"]}
        out[h] = {
            "comparisons": {
                t: boundaries.trace(data, valid, t, audit) for t in (5, 20)
            },
            "changed20": int(np.count_nonzero((x >= 20) != (y >= 20))),
        }
        LOG.info("F%02d %d new crossings", h, out[h]["changed20"])
    return freeze(
        rerun / "boundaries.json",
        {
            "forecast": RERUN,
            "method": digest(Path(__file__)),
            "scanner": digest(Path(boundaries.__file__)),
            "results": out,
            "cuts": list(boundaries.CUTS),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    LOG.info("Boundary check %s", run_check(p.parse_args().root))
