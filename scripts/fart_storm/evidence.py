"""Select illustrations only after scoring. Never read candidate or radar inputs to fit.

The whole-test decision is unchanged. Deterministic examples include both extremes,
a median change across wet windows and the largest increase over quiet radar.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.storm_spatial import ANTENNAS
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, recount

LOG = logging.getLogger(__name__)
MIN_AREA = 4000
MIN_WET = 121


def rank(rows: list[dict]) -> list[tuple[str, dict]]:
    """Use unrounded individual-window differences, then fixed clock and site ties."""

    def ident(x: dict) -> tuple:
        return x["issue"], x["lead"], x["site"]

    wet = sorted(
        [r for r in rows if r["observed"] >= MIN_WET and r["delta"] is not None],
        key=lambda r: (r["delta"], ident(r)),
    )
    if len(wet) < 3:
        raise ValueError("Need three complete active cases")
    result = [
        ("Median change", wet[(len(wet) - 1) // 2]),
        ("Largest gain", wet[-1]),
        ("Largest loss", wet[0]),
    ]
    quiet = [r for r in rows if r["observed"] == 0 and r["false_change"] > 0]
    if quiet:
        largest = min(quiet, key=lambda r: (-r["false_change"], ident(r)))
        result.append(("Most added false echoes", largest))
    return result


def window(
    t: int, site: str, h: int, obs: np.ndarray, forecast: np.ndarray
) -> dict | None:
    if h < 36 or np.any(np.isfinite(obs).sum(axis=(1, 2)) < MIN_AREA):
        return None
    totals = np.stack([recount.frame(y, x) for y, x in zip(obs, forecast, strict=True)])
    summary = totals.sum(0)
    scores = [recount.fraction(r[4], r[5]) for r in summary]
    q = summary[:, 2] - summary[:, 3]
    return {
        "issue": t,
        "site": site,
        "lead": h,
        "observed": int(summary[0, 1]),
        "scores": scores,
        "delta": float(scores[1] - scores[0]) if None not in scores else None,
        "counts": totals[..., :4].astype("i8").tolist(),
        "false_change": int(q[1] - q[0]),
    }


def run(root: Path, group: str, name: str, pin: str) -> None:
    report, info, files, arm, dest = recount.bindings(root, group, name, pin)
    proof = dest / "recount.json"
    if archive.read(proof)["report"] != pin:
        raise ValueError("Require completed independent arithmetic")
    pool = []
    for key in sorted(report["files"]):
        base, model, obs = recount.read(info, key, files, arm)
        for j, (site, h) in enumerate(cases.pairs(info, int(key))):
            row = window(
                int(key), site, h, obs[j], np.stack((base[j], model[j]), axis=1)
            )
            if row is not None:
                pool.append(row)
    chosen = []
    arrays = []
    for description, row in rank(pool):
        t, site, h = row["issue"], row["site"], row["lead"]
        j = cases.pairs(info, t).index((site, h))
        base, model, obs = recount.read(info, str(t), files, arm)
        arrays.append(np.stack((base[j], model[j], obs[j]), axis=1))
        chosen.append({**row, "selection": description, "location": ANTENNAS[site]})
    path = dest / "examples.npz"
    if not path.exists():
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez_compressed(f, report=pin, tiles=np.stack(arrays))
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as z:
        if str(z["report"]) != pin or not np.array_equal(
            z["tiles"], np.stack(arrays), equal_nan=True
        ):
            raise ValueError("Changed illustration")
    summary = {
        "report": pin,
        "recount": digest(proof),
        "source": digest(Path(__file__)),
        "file": digest(path),
        "min_area": MIN_AREA,
        "min_wet": MIN_WET,
        "complete": len(pool),
        "wet": sum(r["observed"] >= MIN_WET and r["delta"] is not None for r in pool),
        "quiet": sum(r["observed"] == 0 for r in pool),
        "illustrations": chosen,
    }
    LOG.info("Examples %s", freeze(dest / "examples.json", summary))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("fit", "reserve"))
    p.add_argument("name")
    p.add_argument("--report", required=True)
    a = p.parse_args()
    run(a.root, a.group, a.name, a.report)
