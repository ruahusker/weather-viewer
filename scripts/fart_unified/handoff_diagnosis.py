"""Separate changes to early echo area from losses of correctly forecast echoes.

Descriptive only. Measure completed site maps or the existing before-and-after
diagnostic, never infer an unobserved generator field by inverting a threshold.
All hours here are later than the reserved launch calendar.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains import grids, refl_gen
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import score_live
from scripts.fart_storm import archive, recount
from scripts.fart_unified import handoff_fields as fields

LOG = logging.getLogger(__name__)
THRESHOLDS = (5, 20, 35)
GENERATOR = "ca94dad85ab42577a550962c8dd10e12487fa94c7b11b7f4a642aab938938287"
SIX = "9c4feeb7f6768a137b0cbe28937d95090bbd97bb7a94e22cc9ed64ac6afc7391"


def inputs(root: Path, extra: str | None = None) -> dict:
    path = fields.folder(root) / "issued"
    combined = {}
    rows = [("six.json", SIX, fields.ISSUES)]
    if extra:
        rows.append(("followup.json", extra, (fields.DAY + "16",)))
    for name, signature, stamps in rows:
        item = archive.read(path / name, signature)
        if (
            item["source"] != digest(Path(fields.__file__))
            or item["reader"] != digest(Path(grids.__file__))
            or tuple(item["issues"]) != stamps
        ):
            raise ValueError("Changed issue, reader or date")
        combined.update(item["issues"])
    return combined


def observed(p: Path) -> tuple[np.ndarray, dict]:
    with np.load(p, allow_pickle=False) as z:
        t = str(z["stamp"])
        sites = json.loads(str(z["sites"]))
        if (
            p.stem != "radar-" + t
            or not "2026122718" <= t <= "2026122822"
            or len(sites) < 65
        ):
            raise ValueError("Unregistered radar sample")
        y = z["composite"]
    if y.shape != (int(grid.mask().sum()),) or np.isinf(y).any():
        raise ValueError("Unaligned radar")
    return y, {"radars": len(sites), "sha": digest(p)}


def area(a: np.ndarray) -> list[int]:
    if not np.isfinite(a).all():
        raise ValueError("Missing forecast")
    return [int((a >= d).sum()) for d in THRESHOLDS]


def skill(y: np.ndarray, layers: list[np.ndarray]) -> dict:
    """Compare three-kilometer fields on the measured continental interior."""
    truth = score_live.image(y)
    forecasts = [score_live.image(x) for x in layers]
    ok = np.isfinite(truth)
    if not ok.any() or any(not np.isfinite(x[ok]).all() for x in forecasts):
        raise ValueError("Incomplete paired support")
    support = recount.windows(ok)
    use = ok & (support >= 109)
    support = support[use]
    rows = {}
    for d in (20, 35):
        actual = ok & (truth >= d)
        f = recount.windows(actual)[use] / support
        entries = []
        for x in forecasts:
            pred = ok & (x >= d)
            g = recount.windows(pred)[use] / support
            entries.append(
                [
                    int(ok.sum()),
                    int(actual.sum()),
                    int(pred.sum()),
                    int((pred & actual).sum()),
                    float(2 * (f * g).sum()),
                    float((f * f + g * g).sum()),
                ]
            )
        rows[str(d)] = entries
    return rows


def raw(path: Path, t: str, h: int) -> tuple:
    """Use the actual operational prefilter on the complete extended raster."""
    if not 4 <= h <= 12 or not ("2026122707" <= t <= "2026122719" or t == "2026122816"):
        raise ValueError("Outside recorded hours")
    mask = grid.mask()
    rt = path / "plains/experiments/tracked" / t / f"f{h:02d}.npz"
    if rt.is_symlink():
        raise ValueError("Unexpected linked field")
    with np.load(rt, allow_pickle=False) as z:
        if str(z["issue"]) != t or int(z["lead"]) != h:
            raise ValueError("Mixed tracked sample")
        tracked, final = z["tracked"], z["composite"]
    if not np.isfinite(tracked).all() or not np.isfinite(final).all():
        raise ValueError("Missing field")
    full = np.full(mask.shape, -32, dtype="f")
    full[mask] = tracked
    filtered = refl_gen.despeckle_input_dbz(full)[mask]
    return [tracked, filtered, final], digest(rt)


def stages(root: Path, data: Path, extra: str | None = None) -> dict:
    full = extra is not None
    ids = inputs(root, extra)
    if digest(Path(refl_gen.__file__)) != GENERATOR:
        raise ValueError("Different sharpener")
    results = {}
    meta = {}
    for i in [16] if full else range(7, 20):
        stamp = (fields.DAY if full else "20261227") + str(i).zfill(2)
        if full:

            def load(h: int, issue: str = stamp) -> np.ndarray:
                return fields.load(
                    fields.folder(root) / "issued", ids, issue, "reflectivity", h
                )
        elif i <= 14:
            base = root.parent / "short"
            proof = archive.read(base / stamp / "receipt.json")
            if proof["issued"] != stamp or any(
                digest(base / stamp / name) != proof["grids"][name]
                for name in ("index.json", "reflectivity.z16")
            ):
                raise ValueError("Unmatched earlier archive")
            reader = grids.Reader(base, stamp)

            def load(h: int, read: grids.Reader = reader) -> np.ndarray:
                return read._row("reflectivity", h)
        else:
            load = None
        row = {"hours": {}, "previous": area(load(3)) if load else None}
        for h in range(4, 13):
            layers, signature = raw(data, stamp, h)
            if load and not np.array_equal(load(h), layers[2]):
                raise ValueError(f"Recorded map differs for {stamp} F{h}")
            item = {"signature": signature, "area": [area(x) for x in layers]}
            if not full and 18 <= i + h <= 22 and 4 <= h <= 7:
                target = "20261227" + str(i + h)
                y, meta[target] = observed(
                    root.parent / "truth" / f"radar-{target}.npz"
                )
                item["counts"] = skill(y, layers)
            row["hours"][str(h)] = item
        results[stamp] = row
        LOG.info("Rechecked %s", stamp)
    return {"stages": results, "radar": meta}


def maps(root: Path, last: int | None, extra: str | None = None) -> dict:
    ids = inputs(root, extra)
    home = fields.folder(root)
    if last is None:
        return {
            "area": {
                t: {
                    k: [
                        area(fields.load(home / "issued", ids, t, k, h))
                        for h in fields.HOURS
                    ]
                    for k in fields.PARAMS
                }
                for t in ids
            }
        }
    if not 14 <= last <= 22:
        raise ValueError("Unregistered hour")
    valid = fields.DAY + str(last)
    obs, meta = observed(home / "radar" / f"radar-{valid}.npz")
    times = []
    forecast = []
    for t in reversed(ids):
        h = last - int(t[-2:])
        if h not in fields.HOURS:
            continue
        rendered = ids[t]["fields"]["reflectivity"]["hours"][str(h)]["render"]
        if datetime.fromisoformat(rendered) >= datetime.strptime(
            valid, "%Y%m%d%H"
        ).replace(tzinfo=UTC):
            raise ValueError("Not available before verification")
        times.append(h)
        forecast.append(fields.load(home / "issued", ids, t, "reflectivity", h))
    return {
        "valid": valid,
        "hours": times,
        "observations": meta,
        "counts": skill(obs, forecast),
    }


def run(
    root: Path, data: Path, stage: bool, latest: int | None, extra: str | None
) -> str:
    if stage and latest:
        raise ValueError("Choose one comparison at a time")
    cv2.setNumThreads(1)
    result = stages(root, data, extra) if stage else maps(root, latest, extra)
    tag = "stages" if stage else f"matched-{latest}" if latest else "area"
    path = fields.folder(root) / (tag + ("-16z" if extra else "") + ".json")
    return freeze(
        path,
        {
            "source": digest(Path(__file__)),
            "six": SIX,
            "additional": extra,
            "thresholds": THRESHOLDS,
            **result,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--stage", action="store_true")
    p.add_argument("--latest", type=int)
    p.add_argument("--extra")
    LOG.info("Comparison %s", run(**vars(p.parse_args())))
