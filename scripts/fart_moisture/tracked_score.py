"""Independent matched F04–12 radar scores for the tracked-weather study."""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_moisture import metrics, tracked_blend
from scripts.fart_moisture.environment import TILE
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive
from scripts.fart_moisture.placement import matched

LOG = logging.getLogger(__name__)
DEV = "63ec837358c64966c7bcf5662caee08abda0c1d6b4e8db4f44824eab0b62f2cb"
SEED = 2574
CONTROLS = ("public", "tracked", "base", "sharp")


def pairs(directory: Path, seed: int, pin: str) -> Iterator[tuple[dict, np.ndarray]]:
    base = directory / f"sharpen-{seed}"
    observed = directory / f"observed-{seed}"
    index = base / "receipt.json"
    key = observed / "labels.json"
    if sha(key) != pin:
        raise ValueError("Unexpected verification archive")
    receipt = json.loads(index.read_bytes())
    labels = json.loads(key.read_bytes())
    if (
        labels["prediction"] != sha(index)
        or set(receipt["files"]) != set(labels["records"])
        or not labels["records"]
    ):
        raise ValueError("Unknown forecasts")
    for name, sig in receipt["files"].items():
        path = base / name
        obs = observed / name
        if sha(path) != sig or sha(obs) != labels["records"][name]:
            raise ValueError("Mismatched paired inputs")
        with (
            np.load(path, allow_pickle=False) as z,
            np.load(obs, allow_pickle=False) as y,
        ):
            r = {k: z[k] for k in z.files}
            if (
                str(y["source"]) != sig
                or int(y["verified"]) != int(r["issue"]) + int(r["lead"])
                or y["measured"].shape != (len(r["mask"]), 2)
            ):
                raise ValueError("Time or forecast mismatch")
            yield r, y["measured"].astype("f")


def image(row: dict, fields: np.ndarray, missing: float = -32.0) -> np.ndarray:
    data = np.full((*fields.shape[:-1], TILE, TILE), missing, "f")
    data[..., row["i"], row["j"]] = fields
    return data


def predict(
    row: dict,
    methods: dict[
        str, tracked_blend.Blend | tracked_blend.Retain | tracked_blend.Detail
    ],
) -> np.ndarray:
    controls = [row[k].astype("f") / 100.0 for k in CONTROLS]
    pop, rate = row["pop"].astype("f"), row["rate"].astype("f")
    if all(isinstance(b, tracked_blend.Detail) for b in methods.values()):
        maps = image(
            row, np.stack([controls[1], controls[2], controls[0], pop, rate]), 0.0
        )
        extra = [
            b.predict(int(row["lead"]), *maps)[row["i"], row["j"]]
            for b in methods.values()
        ]
        return np.stack([*controls, *extra])
    extra = [
        b.predict(
            int(row["lead"]),
            controls[1],
            controls[2],
            controls[0] if isinstance(b, tracked_blend.Retain) else controls[3],
            pop,
            rate,
        )
        for b in methods.values()
    ]
    return np.stack([*controls, *extra])


def evaluate(
    row: dict, observed: np.ndarray, forecasts: np.ndarray, inner: bool, detail: bool
) -> dict:
    valid = (row["mask"] if inner else np.ones_like(row["mask"])) & row["eligible"]
    reduced = np.minimum(row["low"].astype("f") / 100.0, forecasts)
    out = {}
    for i, (label, pred) in enumerate([("scores", forecasts), ("low", reduced)]):
        if i and not detail:
            continue
        target = image(row, np.where(valid, observed[:, i], np.nan), np.nan)
        if not np.isfinite(target).any():
            out[label] = np.zeros(
                (len(pred), len(metrics.LEVELS), len(metrics.TOTALS)), float
            )
            if not i:
                out["valid_area"] = 0
                if detail:
                    out["placement"] = np.zeros((len(pred) - 1, 2, 7))
            continue
        maps = image(row, pred)
        m = metrics.Match(target, maps[0])
        out[label] = np.stack([m.score(a) for a in maps])
        if not i:
            out["valid_area"] = m.n
            if detail:
                out["placement"] = matched(m, maps)
    return out


def develop(
    root: Path,
    dest: Path,
    detail: bool,
    inner: bool,
    retain: bool = False,
    structure: bool = False,
    fringe: bool = False,
) -> None:
    if dest.exists():
        raise ValueError("Report already saved")
    start = time.monotonic()
    methods = tracked_blend.retention() if retain else tracked_blend.candidates()
    if structure:
        methods = tracked_blend.structures()
    if fringe:
        methods = tracked_blend.fringes()
    rows = []
    for row, target in pairs(root / "development", SEED, DEV):
        lead = int(row["lead"])
        valid = int(row["issue"]) + lead
        if not (4 <= lead <= 12 and instant(valid).year == 2025):
            raise ValueError("Development only")
        values = predict(row, methods)
        result = evaluate(row, target, values, inner, detail)
        rows.append(
            {
                "valid": valid,
                "lead": lead,
                "site": str(row["site"]),
                "day": int(row["day"]),
                **result,
            }
        )
        if len(rows) % 150 == 0:
            LOG.info("%d rows in %.1fs", len(rows), time.monotonic() - start)
    meta = {
        "code": sha(Path(__file__)),
        "blend": sha(Path(tracked_blend.__file__)),
        "input": DEV,
        "design": {k: asdict(v) for k, v in methods.items()},
        "interior": inner,
    }
    archive(
        dest,
        meta=json.dumps(meta),
        methods=(*CONTROLS, *methods),
        **{k: np.stack([r[k] for r in rows]) for k in rows[0]},
    )
    LOG.info("Saved %d cases %s", len(rows), sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--detail", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--retain", action="store_true")
    p.add_argument("--structure", action="store_true")
    p.add_argument("--fringe", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(1)
    develop(a.folder, a.dest, a.detail, not a.all, a.retain, a.structure, a.fringe)
