"""Check pre-generation changes on 2025 forecasts against 3 km Level II radar.

Both transmitted rain coverage and 35 dBZ core counts may change in this
research test. Include raw scores for all thresholds. A changed strong echo
cannot pass the existing protected-core promotion rule.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import (
    cell_metrics,
    development,
    ingredients,
    moist_issue,
    moist_learn,
    rain_fields,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_lifetime import scoring
from scripts.fart_moisture import late_decision, metrics, placement, sequence_common

LOG = logging.getLogger(__name__)
STATE = None
PAIRS = {"learned": (0, 1), "guided": (0, 2), "physics_contribution": (1, 2)}


def single(y: np.ndarray, maps: np.ndarray, meta: dict) -> dict:
    obs = metrics.Match(y, maps[0])
    old, new = maps >= 20
    edits = np.array(
        [
            [np.count_nonzero(d & obs.valid), np.count_nonzero(d & (y >= 20))]
            for d in (new & ~old, old & ~new)
        ]
    )
    centers = [cell_metrics.peaks(x, obs.valid, 35) for x in (y, *maps)]
    cores = np.stack([cell_metrics.match(x, centers[0], 24) for x in centers[1:]])
    return {
        **meta,
        "scores": np.stack([obs.score(x) for x in maps]),
        "placed": placement.matched(obs, maps)[0, 0],
        "edits": edits,
        "cores": cores,
    }


def pair(now: tuple, later: tuple) -> dict:
    y0, x0, m = now
    y, x, n = later
    if (
        any(m[k] != n[k] for k in ("start", "base", "site"))
        or (m["offset"], n["offset"]) not in scoring.SPANS
    ):
        raise ValueError("Unrelated times")
    mask = np.isfinite(y0) & np.isfinite(y)
    if not mask.any():
        raise ValueError("Disjoint radar")
    common = sequence_common.compare(x0, x, y0, y, 20.0)[0]
    totals = []
    fixed = []
    hits = mask & (x0[0] >= 20) & (y0 >= 20)
    for active in (False, True):
        event = mask & ((y0 >= 20) == active) & ((y >= 20) != active)
        forecast = mask & ((x0 >= 20) == active) & ((x >= 20) != active)
        totals.append(
            np.stack(
                (
                    np.full(2, event.sum()),
                    forecast.sum((1, 2)),
                    (event & forecast).sum((1, 2)),
                ),
                -1,
            )
        )
        selected = hits & ((y >= 20) == active)
        fixed.append(np.r_[selected.sum(), (selected & (x >= 20)).sum((1, 2))])
    return {
        **n,
        "span": n["offset"] - m["offset"],
        "common": common,
        "transitions": np.stack(totals, 1),
        "fixed": np.stack(fixed),
    }


def setup(root: Path, folder: Path, pin: str) -> None:
    global STATE
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    path = ingredients.source(root, 2025)
    if digest(folder / "receipt.json") != pin:
        raise ValueError("Unregistered prediction")
    STATE = (
        folder,
        read(folder / "receipt.json"),
        path,
        read(path / "receipt.json"),
        development.read(root),
    )


def case(key: str) -> tuple:
    dest, rec, path, base, obs = STATE
    raw = rain_fields.read(dest / key, rec["files"][key], rec["method"], ("maps",))[
        "maps"
    ]
    sample = rain_fields.read(
        path / key,
        base["files"][key],
        base["manifest"],
        ("lead", "valid", "at", "name", "offset", "support", "base"),
    )
    changes = int(np.sum(raw[:, 0] != sample["base"]))
    crossed = int(np.sum((raw[:, 0] >= 20) != (sample["base"] >= 20)))
    if not np.isfinite(raw).all() or raw.shape != (len(sample["lead"]), 3, 128, 128):
        raise ValueError("Broken maps")
    singles = {k: [] for k in PAIRS}
    pairs = {k: [] for k in PAIRS}
    for j in range(0, len(raw), 3):
        items = {k: [] for k in PAIRS}
        for i in range(j, j + 3):
            row = {k: v[i] for k, v in sample.items()}
            if (
                not 13 <= row["lead"] <= 60
                or int(row["offset"]) != i - j
                or not np.array_equal(row["support"], sample["support"][j])
                or not np.array_equal(row["at"], sample["at"][j])
            ):
                raise ValueError("Discontinuous support")
            meta = scoring.metadata({**row, "primary": True})
            y = obs.get((str(row["name"]), int(row["valid"])))
            if y is not None and (
                not np.isfinite(y).any() or np.any(np.isfinite(y) & ~row["support"])
            ):
                raise ValueError("Shifted radar")
            for name, (first, second) in PAIRS.items():
                if y is None:
                    items[name].append(None)
                else:
                    x = raw[i, [first, second]]
                    items[name].append((y, x, meta))
                    singles[name].append(single(y, x, meta))
        for name, v in items.items():
            for a, b in scoring.SPANS:
                if v[a] is not None and v[b] is not None:
                    pairs[name].append(pair(v[a], v[b]))
    return (
        changes,
        crossed,
        {
            k: {
                **(scoring.pack(singles[k]) if singles[k] else {}),
                **(scoring.pack(pairs[k], "pair_") if pairs[k] else {}),
            }
            for k in PAIRS
        },
    )


def summary(data: dict) -> dict:
    card = scoring.card(data, independent=False, draws=8000)
    for name, q in (("earlier", data["base"] < 36), ("late", data["base"] >= 36)):
        total, _ = scoring.combine(data, q, "", 8000)
        terms = total("cores")
        card[name]["cores"] = {
            k: late_decision.paired(y) for k, y in cell_metrics.scores(terms).items()
        }
        card[name]["cores"]["counts"] = terms[0].tolist()
    return card


def run(root: Path, tag: str, pin: str, workers: int) -> None:
    folder = root / "moist" / tag / "forecast"
    if (
        digest(folder / "receipt.json") != pin
        or digest(ingredients.source(root, 2025) / "receipt.json") != moist_learn.BASE
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
    ):
        raise ValueError("Verify sealed inputs")
    rec = read(folder / "receipt.json")
    if (
        rec["method"] != digest(folder / "method.json")
        or read(folder / "method.json")["code"] != digest(Path(moist_issue.__file__))
        or set(rec["files"])
        != set(read(ingredients.source(root, 2025) / "receipt.json")["files"])
    ):
        raise ValueError("Changed method or coverage")
    dest = folder.parent / "review"
    dest.mkdir(exist_ok=True)
    rows = []
    changed = cross = 0
    with ProcessPoolExecutor(
        max_workers=workers, initializer=setup, initargs=(root, folder, pin)
    ) as pool:
        for i, (n, t, r) in enumerate(
            pool.map(case, sorted(rec["files"]), chunksize=3), 1
        ):
            changed += n
            cross += t
            rows.append(r)
            if i % 120 == 0:
                LOG.info(
                    "Radar %d/%d baseline differences %d crossings %d",
                    i,
                    len(rec["files"]),
                    changed,
                    cross,
                )
    result = {}
    for name in PAIRS:
        seq = [x[name] for x in rows]
        keys = set().union(*(a.keys() for a in seq))
        a = {k: np.concatenate([x[k] for x in seq if k in x]) for k in sorted(keys)}
        if len(a["start"]) < 0.90 * 11664:
            raise ValueError("Too few matched forecasts")
        path = dest / (name + ".npz")
        if not path.exists():
            with path.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, **a)
            path.with_suffix(".part").replace(path)
        with np.load(path, allow_pickle=False) as z:
            if any(not np.array_equal(z[k], v) for k, v in a.items()):
                raise ValueError("Score drift")
        card = summary(a)
        LOG.info(
            "%s late %s failed %s",
            name,
            card["late"]["thresholds"]["20"]["fss33"],
            card["summary"]["failed"],
        )
        result[name] = {"card": card, "scores": digest(path)}
    LOG.info(
        "Reviewed %s",
        freeze(
            dest / "report.json",
            {
                "code": digest(Path(__file__)),
                "forecast": pin,
                "control_changed_pixels": changed,
                "control_changed_20": cross,
                "results": result,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag")
    p.add_argument("--receipt", required=True)
    p.add_argument("--workers", type=int, default=7, choices=range(1, 10))
    a = p.parse_args()
    run(a.root, a.tag, a.receipt, a.workers)
