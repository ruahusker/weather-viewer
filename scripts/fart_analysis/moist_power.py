"""Weight the wet reserve in linear reflectivity using forecast coverage.

Keep the existing setup including early ramps and 35 dBZ protection. Interpret
the 15 km prediction of echo fraction as a mixture weight for additional
linear return power. This is a display hypothesis, not a reflectivity
observation or a conversion of radar energy to precipitation volume.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains.refl_gen import CLEAR_DBZ, MIN_DBZ
from scripts.fart_analysis import (
    ingredients,
    moist_apply,
    moist_compare,
    moist_issue,
    moist_learn,
    moist_reserve,
    moist_resolution,
    moist_verify,
    rain_fields,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_lifetime import render

LOG = logging.getLogger(__name__)
SOURCE = "a3c3dfbf025309d7da1f6ba159796d08cc199017d169f4098c54091b0d2f32a4"


def mixture(
    ref: np.ndarray,
    proposal: np.ndarray,
    fraction: np.ndarray,
    mask: np.ndarray,
    h: int,
) -> np.ndarray:
    if (
        not 13 <= h <= 60
        or not ref.shape == proposal.shape == fraction.shape == mask.shape
        or not np.isfinite(fraction).all()
        or np.any((fraction < 0) | (fraction > 1))
    ):
        raise ValueError("Invalid mixture")
    render.check(ref, proposal, mask)
    if h <= 15 and not np.array_equal(ref, proposal):
        raise ValueError("Early change")
    # Only attenuate the supplementary source. Keep withdrawals and the
    # original clear value exactly as issued. Average power, then log it.
    z = np.where(ref >= MIN_DBZ, 10 ** (ref * 0.1), 0.0)
    wet = np.where(proposal >= MIN_DBZ, 10 ** (proposal * 0.1), 0.0)
    estimate = 10 * np.log10(np.maximum(z + fraction * (wet - z), 1.0))
    eligible = (proposal > ref) & (fraction < 1) & (ref < 34.98)
    result = np.where(
        eligible, np.where(estimate >= MIN_DBZ, estimate, CLEAR_DBZ), proposal
    )
    result = np.where(
        eligible, np.maximum(ref, np.minimum(proposal, result)), result
    ).astype("f")
    result[eligible & (fraction == 0)] = ref[eligible & (fraction == 0)]
    render.check(ref, result, mask)
    return result


def issue(root: Path) -> None:
    parent = root / "moist/reserve/forecast"
    src = read(parent / "receipt.json")
    path = ingredients.source(root, 2025)
    rec = read(path / "receipt.json")
    v, ref = moist_issue.validation(root, "plume30")
    if (
        digest(parent / "receipt.json") != SOURCE
        or digest(parent / "method.json") != src["method"]
        or read(parent / "method.json")["code"] != digest(Path(moist_reserve.__file__))
        or digest(path / "receipt.json") != moist_learn.BASE
        or ref != moist_resolution.TRAIN
        or set(src["files"]) != set(rec["files"])
        or set(rec["files"]) != set(v["key"])
    ):
        raise ValueError("Different parents")
    out = root / "moist/power/forecast"
    out.mkdir(exist_ok=True, parents=True)
    sig = freeze(
        out / "method.json",
        {
            "code": digest(Path(__file__)),
            "input": SOURCE,
            "fraction": ref,
            "application": digest(Path(moist_apply.__file__)),
            "guards": digest(Path(render.__file__)),
            "arms": [
                "original",
                "weighted reserve",
                "weighted reserve with physical predictors",
            ],
        },
    )
    files = {}
    for j, (k, h) in enumerate(sorted(src["files"].items()), 1):
        a = rain_fields.read(
            path / k,
            rec["files"][k],
            rec["manifest"],
            ("name", "lead", "valid", "coarse", "support"),
        )
        rows = np.flatnonzero(v["key"] == k)
        if any(
            not np.array_equal(a[t], v["site" if t == "name" else t][rows])
            for t in ("name", "lead", "valid")
        ):
            raise ValueError("Bad pairing")
        maps = rain_fields.read(parent / k, h, src["method"], ("maps",))["maps"]
        for i, idx in enumerate(rows):
            weight = moist_apply.expand(v["p"][idx, ..., 0], a["coarse"][i])
            for arm in (1, 2):
                maps[i, arm] = mixture(
                    maps[i, 0],
                    maps[i, arm],
                    weight[..., arm - 1],
                    a["support"][i],
                    int(a["lead"][i]),
                )
        dest = out / k
        if not dest.exists():
            with dest.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, identity=sig, parent=h, maps=maps)
            dest.with_suffix(".tmp").replace(dest)
        with np.load(dest, allow_pickle=False) as data:
            if (
                str(data["identity"]) != sig
                or str(data["parent"]) != h
                or not np.array_equal(data["maps"], maps)
            ):
                raise ValueError("Changed outputs")
        files[k] = digest(dest)
        if j % 180 == 0:
            LOG.info("Generated %d", j)
    LOG.info("Sealed %s", freeze(out / "receipt.json", {"method": sig, "files": files}))


def review(root: Path, pin: str, workers: int) -> None:
    folder = root / "moist/power/forecast"
    rec = read(folder / "receipt.json")
    path = ingredients.source(root, 2025)
    if (
        digest(folder / "receipt.json") != pin
        or digest(folder / "method.json") != rec["method"]
        or read(folder / "method.json")["code"] != digest(Path(__file__))
        or digest(path / "receipt.json") != moist_learn.BASE
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
        or set(read(path / "receipt.json")["files"]) != set(rec["files"])
    ):
        raise ValueError("Changed forecast")
    out = folder.parent / "review"
    out.mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=moist_verify.setup,
        initargs=(root, folder, pin),
    ) as pool:
        for i, (_, cross, r) in enumerate(
            pool.map(moist_verify.case, sorted(rec["files"]), chunksize=4), 1
        ):
            if cross:
                raise ValueError("Changed control")
            rows.append(r)
            if i % 180 == 0:
                LOG.info("Reviewed %d", i)
    results = {}
    for name in moist_verify.PAIRS:
        a = moist_compare.combine([r[name] for r in rows])
        if len(a["start"]) != 11454:
            raise ValueError("Wrong support")
        card = moist_verify.summary(a)
        results[name] = {
            "card": card,
            "scores": moist_compare.save_scores(out, name, a),
        }
        LOG.info(
            "%s %s failed %s",
            name,
            card["late"]["thresholds"]["20"]["fss33"],
            card["summary"]["failed"],
        )
    LOG.info(
        "Completed %s",
        freeze(
            out / "report.json",
            {
                "code": digest(Path(__file__)),
                "metrics": digest(Path(moist_verify.__file__)),
                "forecast": pin,
                "results": results,
            },
        ),
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--review")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    if args.review:
        review(args.root, args.review, args.workers)
    else:
        issue(args.root)
