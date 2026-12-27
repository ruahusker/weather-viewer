"""Can a second, wet FART realization add echoes without filling every gap?

Use exactly the original broad weather and physics forecasts, with no refit.
Treat their extra echoes as a reserve, limited by both predicted occupancy
and nearby risk relative to the season and location. No verification fields
are available to the blending function. Check on the 2025 development set.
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
    growth,
    ingredients,
    moist_anomaly,
    moist_apply,
    moist_compare,
    moist_issue,
    moist_learn,
    moist_limits,
    moist_resolution,
    moist_verify,
    rain_fields,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_lifetime import render

LOG = logging.getLogger(__name__)
METHODS = ("original", "area and nearby", "area and nearby with hydrostatic predictors")


def condition(risk: np.ndarray) -> np.ndarray:
    """Scale an increase by the more conservative of the two forecasts of nearby weather."""
    if (
        risk.shape[-1] != 3
        or not np.isfinite(risk).all()
        or risk.min() < 0
        or risk.max() > 1
    ):
        raise ValueError("Bad probabilities")
    clock, plain, full = np.moveaxis(moist_anomaly.odds(risk), -1, 0)
    delta = np.minimum(plain, full) - clock
    # Zero by half normal odds, full by twice normal odds. Absolute support
    # also rules out large relative increases in nearly dry surroundings.
    return growth.smooth(0.5 + 0.5 * delta / np.log(2)) * growth.smooth(
        np.minimum(risk[..., 1], risk[..., 2]) / 0.4
    )


def blend(
    raw: np.ndarray,
    risk: np.ndarray,
    ratio: np.ndarray,
    coarse: np.ndarray,
    ok: np.ndarray,
    h: int,
) -> np.ndarray:
    if raw.shape != (3, 128, 128) or ratio.shape != (25, 25, 2, 2) or not 13 <= h <= 60:
        raise ValueError("Wrong domain")
    old = raw[0]
    y = np.stack([old] * 3)
    ramp = render.ramp(h)
    if not ramp:
        return y
    trust = condition(risk)
    control = moist_apply.expand(np.stack([trust, 1 - trust], -1), coarse)[
        ..., 0
    ].astype("f")
    for j in (1, 2):
        target = moist_apply.expand(ratio[:, :, j - 1, :], coarse)[..., 0]
        guarded = moist_limits.blend(old, raw[j], target, ok, h)[1]
        change = np.maximum(guarded, 0) - np.maximum(old, 0)
        strength = np.where(change > 0, control, 1 - control)
        estimate = np.maximum(old, 0) + change * ramp * strength
        y[j] = np.where(ok & (estimate >= MIN_DBZ), estimate, CLEAR_DBZ)
        render.check(old, y[j], ok)
    return y


def issue(root: Path) -> None:
    src = root / "moist/plume30/forecast"
    rec = read(src / "receipt.json")
    base = ingredients.source(root, 2025)
    start = read(base / "receipt.json")
    a = moist_anomaly.inputs(root)
    v, ref = moist_issue.validation(root, "plume30")
    if (
        digest(src / "receipt.json") != moist_resolution.COARSE
        or digest(src / "method.json") != rec["method"]
        or digest(base / "receipt.json") != moist_learn.BASE
        or ref != moist_resolution.TRAIN
        or set(rec["files"]) != set(start["files"])
        or set(a["key"]) != set(rec["files"])
        or any(
            not np.array_equal(a[t], v[t])
            for t in ("key", "site", "valid", "lead", "group")
        )
    ):
        raise ValueError("Broken alignment")
    dest = root / "moist/reserve/forecast"
    dest.mkdir(exist_ok=True, parents=True)
    sig = freeze(
        dest / "method.json",
        {
            "code": digest(Path(__file__)),
            "maps": moist_resolution.COARSE,
            "rates": ref,
            "risk": moist_anomaly.CONTEXT,
            "limits": digest(Path(moist_limits.__file__)),
            "inputs": digest(Path(moist_anomaly.__file__)),
            "arms": METHODS,
            "expand": digest(Path(moist_apply.__file__)),
            "checks": digest(Path(render.__file__)),
        },
    )
    files = {}
    edits = np.zeros(2, dtype="i8")
    for j, (k, d) in enumerate(sorted(rec["files"].items()), 1):
        v0 = rain_fields.read(
            base / k,
            start["files"][k],
            start["manifest"],
            ("name", "lead", "valid", "support", "coarse"),
        )
        raw = rain_fields.read(src / k, d, rec["method"], ("maps",))["maps"]
        take = np.flatnonzero(a["key"] == k)
        if any(
            not np.array_equal(a["site" if t == "name" else t][take], v0[t])
            for t in ("name", "valid", "lead")
        ):
            raise ValueError("Forecast hour mismatch")
        maps = np.stack(
            [
                blend(
                    raw[i],
                    a["risk"][ix],
                    v["p"][ix],
                    v0["coarse"][i],
                    v0["support"][i],
                    int(a["lead"][ix]),
                )
                for i, ix in enumerate(take)
            ]
        )
        p = dest / k
        if not p.exists():
            with p.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, identity=sig, maps=maps, parent=d)
            p.with_suffix(".part").replace(p)
        with np.load(p, allow_pickle=False) as data:
            if (
                str(data["identity"]) != sig
                or str(data["parent"]) != d
                or not np.array_equal(data["maps"], maps)
            ):
                raise ValueError("Outputs changed")
        files[k] = digest(p)
        edits += np.sum((maps[:, 1:] >= 20) != (maps[:, :1] >= 20), axis=(0, 2, 3))
        if j % 150 == 0:
            LOG.info("Issued %d", j)
    LOG.info(
        "Sealed %s",
        freeze(
            dest / "receipt.json",
            {"files": files, "method": sig, "changed": edits.tolist()},
        ),
    )


def review(root: Path, pin: str, workers: int) -> None:
    folder = root / "moist/reserve/forecast"
    src = ingredients.source(root, 2025)
    rec = read(folder / "receipt.json")
    if (
        digest(folder / "receipt.json") != pin
        or digest(folder / "method.json") != rec["method"]
        or read(folder / "method.json")["code"] != digest(Path(__file__))
        or digest(src / "receipt.json") != moist_learn.BASE
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
        or set(read(src / "receipt.json")["files"]) != set(rec["files"])
    ):
        raise ValueError("Unsealed review")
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
                LOG.info("Verified %d", i)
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
            "%s FSS %s failed %s",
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
