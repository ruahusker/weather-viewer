"""Condition same-launch weather on nearby echo odds before the 3 km sampler.

Use only out-of-date-group predictions for the current season and location
and for FART's own atmosphere. Never use the map-based comparator as guidance.
Pair two treatments, one with the 30 km water budget, with the r29 control.
Hold all generator weights, random inputs and intensity relationships fixed.
No truth, motion editing or postprocessing in the issuing command.
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import refl_gen as gen
from scripts.fart_analysis import (
    ingredients,
    moist_apply,
    moist_compare,
    moist_context,
    moist_issue,
    moist_learn,
    moist_resolution,
    moist_response,
    moist_verify,
    rain_fields,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import replay
from scripts.fart_moisture.forecasts import SHARP

LOG = logging.getLogger(__name__)
TAG = "anomaly"
CONTEXT = "293ae361ddccd2f88a48874078cfcfe962c3a263f63dcffe9c78ccfee8abefb8"
DYNAMICS = {
    "receipt-0.json": "d02f8c5b259a12202c23c6daa7667b59e2e4c6ee5ee0edfb30a6eb08d2192975",
    "receipt-1.json": "ca44f954339cb19863221e39462ffc45e59e3eaa94f87dd6cb2885d2f4057576",
}


def odds(p: np.ndarray) -> np.ndarray:
    bounded = np.clip(p, 0.025, 0.95)
    return np.log(bounded) - np.log1p(-bounded)


def inputs(root: Path) -> dict:
    path = root / "moist/context"
    idx = read(path / "report.json")
    spec = read(path / "method.json")
    if (
        digest(path / "report.json") != CONTEXT
        or digest(path / "method.json") != idx["method"]
        or digest(path / "forecast.npz") != idx["forecast"]
        or spec["code"] != digest(Path(moist_context.__file__))
        or spec["modes"]
        != ["time_place", "time_place_map", "atmosphere", "with_probabilities"]
    ):
        raise ValueError("Unexpected probability forecast")
    with np.load(path / "forecast.npz", allow_pickle=False) as data:
        if str(data["pin"]) != idx["method"]:
            raise ValueError("Bad network receipt")
        v = {k: data[k] for k in ("site", "lead", "valid", "key", "group")}
        # The calibrated map forecast at index 1 stays out of both treatments.
        v["risk"] = data["p"][..., [0, 2, 3], 0]
    if v["risk"].shape != (11664, 25, 25, 3) or not np.array_equal(
        v["group"], moist_learn.block(v["valid"] - v["lead"])
    ):
        raise ValueError("Changed schedule")
    for k in range(moist_learn.N_FOLDS):
        moist_learn.folds(v, k)
    return v


def gain(p: np.ndarray, z: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Require agreement on departures from normal. Keep conditional intensity."""
    if (
        p.shape != (*z.shape[:-1], 3)
        or z.shape != (len(h), 25, 25, 11)
        or not np.isfinite(p).all()
        or not np.isfinite(z).all()
        or p.min() < 0
        or p.max() > 1
        or z[..., -1].min() < 0.99
        or np.any(h < 13)
        or np.any(h > 60)
    ):
        raise ValueError("Bad precursor")
    normal, weather, full = np.moveaxis(odds(p), -1, 0)
    a, b = weather - normal, full - normal
    agree = np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0)
    # Let even a large anomaly change the input rain probability by at most
    # five points. Suppress increases at low absolute risk and suppress
    # decreases at high absolute risk. No unconditional initiation.
    wet = np.clip((p[..., 2] - 0.30) / 0.27, 0, 1)
    dry = np.clip((0.42 - p[..., 2]) / 0.25, 0, 1)
    value = 0.25 * np.tanh(agree) * np.where(agree > 0, wet, dry)
    # The elapsed hour's liquid source and sink are both in mm. Use their
    # normalized difference to change the relative strength of this same
    # signal. Demand stronger agreement where updrafts are unresolved.
    cond, evap, lift = z[..., 1], z[..., 2], z[..., 3]
    budget = (cond - evap) / (0.04 + cond + evap)
    ascent = np.clip(lift / 0.06, 0, 1)
    wet_support = 0.22 + 0.78 * np.maximum(np.maximum(budget, 0), ascent)
    dry_support = 1.0 - 0.75 * np.maximum(np.maximum(budget, 0), ascent)
    with_water = value * np.where(agree > 0, wet_support, dry_support)
    ramp = moist_response.scale(h)[:, None, None, None]
    return (ramp * np.stack((value, with_water), axis=-1)).astype("f")


def issue(root: Path, device: str) -> None:
    v = inputs(root)
    extra, receipts = moist_learn.open_physics(root, "plume30")
    path, rec = rain_fields.source(ingredients.records(root, 2025), 2025)
    if (
        digest(path / "receipt.json") != moist_issue.PRED
        or receipts != DYNAMICS
        or set(rec["files"]) != set(v["key"])
    ):
        raise ValueError("Invalid sources")
    out = root / "moist" / TAG / "forecast"
    out.mkdir(parents=True, exist_ok=True)
    sig = freeze(
        out / "method.json",
        {
            "code": digest(Path(__file__)),
            "calibration": CONTEXT,
            "dynamics": DYNAMICS,
            "source": moist_issue.PRED,
            "conditioning": digest(Path(moist_response.__file__)),
            "application": digest(Path(moist_apply.__file__)),
            "weights": digest(SHARP / "sharp_best.pt"),
            "generator": digest(Path(gen.__file__)),
            "replay": digest(Path(replay.__file__)),
            "arms": ["original", "departure", "departure with water"],
            "device": device,
            "batch": rain_fields.BATCH,
            "readout": "2025 development only",
        },
    )
    net = replay.Generator(device)
    files = {}
    start = time.monotonic()
    changed = np.zeros((2, 3), "i8")
    for j, (k, h) in enumerate(sorted(rec["files"].items()), 1):
        f = out / k
        ix = np.flatnonzero(v["key"] == k)
        z = np.stack(
            [
                extra.pop(
                    (
                        str(v["site"][i]),
                        int(v["valid"][i] - v["lead"][i]),
                        int(v["lead"][i]),
                    )
                )
                for i in ix
            ]
        )
        g = gain(v["risk"][ix], z, v["lead"][ix])
        if not f.exists():
            a = rain_fields.read(path / k, h, rec["manifest"], moist_resolution.WEATHER)
            if any(
                not np.array_equal(a[t], v["site" if t == "name" else t][ix])
                for t in ("name", "valid", "lead")
            ):
                raise ValueError("Changed station or time")
            x = moist_apply.issue_fields(a, g, net)
            with f.with_suffix(".part").open("wb") as s:
                np.savez_compressed(s, maps=x, source=h, identity=sig, gains=g)
            f.with_suffix(".part").replace(f)
        with np.load(f, allow_pickle=False) as dataset:
            x = dataset["maps"]
            if (
                str(dataset["source"]) != h
                or str(dataset["identity"]) != sig
                or not np.array_equal(g, dataset["gains"])
                or x.shape != (len(ix), 3, 128, 128)
                or not np.isfinite(x).all()
            ):
                raise ValueError("Incomplete maps")
        early = v["lead"][ix] <= 15
        if np.any(x[early] != x[early, :1]):
            raise ValueError("Changed protected early maps")
        for t, level in enumerate((20, 35, 45)):
            changed[:, t] += np.sum(
                (x[:, 1:] >= level) != (x[:, :1] >= level), axis=(0, 2, 3)
            )
        files[k] = digest(f)
        if j % 120 == 0:
            LOG.info(
                "Generated %d/%d %.1fs", j, len(rec["files"]), time.monotonic() - start
            )
    if extra:
        raise ValueError("Unused hours")
    LOG.info(
        "Sealed %s",
        freeze(
            out / "receipt.json",
            {
                "method": sig,
                "files": files,
                "threshold_changes": changed.tolist(),
                "leads": len(v["lead"]),
            },
        ),
    )


def review(root: Path, pin: str, workers: int) -> None:
    folder = root / "moist" / TAG / "forecast"
    rec = read(folder / "receipt.json")
    meta = read(folder / "method.json")
    path = ingredients.source(root, 2025)
    if (
        digest(folder / "receipt.json") != pin
        or digest(folder / "method.json") != rec["method"]
        or meta["code"] != digest(Path(__file__))
        or meta["calibration"] != CONTEXT
        or digest(path / "receipt.json") != moist_learn.BASE
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
        or set(read(path / "receipt.json")["files"]) != set(rec["files"])
    ):
        raise ValueError("Unsealed forecasts")
    out = folder.parent / "review"
    out.mkdir(exist_ok=True)
    rows = []
    changed = crossed = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=moist_verify.setup,
        initargs=(root, folder, pin),
    ) as pool:
        for i, (drift, cross, r) in enumerate(
            pool.map(moist_verify.case, sorted(rec["files"]), chunksize=4), 1
        ):
            changed += drift
            crossed += cross
            rows.append(r)
            if i % 120 == 0:
                LOG.info("Reviewed %d files %d control crossings", i, crossed)
    if crossed:
        raise ValueError("Changed original decisions")
    results = {}
    for name in moist_verify.PAIRS:
        a = moist_compare.combine([r[name] for r in rows])
        if len(a["start"]) != 11454:
            raise ValueError("Unexpected coverage")
        card = moist_verify.summary(a)
        results[name] = {
            "card": card,
            "scores": moist_compare.save_scores(out, name, a),
        }
        LOG.info("%s F36+ %s", name, card["late"]["thresholds"]["20"]["fss33"])
    LOG.info(
        "Completed %s",
        freeze(
            out / "report.json",
            {
                "code": digest(Path(__file__)),
                "metrics": digest(Path(moist_verify.__file__)),
                "forecast": pin,
                "results": results,
                "control_changed_pixels": changed,
                "control_changed_20": crossed,
            },
        ),
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("step", choices=("issue", "review"))
    parser.add_argument("--device", default="mps", choices=("cpu", "mps"))
    parser.add_argument("--receipt")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    args = parser.parse_args()
    if args.step == "issue":
        issue(args.root, args.device)
    elif args.receipt:
        review(args.root, args.receipt, args.workers)
    else:
        raise ValueError("Forecast digest required")
