"""Run the learned probability adjustment before the original generator.

Only predict with the fold held out of training. Issue first, evaluate the
sealed maps with a separate command. This never alters the live publisher.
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
from pipeline.plains.observations import instant
from scripts.fart_analysis import (
    ingredients,
    moist_compare,
    moist_issue,
    moist_learn,
    moist_resolution,
    moist_train,
    moist_verify,
    rain_fields,
)
from scripts.fart_analysis import moist_response as response
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import replay
from scripts.fart_moisture.forecasts import SHARP

LOG = logging.getLogger(__name__)
TAG = "response"


WIDTHS = response.optical_weights()


def expand(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Use identical interpolation weights for the field and its valid area.

    A single-channel mask and multi-channel values can use different
    fractional coordinate rounding in OpenCV. Compute both in the same pass.
    """
    if (
        z.shape != (25, 25, 2)
        or mask.shape != z.shape[:2]
        or mask.dtype != bool
        or not np.isfinite(z).all()
    ):
        raise ValueError("Unexpected gain or coverage")
    fields = np.dstack((z * mask[..., None], mask)).astype("f")
    result = WIDTHS @ np.moveaxis(fields, -1, 0) @ WIDTHS.T
    return np.moveaxis(result[:2] / np.maximum(result[2:], 1e-6), 0, -1)


def issue_fields(a: dict, gains: np.ndarray, net: replay.Generator) -> np.ndarray:
    args = ([], [], [])
    n = len(a["name"])
    for i in range(n):
        h = int(a["lead"][i])
        when = instant(int(a["valid"][i]))
        scalar = gen.make_scalar_cond(h, 0.0, when.hour, when.timetuple().tm_yday)
        x = a["weather"][i].astype("f")
        u = expand(gains[i], a["coarse"][i])
        if h <= 15 and u.any():
            raise ValueError("Unexpected short-lead change")
        for fields in (x, response.adjust(x, u[..., 0]), response.adjust(x, u[..., 1])):
            prior = gen.smooth_prior_from_env(*np.moveaxis(fields[..., :3], -1, 0))
            args[0].append(replay.channel(fields, h, prior))
            args[1].append(scalar)
            args[2].append(a["noise"][i])
    b = rain_fields.BATCH
    output = np.concatenate(
        [net.apply(*(v[j : j + b] for v in args)) for j in range(0, len(args[0]), b)]
    )
    result = np.where(
        a["support"][:, None], output.reshape(n, 3, 128, 128), gen.CLEAR_DBZ
    )
    if not np.isfinite(result).all():
        raise ValueError("Invalid output")
    early = a["lead"] <= 15
    if np.any(result[early] != result[early, :1]):
        raise ValueError("Short-lead drift")
    return result


def issue(root: Path, pin: str, device: str) -> None:
    src = root / "moist" / TAG / "learn"
    rec = read(src / "receipt.json")
    m = read(src / "method.json")
    if (
        digest(src / "receipt.json") != pin
        or digest(src / "method.json") != rec["method"]
        or m["train"] != digest(Path(moist_train.__file__))
        or m["adapt"] != digest(Path(response.__file__))
        or m["weights"] != digest(SHARP / "sharp_best.pt")
        or m["generator"] != digest(Path(gen.__file__))
        or m["modes"] != list(response.FITTED)
        or m["folds"] != moist_learn.N_FOLDS
    ):
        raise ValueError("Unrecognized fit")
    v = rain_fields.read(src / "corrections.npz", rec["gains"], rec["method"])
    if (
        v["gains"].shape != (11664, 25, 25, 2)
        or not np.isfinite(v["gains"]).all()
        or not np.array_equal(v["group"], moist_learn.block(v["valid"] - v["lead"]))
    ):
        raise ValueError("Broken calendar")
    for k in range(moist_learn.N_FOLDS):
        moist_learn.folds(v, k)
    path, index = rain_fields.source(ingredients.records(root, 2025), 2025)
    if digest(path / "receipt.json") != moist_issue.PRED or set(index["files"]) != set(
        v["key"]
    ):
        raise ValueError("Changed inputs")
    out = src.parent / "forecast"
    out.mkdir(exist_ok=True)
    sig = freeze(
        out / "method.json",
        {
            "code": digest(Path(__file__)),
            "fit": pin,
            "source": moist_issue.PRED,
            "generator": m["generator"],
            "replay": digest(Path(replay.__file__)),
            "weights": m["weights"],
            "device": device,
            "arms": moist_issue.ARMS,
            "batch": rain_fields.BATCH,
        },
    )
    net = replay.Generator(device)
    files = {}
    start = time.monotonic()
    changed = np.zeros((2, 3), "i8")
    for j, (k, h) in enumerate(sorted(index["files"].items()), 1):
        f = out / k
        rr = np.flatnonzero(v["key"] == k)
        if not f.exists():
            a = rain_fields.read(
                path / k, h, index["manifest"], moist_resolution.WEATHER
            )
            if any(
                not np.array_equal(a[t], v["site" if t == "name" else t][rr])
                for t in ("name", "lead", "valid")
            ):
                raise ValueError("Wrong forecast input")
            x = issue_fields(a, v["gains"][rr], net)
            with f.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(stream, maps=x, source=h, identity=sig)
            f.with_suffix(".part").replace(f)
        with np.load(f, allow_pickle=False) as z:
            x = z["maps"]
            if (
                x.shape != (len(rr), 3, 128, 128)
                or str(z["source"]) != h
                or str(z["identity"]) != sig
            ):
                raise ValueError("Inconsistent forecasts")
        for idx, dbz in enumerate((20.0, 35.0, 45.0)):
            changed[:, idx] += np.sum(
                (x[:, 1:] >= dbz) != (x[:, :1] >= dbz), axis=(0, 2, 3)
            )
        files[k] = digest(f)
        if j % 120 == 0:
            LOG.info(
                "Generated %d/%d %.1fs",
                j,
                len(index["files"]),
                time.monotonic() - start,
            )
    LOG.info(
        "Finished %s",
        freeze(
            out / "receipt.json",
            {
                "method": sig,
                "files": files,
                "threshold_changes": changed.tolist(),
                "leads": len(v["gains"]),
            },
        ),
    )


def review(root: Path, pin: str, workers: int) -> None:
    folder = root / "moist" / TAG / "forecast"
    rec = read(folder / "receipt.json")
    m = read(folder / "method.json")
    path = ingredients.source(root, 2025)
    if (
        digest(folder / "receipt.json") != pin
        or digest(folder / "method.json") != rec["method"]
        or m["code"] != digest(Path(__file__))
        or m["arms"] != list(moist_issue.ARMS)
        or digest(path / "receipt.json") != moist_learn.BASE
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
        or set(read(path / "receipt.json")["files"]) != set(rec["files"])
    ):
        raise ValueError("Unpaired radar review")
    out = folder.parent / "review"
    out.mkdir(exist_ok=True)
    rows = []
    changed = crossed = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=moist_verify.setup,
        initargs=(root, folder, pin),
    ) as pool:
        for i, (change, cross, r) in enumerate(
            pool.map(moist_verify.case, sorted(rec["files"]), chunksize=4), 1
        ):
            changed += change
            crossed += cross
            rows.append(r)
            if i % 120 == 0:
                LOG.info("Radar %d files %d control crossings", i, crossed)
    if crossed > 5:
        raise ValueError("Unexpected generator drift")
    results = {}
    for name in moist_verify.PAIRS:
        a = moist_compare.combine([r[name] for r in rows])
        if len(a["start"]) != 11454:
            raise ValueError("Unexpected support")
        card = moist_verify.summary(a)
        LOG.info(
            "%s late %s failed %s",
            name,
            card["late"]["thresholds"]["20"]["fss33"],
            card["summary"]["failed"],
        )
        results[name] = {
            "card": card,
            "scores": moist_compare.save_scores(out, name, a),
        }
    LOG.info(
        "Reviewed %s",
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("step", choices=("issue", "review"))
    p.add_argument("--receipt", required=True)
    p.add_argument("--device", default="mps", choices=("mps", "cpu"))
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    a = p.parse_args()
    if a.step == "issue":
        issue(a.root, a.receipt, a.device)
    else:
        review(a.root, a.receipt, a.workers)
