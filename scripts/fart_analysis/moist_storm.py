"""Transfer a fixed pre-existing decay rule to the two power-weighted forecasts.

Only use the storm fade from the earlier growth experiment. Keep the complete
growth side and forecast-hour ramp from the power test. Measure direct changes
in false coverage, supported continuation, exits and equal-area placement.
The same dates guided development. Never treat them as independent confirmation.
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
    moist_compare,
    moist_learn,
    moist_power,
    moist_verify,
    rain_fields,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_lifetime import render

LOG = logging.getLogger(__name__)
SOURCE = "7162cbaba6a69c4213a0f3223dcef8025a9dead5da7838d4d63b606394458759"


def fade(
    maps: np.ndarray, thunder: np.ndarray, gauge: np.ndarray, mask: np.ndarray, h: int
) -> np.ndarray:
    if (
        maps.shape != (3, 128, 128)
        or not mask.shape == maps.shape[1:] == thunder.shape == gauge.shape
        or not np.isfinite(gauge).all()
        or not np.isfinite(thunder).all()
        or mask.dtype != bool
    ):
        raise ValueError("Invalid support")
    ramp = render.ramp(h)
    if not ramp:
        if not np.all(maps == maps[:1]):
            raise ValueError("Early change")
        return maps.copy()
    # Same size and shape as the earlier storm check. Restrict to places
    # where the control already showed returns and both forecasts are weak.
    x = maps[0]
    dry = growth.smooth((thunder - 0.012) / 0.055) * growth.smooth(
        (0.20 - gauge) / 0.17
    )
    loss = growth.candidates()["storm"].fade * ramp * dry
    result = maps.copy()
    for j in (1, 2):
        z = maps[j]
        body = growth.smooth((35 - z) / 10) * growth.smooth(z / 12)
        amount = z - loss * body
        eligible = (x >= MIN_DBZ) & (x < 34.98) & (z < 34.98)
        result[j] = np.where(
            eligible, np.where(amount >= MIN_DBZ, amount, CLEAR_DBZ), z
        )
        render.check(x, result[j], mask)
    return result


def issue(root: Path) -> None:
    folder = root / "moist/power/forecast"
    src = read(folder / "receipt.json")
    path = ingredients.source(root, 2025)
    rec = read(path / "receipt.json")
    if (
        digest(folder / "receipt.json") != SOURCE
        or digest(folder / "method.json") != src["method"]
        or read(folder / "method.json")["code"] != digest(Path(moist_power.__file__))
        or digest(path / "receipt.json") != moist_learn.BASE
        or set(src["files"]) != set(rec["files"])
    ):
        raise ValueError("Mismatched forecasts")
    out = root / "moist/storm/forecast"
    out.mkdir(exist_ok=True, parents=True)
    sig = freeze(
        out / "method.json",
        {
            "source": SOURCE,
            "base": moist_learn.BASE,
            "code": digest(Path(__file__)),
            "growth": digest(Path(growth.__file__)),
            "rule": "storm, fade only",
            "checks": digest(Path(render.__file__)),
        },
    )
    files = {}
    for j, (k, h) in enumerate(sorted(src["files"].items()), 1):
        a = rain_fields.read(
            path / k,
            rec["files"][k],
            rec["manifest"],
            ("lead", "surface", "bands", "coarse", "support"),
        )
        old = rain_fields.read(folder / k, h, src["method"], ("maps",))["maps"]
        outmaps = np.empty_like(old)
        if len(old) != len(a["lead"]):
            raise ValueError("Incomplete hours")
        for i, lead in enumerate(a["lead"]):
            z = np.stack((a["surface"][i, ..., 2], a["bands"][i, 1, ..., 1]), axis=-1)
            z = growth.expand(z, a["coarse"][i])
            outmaps[i] = fade(old[i], z[..., 0], z[..., 1], a["support"][i], int(lead))
        f = out / k
        if not f.exists():
            with f.with_suffix(".part").open("wb") as s:
                np.savez_compressed(s, identity=sig, maps=outmaps, source=h)
            f.with_suffix(".part").replace(f)
        with np.load(f, allow_pickle=False) as z:
            if (
                str(z["identity"]) != sig
                or str(z["source"]) != h
                or not np.array_equal(z["maps"], outmaps)
            ):
                raise ValueError("Changed issued weather")
        files[k] = digest(f)
        if j % 180 == 0:
            LOG.info("Prepared %d", j)
    LOG.info("Sealed %s", freeze(out / "receipt.json", {"method": sig, "files": files}))


def review(root: Path, pin: str, workers: int) -> None:
    folder = root / "moist/storm/forecast"
    src = ingredients.source(root, 2025)
    rec = read(folder / "receipt.json")
    if (
        digest(folder / "receipt.json") != pin
        or digest(folder / "method.json") != rec["method"]
        or read(folder / "method.json")["code"] != digest(Path(__file__))
        or digest(src / "receipt.json") != moist_learn.BASE
        or set(read(src / "receipt.json")["files"]) != set(rec["files"])
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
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
            raise ValueError("Incorrect match count")
        card = moist_verify.summary(a)
        detail = {
            str(h): moist_verify.scoring.group(
                a,
                (a["base"] >= h) & (a["base"] <= h + 11),
                (a["pair_base"] >= h) & (a["pair_base"] <= h + 11),
                8000,
            )
            for h in (12, 24, 36, 48)
        }
        results[name] = {
            "card": card,
            "scores": moist_compare.save_scores(out, name, a),
            "start_hour_bands": detail,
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
