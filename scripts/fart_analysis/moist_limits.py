"""Check how much the two upstream anomaly members can add under r29 safeguards.

For each replay keep the original 35 dBZ cores. First check that restriction
alone, then restrict changes that already overfill the area indicated by
the probabilistic forecast. This is an explicit two-member blend. The input
members were generated before this decision and stay unchanged.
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
    moist_resolution,
    moist_verify,
    rain_fields,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_lifetime import render

LOG = logging.getLogger(__name__)
SOURCE = "4cfc82bc4bf8735efbf1e6b9f539e8d1ff8f1d6890db9697cf7c6b8e28a2097e"
ARMS = {"atmosphere": 1, "water": 2}


def area(x: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(x, (31, 31), 5, borderType=cv2.BORDER_REPLICATE)


def blend(
    ref: np.ndarray,
    proposal: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    lead: int,
) -> np.ndarray:
    """Retain the original intensity in existing cores and taper toward them."""
    if (
        not 13 <= lead <= 60
        or ref.shape != mask.shape
        or target.shape != mask.shape
        or proposal.shape != mask.shape
        or not np.isfinite(target).all()
        or target.min() < 0
        or target.max() > 1
        or not np.isfinite(proposal).all()
        or not np.isfinite(ref).all()
    ):
        raise ValueError("Invalid forecast pair")
    if lead <= 15:
        if not np.array_equal(ref, proposal):
            raise ValueError("Changed early hour")
        return np.stack((ref, ref))
    old = np.maximum(ref, 0)
    z = np.maximum(proposal, 0)
    # Saturate the extra member continuously below 35 dBZ. Never turn a
    # clear cell into a numerical core and never modify an existing core.
    capped = np.minimum(z, 28) + 6.8 * np.tanh(np.maximum(z - 28, 0) / 6.8)
    delta = (capped - old) * growth.smooth((35 - old) / 7)
    delta = np.where((proposal == ref) | (ref >= 34.98), 0, delta)
    # Compare expected and proposed area on a common scale. A local 20 dBZ
    # occupancy fraction includes the control's shoulders. The two-cell
    # equivalent regularizes near-zero fractions in nearly dry surroundings.
    den = np.maximum(area(mask.astype("f")), 1.0e-6)
    filled = area(growth.smooth((old - 15) / 10) * mask) / den
    expected = area(target * mask) / den
    shortage = (expected - filled) / (0.08 + expected)
    allow = growth.smooth(0.5 + np.sign(delta) * shortage)
    result = []
    for gain in (1.0, allow):
        value = old + delta * gain
        x = np.where(mask & (value >= MIN_DBZ), value, CLEAR_DBZ).astype("f")
        render.check(ref, x, mask)
        result.append(x)
    return np.stack(result)


def issue(root: Path, kind: str) -> None:
    folder = root / "moist/anomaly/forecast"
    src = read(folder / "receipt.json")
    before = read(folder / "method.json")
    base = ingredients.source(root, 2025)
    rec = read(base / "receipt.json")
    v, forecast = moist_issue.validation(root, "plume30")
    if (
        digest(folder / "receipt.json") != SOURCE
        or digest(folder / "method.json") != src["method"]
        or before["code"] != digest(Path(moist_anomaly.__file__))
        or forecast != moist_resolution.TRAIN
        or set(src["files"]) != set(rec["files"])
        or digest(base / "receipt.json") != moist_learn.BASE
    ):
        raise ValueError("Different parents")
    dest = root / "moist" / f"limits-{kind}" / "forecast"
    dest.mkdir(exist_ok=True, parents=True)
    sig = freeze(
        dest / "method.json",
        {
            "code": digest(Path(__file__)),
            "source": SOURCE,
            "kind": kind,
            "fractions": forecast,
            "maps": moist_learn.BASE,
            "checks": digest(Path(render.__file__)),
            "expansion": digest(Path(moist_apply.__file__)),
            "smoothing": digest(Path(growth.__file__)),
            "arms": ["original", "protected", "protected and coverage limited"],
        },
    )
    files = {}
    changed = np.zeros(2, dtype="i8")
    for j, (k, h) in enumerate(sorted(src["files"].items()), 1):
        a = rain_fields.read(
            base / k,
            rec["files"][k],
            rec["manifest"],
            ("support", "coarse", "lead", "valid", "name"),
        )
        ix = np.flatnonzero(v["key"] == k)
        if any(
            not np.array_equal(a[t], v["site" if t == "name" else t][ix])
            for t in ("name", "valid", "lead")
        ):
            raise ValueError("Wrong time or case")
        raw = rain_fields.read(folder / k, h, src["method"], ("maps",))["maps"]
        maps = np.empty_like(raw)
        maps[:, 0] = raw[:, 0]
        for i, index in enumerate(ix):
            target = moist_apply.expand(
                v["p"][index, :, :, ARMS[kind] - 1, :], a["coarse"][i]
            )[..., 0]
            maps[i, 1:] = blend(
                raw[i, 0],
                raw[i, ARMS[kind]],
                target,
                a["support"][i],
                int(a["lead"][i]),
            )
        f = dest / k
        if not f.exists():
            with f.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(stream, maps=maps, source=h, identity=sig)
            f.with_suffix(".part").replace(f)
        with np.load(f, allow_pickle=False) as z:
            if (
                str(z["identity"]) != sig
                or str(z["source"]) != h
                or not np.array_equal(z["maps"], maps)
            ):
                raise ValueError("Changed maps")
        files[k] = digest(f)
        changed += np.sum((maps[:, 1:] >= 20) != (maps[:, :1] >= 20), axis=(0, 2, 3))
        if j % 180 == 0:
            LOG.info("Issued %d", j)
    LOG.info(
        "Completed %s",
        freeze(
            dest / "receipt.json",
            {"method": sig, "files": files, "changed": changed.tolist()},
        ),
    )


def review(root: Path, kind: str, pin: str, workers: int) -> None:
    folder = root / "moist" / f"limits-{kind}" / "forecast"
    meta = read(folder / "method.json")
    rec = read(folder / "receipt.json")
    src = ingredients.source(root, 2025)
    if (
        digest(folder / "receipt.json") != pin
        or digest(folder / "method.json") != rec["method"]
        or meta["code"] != digest(Path(__file__))
        or meta["kind"] != kind
        or digest(src / "receipt.json") != moist_learn.BASE
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
        or set(read(src / "receipt.json")["files"]) != set(rec["files"])
    ):
        raise ValueError("Unexpected pairing")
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
                raise ValueError("Control no longer reproduces r29")
            rows.append(r)
            if i % 180 == 0:
                LOG.info("Verified %d", i)
    results = {}
    for input_name, name in zip(
        moist_verify.PAIRS, ("protected", "limited", "effect_of_limit"), strict=True
    ):
        a = moist_compare.combine([r[input_name] for r in rows])
        if len(a["start"]) != 11454:
            raise ValueError("Incomplete radar")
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
                "forecast": pin,
                "metrics": digest(Path(moist_verify.__file__)),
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
    parser.add_argument("kind", choices=tuple(ARMS))
    parser.add_argument("--review")
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    args = parser.parse_args()
    if args.review:
        review(args.root, args.kind, args.review, args.workers)
    else:
        issue(args.root, args.kind)
