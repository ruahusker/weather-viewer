"""Rehearse single-lead M1 to Vibe guidance using private forecast files.

Use a specific issue, weight-independent physical state and pinned original
driver. Verify each full native output, reduce to the actual national FART
forcing centers and check the resulting packets separately. No HTTP, worker,
service or production writes. A consuming system should use its original
forecast if a packet is missing, stale, malformed or arrives too late.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as grid
from scripts.fart_analysis import drivers, moist, moist_run, national_cost
from scripts.fart_analysis.calendar import digest, freeze

LOG = logging.getLogger(__name__)
LAUNCH = 485826
GRID = "2ea954e9a720d0dc47dea61ffe88816e4d8582116a3faad35ae286039d343a6d"
DRIVER = "04d8b360bcb4ed284fc56f7cdcab846a673a184096f5fd33f508af422c9fc38a"
LEADS = (13, 17, 18, 19, 25, 26, 27, 39, 40, 41, 52, 53, 54, 60)
TAGS = {"plume6": (6, 12), "plume12": (12, 12), "deep6": (6, 24)}
TARGET = np.s_[2::5, 2::5]


def check_grid(root: Path) -> None:
    if (
        digest(grid.MASK_FILE) != GRID
        or digest(drivers.archive(root, LAUNCH)) != DRIVER
    ):
        raise ValueError("Wrong geographic grid or starting weather")


def centers(x: np.ndarray, km: int) -> np.ndarray:
    """Remap fields and their support together at the station-forecast centers."""
    step = km // 3
    shift = step // 2
    mask = grid.mask()[shift::step, shift::step]
    if x.shape != (int(mask.sum()), len(moist.SAVED)) or x.dtype != np.float32:
        raise ValueError("Different native grid")
    data = np.zeros((*mask.shape, x.shape[1] + 1), dtype="f")
    data[mask, :-1] = x
    data[mask, -1] = 1.0
    rows, cols = np.meshgrid(
        np.arange(2, grid.HEIGHT, 5, dtype="f"),
        np.arange(2, grid.WIDTH, 5, dtype="f"),
        indexing="ij",
    )
    v = cv2.remap(
        data,
        (cols - shift) / step,
        (rows - shift) / step,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    v[..., :-1] /= np.maximum(v[..., -1:], 1e-6)
    v[~grid.mask()[TARGET]] = 0
    return v


def guard(x: np.ndarray) -> None:
    ok = grid.mask()[TARGET]
    if (
        x.dtype != np.float32
        or x.shape != (*ok.shape, len(moist.SAVED) + 1)
        or not np.isfinite(x).all()
        or x[~ok].any()
        or np.any(x[..., -1] < 0)
        or np.any(x[..., -1] > 1)
        or np.any(x[..., :6] < 0)
        or np.any(x[..., 7:10] < 0)
        or np.any(x[x[..., -1] == 0, :-1])
        or np.mean(x[ok, -1] > 0.95) < 0.98
    ):
        raise ValueError("Broken or incomplete guidance")


def specification(tag: str, recipe: str) -> dict:
    km, nz = TAGS[tag]
    return {
        "tag": tag,
        "km": km,
        "levels": nz,
        "issue": LAUNCH,
        "solver": digest(moist.SOURCE),
        "interface": digest(Path(moist.__file__)),
        "grid": GRID,
        "centers": [2, 5],
        "columns": [*moist.SAVED, "support"],
        "driver": DRIVER,
        "program": digest(Path(__file__)),
        "recipe": recipe,
    }


def packet(path: Path, sha: str, sig: str, h: int) -> np.ndarray:
    if h not in LEADS or digest(path) != sha:
        raise ValueError("Undeclared forecast")
    with np.load(path, allow_pickle=False) as z:
        if str(z["id"]) != sig or int(z["lead"]) != h or int(z["issue"]) != LAUNCH:
            raise ValueError("Stale or mismatched packet")
        x = z["fields"]
    guard(x)
    return x


def encode(root: Path, tag: str, expected: str) -> None:
    check_grid(root)
    src = root / "moist" / tag
    out = root / "moist/delivery" / tag
    out.mkdir(exist_ok=True, parents=True)
    km, nz = TAGS[tag]
    receipt = json.loads((src / "summary.json").read_bytes())
    recipe = json.loads((src / "recipe.json").read_bytes())
    if (
        digest(src / "summary.json") != expected
        or digest(src / "recipe.json") != receipt["recipe"]
        or recipe["driver"] != DRIVER
        or recipe["issue"] != LAUNCH
        or recipe["km"] != km
        or recipe["levels"] != nz
        or recipe["code"] != digest(moist.SOURCE)
        or recipe["interface"] != digest(Path(moist.__file__))
        or recipe["projection"] != digest(Path(national_cost.__file__))
        or recipe["runner"] != digest(Path(moist_run.__file__))
        or recipe["columns"] != list(moist.SAVED)
        or not recipe["plume"]
        or not recipe["save"]
        or len(receipt["hours"]) != 60
    ):
        raise ValueError("Wrong issue, model or validation")
    sig = freeze(out / "method.json", specification(tag, receipt["recipe"]))
    files = {}
    start = time.monotonic()
    for h in LEADS:
        row = receipt["hours"][h - 1]
        p = src / f"f{h:02}.npy"
        if (
            row["lead"] != h
            or digest(p) != row["file"]
            or not row["water_max_mm"] <= 0.01
            or not row["maxima"]["max_cfl"] < 1
        ):
            raise ValueError("Missed source or quality guard")
        v = centers(np.load(p, allow_pickle=False), km)
        guard(v)
        f = out / f"f{h:02}.npz"
        if not f.exists():
            with f.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(stream, fields=v, lead=h, issue=LAUNCH, id=sig)
            f.with_suffix(".part").replace(f)
        files[str(h)] = digest(f)
        if not np.array_equal(v, packet(f, files[str(h)], sig, h)):
            raise ValueError("Repack mismatch")
    pin = freeze(
        out / "receipt.json", {"method": sig, "summary": expected, "files": files}
    )
    LOG.info(
        "%s %d leads %d bytes %.3fs %s",
        tag,
        len(files),
        sum(f.stat().st_size for f in out.glob("f*.npz")),
        time.monotonic() - start,
        pin,
    )


def load(root: Path, tag: str, pin: str) -> dict:
    check_grid(root)
    out = root / "moist/delivery" / tag
    m = json.loads((out / "method.json").read_bytes())
    r = json.loads((out / "receipt.json").read_bytes())
    if (
        digest(out / "receipt.json") != pin
        or digest(out / "method.json") != r["method"]
        or m != specification(tag, m["recipe"])
        or sorted(map(int, r["files"])) != list(LEADS)
    ):
        raise ValueError("Invalid receipt")
    return {
        h: packet(out / f"f{h:02}.npz", r["files"][str(h)], r["method"], h)
        for h in LEADS
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("encode", "verify"))
    p.add_argument("tag", choices=tuple(TAGS))
    p.add_argument("--receipt", required=True)
    a = p.parse_args()
    if a.action == "encode":
        encode(a.root, a.tag, a.receipt)
    else:
        start = time.monotonic()
        v = load(a.root, a.tag, a.receipt)
        LOG.info(
            "Received %d verified hourly inputs in %.3fs",
            len(v),
            time.monotonic() - start,
        )
