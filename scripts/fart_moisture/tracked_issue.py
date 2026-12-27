"""Issue the locked recovery rule on actual early FART weather.

Reads only a reserved pre-sharpening sample and the public numerical
forecast. The forecast stage requires the current time to precede validity.
Later verification checks the same fields against a complete publication.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains import refl_gen
from pipeline.plains.grids import Reader
from scripts.fart_moisture import tracked_lock as lock
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive, raster
from scripts.fart_moisture.tracked_verify import DECISION, PIN

LOG = logging.getLogger(__name__)
PUBLIC = ("reflectivity", "refl_1km", "pop_1h", "precip")
METHODS = ("published", "tracked", "median", *lock.arms())
FIELDS = ("composite", "km")


def issue(marker: str) -> datetime:
    dt = datetime.strptime(marker, "%Y%m%d%H").replace(tzinfo=UTC)
    if not "2026122707" <= marker <= "2026122719" or dt.strftime("%Y%m%d%H") != marker:
        raise ValueError("Not a reserved launch")
    return dt


def fingerprint(x: np.ndarray) -> str:
    return hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest()


def inputs(rd: Reader, h: int) -> tuple[dict, dict]:
    entry = {k: rd._row(k, h) for k in PUBLIC}
    if any(x.shape != (rd.cells,) or not np.isfinite(x).all() for x in entry.values()):
        raise ValueError("Incomplete fields")
    if np.any((entry["pop_1h"] < 0) | (entry["pop_1h"] > 100) | (entry["precip"] < 0)):
        raise ValueError("Invalid expected rain")
    return entry, {k: fingerprint(x) for k, x in entry.items()}


def cap(low: np.ndarray, higher: np.ndarray) -> np.ndarray:
    if low.shape != higher.shape:
        raise ValueError("Different forecast shapes")
    z = np.minimum(low, higher)
    return np.where(z >= 5, z, -32).astype("f")


def blend(
    h: int, fields: dict, tracked: np.ndarray, low: np.ndarray
) -> tuple[np.ndarray, float]:
    legacy = fields["reflectivity"]
    if (
        tracked.shape != legacy.shape
        or low.shape != legacy.shape
        or not np.isfinite(tracked).all()
        or not np.isfinite(low).all()
        or not np.array_equal(cap(low, legacy), fields["refl_1km"])
    ):
        raise ValueError("Bad preblend sample")
    start = time.perf_counter()
    raw = raster(tracked, -32.0)
    prior = refl_gen.despeckle_input_dbz(raw)
    values = (
        raw,
        prior,
        raster(legacy, -32.0),
        raster(fields["pop_1h"] * 0.01),
        raster(fields["precip"]),
    )
    choice = lock.arms()[lock.CHOICE].predict(h, *values)[grid.mask()]
    cpu = time.perf_counter() - start
    if not np.array_equal(
        choice[legacy >= 34], legacy[legacy >= 34]
    ) or not np.array_equal(choice >= 34, legacy >= 34):
        raise ValueError("Changed intense echoes")
    if h >= 10 and not np.array_equal(choice >= 20, legacy >= 20):
        raise ValueError("Unexpected late change")
    reference = lock.arms()["band"].predict(h, *values)[grid.mask()]
    if not np.array_equal(reference >= 20, choice >= 20):
        raise ValueError("Light-rain bound changed heavier echoes")
    comp = np.stack([legacy, tracked, prior[grid.mask()], reference, choice])
    km = np.stack([cap(low, f) for f in comp])
    output = np.stack([comp, km])
    if output.shape != (2, len(METHODS), legacy.size) or not np.all(
        (output == -32) | ((output >= 5) & (output <= 75))
    ):
        raise ValueError("Invalid echo outputs")
    coded = np.rint(output * 100).astype("<i2")
    if not np.allclose(coded.astype("f") / 100.0, output, atol=0.0051, rtol=0):
        raise ValueError("Lossy encoding")
    return coded, cpu


def publish(root: Path, data: Path, marker: str, through: int = 12) -> None:
    lock.check(DECISION, PIN)
    start = issue(marker)
    folder = root / "tracked-issue" / marker
    folder.mkdir(exist_ok=True, parents=True)
    source = data / "plains" / "experiments" / "tracked" / marker
    rd = Reader(data / "plains" / "grids", marker)
    if not rd.extended or rd.ready < through or not 4 <= through <= 12:
        raise ValueError("Missing required forecast fields")
    timing = []
    for h in range(4, through + 1):
        name = f"f{h:02d}.npz"
        raw = source / name
        dest = folder / name
        fields, digests = inputs(rd, h)
        target = start + timedelta(hours=h)
        recorded = datetime.fromtimestamp(raw.stat().st_mtime, UTC)
        if not start < recorded < target:
            raise ValueError("Missing prospective inputs")
        check = {
            "choice": lock.CHOICE,
            "pin": PIN,
            "issue": marker,
            "lead": h,
            "target": target.isoformat(),
            "input": sha(raw),
            "fields": digests,
            "methods": list(METHODS),
            "layers": list(FIELDS),
            "code": sha(Path(__file__)),
        }
        if dest.exists():
            with np.load(dest, allow_pickle=False) as saved:
                meta = json.loads(str(saved["meta"]))
                if (
                    any(meta[k] != v for k, v in check.items())
                    or datetime.fromisoformat(meta["generated"]) >= target
                ):
                    raise ValueError("Earlier forecast changed")
        else:
            with np.load(raw, allow_pickle=False) as z:
                if (
                    str(z["issue"]) != marker
                    or int(z["lead"]) != h
                    or not np.array_equal(z["composite"], fields["reflectivity"])
                ):
                    raise ValueError("Private and published forecasts differ")
                pred, elapsed = blend(h, fields, z["tracked"], z["low"])
            at = datetime.now(UTC)
            if not recorded <= at < target - timedelta(minutes=10):
                raise ValueError("Too late to issue a blind forecast")
            archive(
                dest,
                meta=json.dumps(
                    {**check, "generated": at.isoformat(), "elapsed": elapsed},
                    sort_keys=True,
                ),
                pred=pred,
            )
            timing.append(elapsed)
        lock.write(folder / f"f{h:02d}.json", {"name": name, "sha256": sha(dest)})
    if timing:
        LOG.info(
            "%s %d issued, median %.3fs, max %.3fs",
            marker,
            len(timing),
            float(np.median(timing)),
            max(timing),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("marker")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--through", type=int, default=12)
    args = p.parse_args()
    cv2.setNumThreads(1)
    publish(args.root, args.data, args.marker, args.through)
