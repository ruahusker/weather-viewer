"""Build paired GOES launch-time predictors with and without vapor channels.

Recalculate the IR-only velocity field, including all sampling positions.
Dropping two water-vapor columns from the usual feature matrix would leak
water-vapor information through the usual two-channel velocity estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import echo_environment as sky
from pipeline.plains import echo_examples as cases
from pipeline.plains import echo_satellite as abi
from pipeline.plains.sensors import PAD
from pipeline.plains.storm_cases import sha
from scripts.fart_moisture import water_channels as extra

LOG = logging.getLogger(__name__)
N = 512
EXTRA = 24
VERSION = 1


def draw(day: int, site: str, size: int) -> np.ndarray:
    """Select geometric points independently of weather, echoes or coverage."""
    seed = int.from_bytes(
        hashlib.sha256(f"vapor-{day}-{site}".encode()).digest()[:8], "little"
    )
    return np.sort(
        np.random.default_rng(seed).choice(size, min(size, N), replace=False)
    )


def infrared(
    raw: np.ndarray, minutes: float, points: np.ndarray, lead: int
) -> np.ndarray:
    """Use IR for both motion inputs. Remove all vapor-only transformations."""
    earlier, latest = (np.repeat(raw[[k]], 2, axis=0) for k in (2, 0))
    cloud = sky.Clouds(earlier, latest, minutes)
    channels = cloud.features(points, lead)
    for base in (0, sky.SKY):
        channels[:, [base + j for j in (1, 2, 8, 11)]] = 0
    return channels


def smooth(x: np.ndarray) -> np.ndarray:
    return cv2.blur(x, (21, 21), borderType=cv2.BORDER_CONSTANT)


def vapor(
    pair: np.ndarray, points: np.ndarray, shift: np.ndarray, minutes: float
) -> np.ndarray:
    """Local + transported upper/lower brightness and cooling on a 6 km grid.

    Keep data support explicit, retain the actual transported field and never
    extrapolate a temperature beyond a valid pixel. Missing channels are zero
    after centering. The support column is required by each extra band.
    """
    if (
        pair.ndim != 3
        or pair.shape[0] != 4
        or points.shape != shift.shape
        or points.ndim != 2
        or points.shape[1] != 2
        or not 10 <= minutes <= 32
    ):
        raise ValueError("Unexpected channel layout")
    values = np.where(pair == abi.MISSING, np.nan, pair.astype("f"))
    valid = np.isfinite(values).all(0)
    fraction = smooth(valid.astype("f")).clip(0, 1)
    values = np.where(valid[None], values, 0)
    p = points * 0.5
    past = p + shift * (minutes / 40)
    center = sky.sample(values.transpose(1, 2, 0).copy(), p)
    before = sky.sample(values[2:].transpose(1, 2, 0).copy(), past)
    flag = valid.astype("f")[:, :, None]
    local = sky.sample(flag, p).ravel() > 0.999
    advected = sky.sample(flag, past).ravel() > 0.999
    support = sky.sample(fraction[..., None], p).ravel()
    ok = local & (support > 0.85)
    both = ok & advected
    lower, upper = center[:, 1], center[:, 0]
    means = []
    for level in values[:2]:
        neighborhood = smooth(level) / np.maximum(0.01, fraction)
        means.append(sky.sample(neighborhood[..., None], p).ravel())
    features = np.column_stack(
        (
            (upper + 50) / 14,
            (lower + 28) / 18,
            (means[0] + 50) / 14,
            (means[1] + 28) / 18,
            (upper - means[0]) / 6,
            (lower - means[1]) / 8,
            (lower - upper - 22) / 14,
            (means[1] - means[0] - 22) / 14,
            ok,
            both,
            (before[:, 0] - upper) * 5 / minutes,
            (before[:, 1] - lower) * 5 / minutes,
        )
    )
    features[~ok] = 0
    features[~both, -2:] = 0
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite vapor features")
    return np.clip(features, -6, 6).astype("f")


def encode(source: Path, aux: Path | None, out: Path) -> None:
    """Bind archive hashes, date, site sequence and individual training rows."""
    day = int(source.stem)
    image = abi.STORE / source.name
    fingerprint = hashlib.sha256()
    with np.load(source) as z:
        issue, lead = int(z["issue"]), int(z["lead"])
        context = str(z["context"])
        if (
            int(z["version"]) != sky.VERSION
            or int(z["day"]) != day
            or lead not in range(1, 13)
            or str(z["satellite"]) != sha(image)
        ):
            raise ValueError("Unknown existing weather record")
        names = z["sites"].tolist()
        sizes = z["sizes"]
        expected = str(z["cases"])
        rows, cols = z["rows"], z["cols"]
        x = z["x"]
    parts, pick, sites = [], [], []
    offset = 0
    for file in cases.sources(day, expanded=day < 20250101):
        with np.load(file) as z:
            site = str(z["site"])
            if site in cases.COAST and day < 20260101:
                continue
            a = z["features"]
            sel = slice(offset, offset + len(a))
            if (
                str(z["context"]) != context
                or int(z["issue"]) != issue
                or int(z["lead"]) != lead
                or names[len(parts)] != site
                or sizes[len(parts)] != len(a)
                or not np.array_equal(rows[sel], z["rows"])
                or not np.array_equal(cols[sel], z["cols"])
                or not np.array_equal(x[sel, :40], cases.station_inputs(a))
            ):
                raise ValueError(f"Different weather records for {day}/{site}")
            ids = draw(day, site, len(a))
            parts.append(np.column_stack((a[ids, :50], a[ids, -8:-3])))
            pick.append(offset + ids)
            sites.extend([site] * len(ids))
            offset += len(a)
        fingerprint.update(sha(file).encode())
    if expected != fingerprint.hexdigest() or offset != len(x):
        raise ValueError("Mismatched case hashes")
    idx = np.concatenate(pick)
    points = np.column_stack((cols[idx], rows[idx])).astype("f") + PAD
    with np.load(image) as z:
        stamps = z["stamps"]
        abi.check_times(issue, stamps, z["keys"])
        if int(z["issue"]) != issue or int(z["lead"]) != lead:
            raise ValueError("Incompatible ABI scans")
        a = z["data"]
        raw = np.where(a == abi.MISSING, np.nan, a.astype("f"))
    mins = (stamps[0] - stamps[2]) / 60
    ir = infrared(raw, mins, points, lead)
    extended = np.zeros((len(points), EXTRA), dtype="f")
    timely = False
    receipt = ""
    if aux is not None:
        extra.check(aux, image)
        with np.load(aux) as z:
            data = z["data"]
            info = json.loads(str(z["info"]))
            timely = all(r["timely"] for r in info["channels"])
        receipt = sha(aux)
        cloud = sky.Clouds(raw[2:], raw[:2], mins)
        origins = cloud.source(points, lead)
        starts = np.vstack((points, origins))
        shifts = sky.sample(cloud.flow, starts * 0.5)
        ext = vapor(data, starts, shifts, (stamps[1] - stamps[3]) / 60)
        extended = np.hstack(np.split(ext, 2))
    X = np.column_stack(
        (x[idx, :42], np.vstack(parts), ir, x[idx, 42:], extended)
    ).astype("f2")
    if X.shape != (len(idx), 42 + 55 + 2 * 32 + EXTRA) or not np.isfinite(X).all():
        raise ValueError("Nonfinite predictors")
    with np.load(source) as z:
        y = z["y"][idx, 0]
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            day=day,
            issue=issue,
            lead=lead,
            version=VERSION,
            sites=np.asarray(sites, "S3"),
            sample=idx.astype("i4"),
            x=X,
            y=y,
            source=sha(source),
            extra=receipt,
            timely=timely,
            context=context,
        )
    tmp.replace(out)


def make(day: int, folder: Path, optional: bool) -> tuple[int, str]:
    cv2.setNumThreads(1)
    part = "expanded" if day < 20250101 else cases.section(day)
    archive = extra.STORE / part / f"{day}.npz"
    aux = folder / "channels" / archive.name
    out = folder / "matrix" / archive.name
    if out.exists():
        with np.load(out) as z:
            if int(z["version"]) != VERSION or int(z["day"]) != day:
                raise ValueError("Stale matrix")
            if str(z["extra"]) or not aux.exists():
                return day, "cached"
    if not aux.exists() and not optional:
        return day, "pending"
    if shutil.disk_usage(folder).free < 16 * 2**30:
        raise RuntimeError("Low disk space")
    encode(archive, aux if aux.exists() else None, out)
    return day, "encoded" if aux.exists() else "limited"


def build(folder: Path, days: list[int], workers: int, optional: bool) -> None:
    if not 1 <= workers <= 3 or not days:
        raise ValueError("Invalid workers or dates")
    (folder / "matrix").mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    used = new = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (day, state) in enumerate(
            pool.map(partial(make, folder=folder, optional=optional), days), 1
        ):
            used += state != "pending"
            new += state in ("limited", "encoded")
            if i <= workers or i % 20 == 0 or i == len(days):
                LOG.info(
                    "%d/%d %s %s ready=%d new=%d %.1fs",
                    i,
                    len(days),
                    day,
                    state,
                    used,
                    new,
                    time.monotonic() - start,
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--include-missing", action="store_true")
    args = p.parse_args()
    build(
        args.folder,
        extra.calendar()[args.start : args.start + args.count],
        args.workers,
        args.include_missing,
    )
