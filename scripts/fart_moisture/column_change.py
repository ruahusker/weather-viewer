"""Column humidity and one-hour pressure-surface changes for echo experiments.

All fields come from forecasts made at the same initialization. The moisture
integral represents the humidity deficit in the resolved air from 925 to
400 hPa. It cannot determine if rain is reaching Earth's surface. A pressure
surface below terrain supplies neither a vapor source nor a sink.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.kinematics import Geometry
from pipeline.plains.moisture_lift import mass_fraction
from scripts.fart_moisture import environment, samples
from scripts.fart_moisture import spatial_air as air
from scripts.fart_moisture.diagnostics import AREA, PAD
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.lift import geometry_at
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)

NAMES = (
    "saturation",
    "low_saturation",
    "mid_saturation",
    "deficit_mm",
    "local_change",
    "parcel_change",
    "import_change",
    "condensing",
    "convergence",
    "layer_fraction",
    "lower_vapor",
    "upslope",
)


def fraction(q: np.ndarray, amount: np.ndarray) -> np.ndarray:
    return np.divide(q, amount, out=np.zeros_like(q), where=amount > 1e-8)


def moist(g: Geometry, previous: np.ndarray, latest: np.ndarray) -> np.ndarray:
    if (
        latest.shape != (*g.mask.shape, 31)
        or previous.shape != latest.shape
        or latest.dtype != np.float32
        or previous.dtype != np.float32
    ):
        raise ValueError("Malformed humidity inputs")
    y, x = np.indices(g.mask.shape, dtype="f")
    cell = np.stack([x, y], axis=-1)

    # Keep the derivative stencil local and normalize by above-ground support.
    def smooth(a: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(a, (5, 5), 1.1)

    def vapor(z: np.ndarray, level: int) -> np.ndarray:
        t = np.clip(z[..., 0], -95.0, 55.0)
        d = np.clip(np.minimum(t, z[..., 1]), -95.0, 55.0)
        return np.stack((mass_fraction(t, level), mass_fraction(d, level)), axis=-1)

    def relative(item: np.ndarray) -> np.ndarray:
        # Match the vapor-pressure ratio used by air.motion. The humidity
        # mass fraction ratio differs even when the wind is exactly zero.
        t, d = np.moveaxis(item[..., :2], -1, 0)
        return air.pressure_hpa(np.minimum(t, d)) / air.pressure_hpa(t)

    amounts = np.zeros((*g.mask.shape, 17), "f")
    below = None
    for i, level in enumerate(air.LEVELS):
        a, ok = air.state(latest, i, g.mask)
        b, was = air.state(previous, i, g.mask)
        q = vapor(a, level)
        r = relative(a)
        r0 = relative(b)
        use = ok & was
        # Account for the pressure interval between each valid pair of adjacent levels.
        if below is not None:
            k, low, prior = below
            dp = (air.LEVELS[i - 1] - level) * (100.0 / 9.80665 / 1000.0)
            # q is g/kg. dp/g times kg/kg is kg/m² or mm of liquid water equivalent.
            mass = (k & ok).astype("f") * (dp * 0.5)
            amounts[..., 0:2] += (low + q) * mass[..., None]
            amounts[..., 2] += (k & ok).astype("f") * (air.LEVELS[i - 1] - level)
            weight = (k & ok).astype("f") * (air.LEVELS[i - 1] - level) * 0.5
            amounts[..., 3] += weight * (prior + r)
        below = ok, q, r
        if level >= 700:
            amounts[..., 4] += ok * r
            amounts[..., 5] += ok
            amounts[..., 6] += ok * q[..., 1]
        if 500 <= level <= 700:
            amounts[..., 7] += ok * r
            amounts[..., 8] += ok
        if level < 500:
            continue
        amounts[..., 9] += np.where(use, r - r0, 0.0)
        amounts[..., 10] += use
        motion = air.motion(g, cell, a, ok, b, was)
        viable = use & motion[0]
        # RH change following motion subtracts changes due to horizontal transport.
        delta = motion[3] * 0.2
        amounts[..., 11] += np.where(viable, delta, 0.0)
        amounts[..., 12] += np.where(viable, r - r0 - delta, 0.0)
        amounts[..., 13] += np.where(viable, np.clip(motion[4] * 0.5, 0.0, 0.5), 0.0)
        amounts[..., 14] += viable
        valid_weight = smooth(ok.astype("f"))
        u = smooth(a[..., 2]) / np.maximum(valid_weight, 0.05)
        v = smooth(a[..., 3]) / np.maximum(valid_weight, 0.05)
        divergence = (g._east(u) + g._north(v)) * (air.KNOT * 3600.0)
        usable = ok & (valid_weight > 0.90)
        amounts[..., 15] += np.where(usable, -divergence, 0.0)
        amounts[..., 16] += usable
    values = np.moveaxis(amounts, -1, 0)
    (
        qsat,
        q,
        dp,
        humid,
        lower,
        nlo,
        lowq,
        middle,
        nmid,
        trend,
        ntrend,
        along,
        imported,
        excess,
        ntrack,
        conv,
        nconv,
    ) = values
    z = np.where(g.mask, latest[..., 5], 0.0)
    den = smooth(g.mask.astype("f"))
    terrain = smooth(z) / np.maximum(den, 0.05)
    slope = air.KNOT * (
        latest[..., 3] * g._east(terrain) + latest[..., 4] * g._north(terrain)
    )
    out = np.stack(
        [
            fraction(humid, dp),
            fraction(lower, nlo),
            fraction(middle, nmid),
            np.maximum(qsat - q, 0.0),
            fraction(trend, ntrend),
            fraction(along, ntrack),
            fraction(imported, ntrack),
            fraction(excess, ntrack),
            fraction(conv, nconv),
            dp / (air.LEVELS[0] - air.LEVELS[-1]),
            fraction(lowq, nlo),
            np.where(den > 0.9, slope, 0.0),
        ],
        axis=-1,
    )
    out[~g.mask] = 0.0
    if not np.isfinite(out).all() or out.shape[-1] != len(NAMES):
        raise ValueError("Invalid humidity calculation")
    return out.astype("f", copy=False)


def extract(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        if PAD != air.CONTEXT or not np.array_equal(np.diff(z["times"][-2:]), [1]):
            raise ValueError("Wrong pressure sample")
        history = z["levels"][-2:].astype("f")
        history[..., 0] += 925.0
        at = tuple(map(int, z["at"]))
    return moist(geometry_at(at), *history)[AREA]


def cache(source: Path, target: Path, batch: int, limit: int = 0) -> None:
    """Reuse only fixed development inputs for the echo comparison."""
    t = time.monotonic()
    jobs = [
        (j, s["site"])
        for group in samples.plan(source, "dev").values()
        for j, s in group
    ]
    if len(jobs) != 8230 or any(j["year"] != 2025 for j, _ in jobs):
        raise ValueError("Expected 2025 development sample")
    target.mkdir(exist_ok=True, parents=True)
    spec = {
        "code": sha(Path(__file__)),
        "names": list(NAMES),
        "batch": batch,
        "files": {},
    }
    for i in range(0, len(jobs) if not limit else limit, batch):
        dest = target / f"{i:05d}.npz"
        group = jobs[i : i + batch]
        if not dest.exists():
            values = np.stack(
                [extract(environment.environment_file(source, s, j)) for j, s in group]
            )
            with dest.with_suffix(".part").open("wb") as f:
                np.savez_compressed(
                    f,
                    code=spec["code"],
                    valid=[j["valid"] for j, s in group],
                    site=[s for j, s in group],
                    lead=[j["lead"] for j, s in group],
                    state=values.astype("f2"),
                )
            dest.with_suffix(".part").replace(dest)
        with np.load(dest, allow_pickle=False) as f:
            if str(f["code"]) != spec["code"] or len(f["valid"]) != len(group):
                raise ValueError("Mismatched development file")
        spec["files"][dest.name] = sha(dest)
        if i % (batch * 20) == 0:
            LOG.info(
                "%s/%s columns in %.1fs",
                i + len(group),
                len(jobs),
                time.monotonic() - t,
            )
    if not limit:
        write(target / "index.json", spec)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    cache(a.source, a.target, a.batch, a.limit)
