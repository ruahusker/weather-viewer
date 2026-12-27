"""Integrate condensation across observed humidity uncertainty in a FART column.

Learn a conditional distribution from earlier soundings at their native
mandatory levels. This is a distribution of forecast errors, including
unresolved weather and displacement. It cannot identify saturated pixels.
Use it to estimate expected condensed mass and leave dry-layer fall loss
and the uncertainty in ascent explicit. No other forecast product is read.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from pipeline.plains.thermo import CP, EPSILON, KAPPA, LV, RV, saturation
from scripts.fart_analysis import air_score
from scripts.fart_analysis.calendar import digest, freeze

LOG = logging.getLogger(__name__)
FIT = (2023, 2024)
PRESSURES = np.array([925, 850, 700, 500], "f")
PCT = np.arange(101)
NAMES = ("aloft", "arriving", "prior", "wet", "orographic", "modeled")


def sample(cases: air_score.Cases, k: int) -> tuple:
    x = cases.control[..., k, 0]
    y = cases.observed[..., k, 0]
    valid = (
        (cases.h[..., None] >= 13)
        & cases.active[..., k]
        & np.isfinite(y)
        & np.isfinite(x)
    )
    return x[valid], y[valid]


def learn(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    if (
        x.shape != y.shape
        or x.ndim != 1
        or len(x) < 1000
        or not (np.isfinite(x).all() and np.isfinite(y).all())
    ):
        raise ValueError("Insufficient complete balloons")
    a, b = np.rint(x).astype(int), np.rint(y).astype(int)
    b = np.where((y < 90) & (b == 90), 89, b)
    if min(a.min(), b.min()) < 0 or max(a.max(), b.max()) > 100:
        raise ValueError("Humidity outside physical range")
    n = np.bincount(a * 101 + b, minlength=101**2).reshape(101, 101)
    # Forecast RH is rounded only while fitting. Smoothing on the
    # forecast axis pools adjacent bins without blurring the wet tail.
    m = gaussian_filter1d(n.astype(float), 3.0, axis=0, mode="constant")
    den = m.sum(1)
    good = den >= 15
    if not good.any():
        raise ValueError("No supported forecasts")
    weights = m[good] / den[good, None]
    return np.stack([np.interp(PCT, PCT[good], column) for column in weights.T], axis=1)


def fit(root: Path) -> np.ndarray:
    cases = [air_score.Cases.read(root, year) for year in FIT]
    curves = []
    for k in range(4):
        x, y = [
            np.concatenate(a) for a in zip(*(sample(c, k) for c in cases), strict=True)
        ]
        curves.append(learn(x, y))
        LOG.info("Level %d hPa %d train matches", PRESSURES[k], len(y))
    return np.stack(curves)


def score(root: Path, pdf: np.ndarray) -> dict:
    test = air_score.Cases.read(root, 2025)
    results = {}
    for k, p in enumerate(PRESSURES):
        x, y = sample(test, k)
        event = y >= 90
        p90 = pdf[k, :, 90:].sum(-1)
        q = np.interp(x, PCT, p90)
        constant = np.mean(event)
        band = (x >= 77.5) & (x < 82.5)
        results[str(int(p))] = {
            "n": len(x),
            "constant": float(constant),
            "count80": int(band.sum()),
            "measured80": float(np.mean(event[band])),
            "forecast80": float(p90[80]),
            "frequency_bs": float(constant * (1 - constant)),
            "binary_bs": float(np.mean((x >= 90) != event)),
            "brier": float(np.mean((q - event) ** 2)),
        }
    return results


def run(root: Path) -> None:
    pdf = fit(root)
    files = {str(y): digest(root / "hourly" / f"inventory-{y}.json") for y in FIT}
    directory = root / "saturation"
    directory.mkdir(parents=True, exist_ok=True)
    sha = freeze(
        directory / "curves.json",
        {"pdf": pdf.tolist(), "training": files, "code": digest(Path(__file__))},
    )
    result = score(root, pdf)
    check = freeze(directory / "check-2025.json", {"model": sha, "scores": result})
    for k, s in result.items():
        LOG.info("%s %s", k, s)
    LOG.info("Saturation curves %s check %s", sha, check)


def load(root: Path) -> np.ndarray:
    path = root / "saturation/curves.json"
    meta = json.loads(path.read_bytes())
    if meta["code"] != digest(Path(__file__)) or sorted(
        map(int, meta["training"])
    ) != list(FIT):
        raise ValueError("Different calibration")
    return np.asarray(meta["pdf"])


class Moisture:
    def __init__(self, pdf: np.ndarray):
        if (
            pdf.shape != (4, 101, 101)
            or not np.isfinite(pdf).all()
            or (pdf < 0).any()
            or not np.allclose(pdf.sum(-1), 1, rtol=1e-6)
        ):
            raise ValueError("Invalid conditional humidity distribution")
        # E[max(0, observed RH - critical RH)], for every forecast RH.
        excess = np.maximum(PCT[:, None] - PCT[None, :], 0) * 0.01
        self.table = (pdf @ excess).astype("f")
        self.near = pdf[..., 90:].sum(-1).astype("f")

    def lookup(self, rh: np.ndarray, critical: np.ndarray) -> tuple:
        if critical.shape != rh.shape or rh.shape[-1] != 4:
            raise ValueError("Expected four aligned layers")
        x = (rh * 100).clip(0, 100)
        y = (critical * 100).clip(0, 100)
        i = x.astype(np.int32).clip(max=99)
        j = y.astype(np.int32).clip(max=99)
        a = (x - i).astype("f")
        b = (y - j).astype("f")
        k = np.arange(4)

        def at(t: np.ndarray) -> np.ndarray:
            return self.table[k, i, t] * (1 - a) + self.table[k, i + 1, t] * a

        wet = self.near[k, i] * (1 - a) + self.near[k, i + 1] * a
        return at(j) * (1 - b) + at(j + 1) * b, wet

    def diagnose(self, layers: np.ndarray, physics: np.ndarray) -> np.ndarray:
        """One-hour water equivalent in mm, and dimensionless moist support."""
        if (
            layers.shape[-1] != 20
            or physics.shape != (*layers.shape[:-1], 16)
            or not np.isfinite(layers).all()
            or not np.isfinite(physics).all()
        ):
            raise ValueError("Missing forecast layers")
        a = layers.astype("f")
        b = physics.astype("f")
        active = a[..., 5:9] > 0
        rh = np.where(active, (a[..., :4] / 3 + 0.65).clip(0.015, 1), 0.5)
        q = np.expm1(a[..., 5:9]) * 0.001
        sat = (q / rh).clip(1e-6, 0.1)
        # Invert the same liquid-water vapor pressure used in the profile.
        e = PRESSURES * sat / (EPSILON + (1 - EPSILON) * sat)
        v = np.log(e / 6.112)
        temp = 273.15 + 243.04 * v / (17.625 - v)
        temp = temp.clip(175, 330)
        lift = a[..., 10:14] * 25
        balanced = np.stack([b[..., 3], b[..., 3], b[..., 14], b[..., 14]], -1)
        # Keep the vertical shear in the local calculation. Add half the
        # independent national pressure-constrained displacement.
        rise = (0.5 * (lift + balanced)).clip(0, 85)
        p = PRESSURES - rise
        t = temp * (p / PRESSURES) ** KAPPA
        es = saturation(t)
        cap = EPSILON * es / (p - (1 - EPSILON) * es)
        threshold = np.where(rise > 0, (cap / sat).clip(max=1.0), 1.0)
        amount, prob = self.lookup(rh, threshold)
        prob = np.where(active, prob, 0.0)
        # Recover layer mass from humidity deficit. Close to saturation
        # use the nominal mandatory-level interval if deficit is tiny.
        nominal = np.array([110, 112.5, 175, 150], "f") * (100 / 9.80665)
        dry = np.expm1(a[..., 15:19])
        mass = np.where(
            active,
            np.where(
                rh > 0.985,
                nominal,
                np.minimum(1.8 * nominal, dry / np.maximum(sat - q, 1.0e-8)),
            ),
            0,
        )
        factor = mass * sat / (1 + LV**2 * cap / (CP * RV * t * t))
        generated = amount * factor
        direct = np.maximum(0, rh - threshold) * factor
        below = np.cumsum(dry, axis=-1) - 0.5 * dry
        arrival = generated * np.exp(-below / 8.0)
        upslope = generated * (b[..., 7:8] > 0)
        out = np.stack(
            [
                generated.sum(-1),
                arrival.sum(-1),
                direct.sum(-1),
                (prob * mass).sum(-1) / np.maximum(mass.sum(-1), 1.0),
                upslope.sum(-1),
                mass.sum(-1),
            ],
            -1,
        )
        if not np.isfinite(out).all() or (out < 0).any():
            raise ValueError("Invalid water budget")
        return out.astype("f")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
