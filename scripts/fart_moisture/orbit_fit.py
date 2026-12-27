"""Compare the effect of direct JPSS brightness after the FART map projection.

Choose designs only on 2025. Freeze the forecasts, coefficient files, all
analysis code and selected designs before allowing the 2026 outcomes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.observations import LEVELS
from scripts.fart_moisture.microwave_fit import PENALTIES, Fit, paired
from scripts.fart_moisture.microwave_pairs import Sample
from scripts.fart_moisture.orbit_pairs import (
    LAYERS,
    Pairs,
    humidity,
    limited_dewpoint,
    measured,
)
from scripts.fart_moisture.orbit_projection import Air, above, sha
from scripts.fart_moisture.orbit_swaths import METHODS

LOG = logging.getLogger(__name__)
REFERENCE = ("fart", "blind", "satellite")
TARGET = "500 hPa projected RH MAE, F02-13"
VIEWS = (
    ("local", "lower"),
    *((v, m) for v in ("upwind", "combined") for m in METHODS[1:]),
)


@dataclass(frozen=True)
class Spec:
    level: int
    anchor: int
    view: str
    method: str
    penalty: float
    limit: float = 6.0

    def __post_init__(self) -> None:
        if (
            self.level not in LAYERS
            or self.anchor not in (0, 1, 2)
            or (self.view, self.method) not in VIEWS
            or self.penalty not in PENALTIES
            or not 0 < self.limit <= 10
        ):
            raise ValueError("Unknown ATMS calibration")

    def train(self, data: list[Pairs], pilot: bool = False) -> tuple[Fit, Fit]:
        if [p.air.year for p in data] != ([2023] if pilot else [2023, 2024]):
            raise ValueError("Training split changed")
        rows = Sample.combine(
            [p.sample(self.level, self.anchor, self.method) for p in data]
        )
        return paired(rows, "rh" + str(self.level), self.view, self.penalty)


def candidate(
    anchors: np.ndarray,
    eligible: np.ndarray,
    k: int,
    predicted: np.ndarray,
    support: np.ndarray,
    limit: float,
) -> np.ndarray:
    """Adjust only measured-supported dew point. Keep all other inputs identical."""
    if (
        anchors.shape[:-2] != eligible.shape
        or support.shape != eligible.shape
        or predicted.shape != eligible.shape
    ):
        raise ValueError("Mismatched satellite adjustment")
    use = eligible & support
    t, d = anchors[..., k, 0], anchors[..., k, 1]
    out = anchors.copy()
    out[..., k, 1] = limited_dewpoint(t, d, predicted, use, limit)
    if np.any(out[..., k, 1] > t) or not np.isfinite(out).all():
        raise ValueError("Supersaturation or missing forecast")
    return out


def adjust(
    d: Pairs, spec: Spec, fits: tuple[Fit, Fit]
) -> tuple[list[np.ndarray], np.ndarray]:
    s = d.sample(spec.level, spec.anchor, spec.method)
    k = LEVELS.index(spec.level)
    support = None
    ref = d.air.original[:, spec.anchor]
    gate = above(ref, d.air.positions[:, 2])[..., k]
    forecasts = [ref]
    for channels, fit in zip((False, True), fits, strict=True):
        if (
            fit.channels != channels
            or fit.target != "rh" + str(spec.level)
            or fit.view != spec.view
        ):
            raise ValueError("Unmatched microwave models")
        p, ok = fit.predict(s)
        if support is not None and not np.array_equal(ok, support):
            raise ValueError("Different sensor support")
        forecasts.append(candidate(ref, gate, k, p, ok, spec.limit))
        support = ok
    return forecasts, support


def reproject(a: Air, spec: Spec, forecasts: list[np.ndarray]) -> list[np.ndarray]:
    j = spec.anchor
    result = [a.projection[:, j]]
    k = LEVELS.index(spec.level)
    truth_mask = above(a.projection[:, j], a.ground[:, j, :, 5], a.ground[:, j, :, 0])[
        ..., k
    ]
    for f in forecasts[1:]:
        modified = a.original.copy()
        modified[:, j] = f
        field, ground = a.project(modified)
        if np.any(ground[:, j] != a.ground[:, j]) or not np.array_equal(
            truth_mask,
            above(field[:, j], ground[:, j, :, 5], ground[:, j, :, 0])[..., k],
        ):
            raise ValueError("Humidity changed pressure support")
        result.append(field[:, j])
    return result


def aggregate(
    error: np.ndarray, keep: np.ndarray, days: np.ndarray, full: bool
) -> dict:
    if not keep.any():
        return {}
    if error.shape != (*keep.shape, 3) or not np.isfinite(error[keep]).all():
        raise ValueError("Mismatched humidity verification")
    mae = np.abs(error[keep]).mean(0)
    out = {
        "n": int(keep.sum()),
        "mae": mae.tolist(),
        "gain": (mae[:2] - mae[2]).tolist(),
    }
    if not full:
        return out
    out["bias"] = error[keep].mean(0).tolist()
    out["rmse"] = np.sqrt((error[keep] ** 2).mean(0)).tolist()
    _, index = np.unique(days, return_inverse=True)
    e = np.where(keep[..., None], abs(error), 0.0).sum(1)
    totals = np.column_stack([np.bincount(index, weights=col) for col in e.T])
    count = np.bincount(index, weights=keep.sum(1))
    ok = count > 0
    count, totals = count[ok], totals[ok]
    day = totals / count[:, None]
    gains = day[:, :2] - day[:, 2:]
    out.update(days=len(day), better_days=(gains > 0).sum(0).tolist())
    order = np.random.default_rng(77701).integers(len(day), size=(8000, len(day)))
    boot = totals[order].sum(1) / count[order].sum(1)[:, None]
    out["interval95"] = np.quantile(
        boot[:, :2] - boot[:, 2:], [0.025, 0.975], axis=0
    ).T.tolist()
    return out


def evaluate(
    d: Pairs, spec: Spec, fits: tuple[Fit, Fit], full: bool = False
) -> tuple[dict, dict]:
    a = d.air
    k, j = LEVELS.index(spec.level), spec.anchor
    anchor, support = adjust(d, spec, fits)
    projected = reproject(a, spec, anchor)
    status = {"spec": asdict(spec)}
    track = {}
    for kind, forecasts in (("anchor", anchor), ("projected", projected)):
        ids = a.ids if kind == "projected" else np.arange(len(a.positions))
        act = d.truth[:, j, ids]
        valid = measured(act, a.positions[ids, 2], k)
        if kind == "projected":
            valid &= above(forecasts[0], a.ground[:, j, :, 5], a.ground[:, j, :, 0])[
                ..., k
            ]
        else:
            valid &= above(forecasts[0], a.positions[:, 2])[..., k]
        t = humidity(act, k) * 100.0
        p = np.stack([humidity(f, k) for f in forecasts], -1) * 100.0
        dew = np.stack([f[..., k, 1] for f in forecasts], -1)
        true_dew = act[..., k, 1]
        delta = p.astype(float) - t[..., None]
        days = a.t // 24
        report = {
            "rh": aggregate(delta, valid, days, full),
            "dew": aggregate(
                dew.astype(float) - true_dew[..., None], valid, days, full
            ),
            "available": int((valid & support[:, ids]).sum()),
        }
        if full:
            report["max_dew_shift"] = float(abs(dew[..., 0] - dew[..., 2]).max())
            l = a.lead[:, j, None] - j * 12
            local, wind = (
                d.obs[:, j, 0, ids],
                d.obs[:, j, METHODS.index(spec.method), ids],
            )
            included = {"local": [local], "upwind": [wind], "combined": [local, wind]}[
                spec.view
            ]
            age = np.minimum.reduce(
                [np.where(q[..., 0] > 0, q[..., 1], np.inf) for q in included]
            )
            month = (
                a.t.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12 + 1
            )
            split = {
                "F02-04": l <= 4,
                "F05-08": (l >= 5) & (l <= 8),
                "F09-13": l >= 9,
                "low": a.positions[ids, 2] < 1000,
                "high": a.positions[ids, 2] >= 1000,
                "dry": t < 25,
                "moist": t > 75,
                "age0-2": age <= 2,
                "age2-5": (age > 2) & (age <= 5),
                "age5-8": (age > 5) & np.isfinite(age),
                "no_local_support": ~np.isfinite(age),
            }
            split.update({f"month-{m}": (month == m)[:, None] for m in range(1, 13)})
            report["by_group"] = {
                name: aggregate(delta, valid & mask, days, False)
                for name, mask in split.items()
            }
            report["by_lead"] = {
                str(h): aggregate(delta, valid & (a.lead[:, j, None] == h), days, False)
                for h in np.unique(a.lead[:, j])
            }
            track[kind + "_truth"] = np.where(valid, t, np.nan)
            track[kind + "_rh"] = p
            track[kind + "_dewpoint"] = dew
            track[kind + "_age"] = age
        status[kind] = report
    return status, track


def digest(root: Path, year: int) -> dict:
    return {key: sha(root / f"{key}-{year}.npz") for key in ("air", "swaths")}


def code() -> dict:
    folder = Path(__file__).parent
    return {
        p.name: sha(p)
        for pat in (
            "orbit*.py",
            "microwave_fit.py",
            "microwave_pairs.py",
            "microwave_swaths.py",
        )
        for p in sorted(folder.glob(pat))
    }


def develop(
    root: Path, levels: list[int], anchors: list[int], pilot: bool = False
) -> None:
    train = [Pairs.read(root, y) for y in ([2023] if pilot else [2023, 2024])]
    dev = train[0] if pilot else Pairs.read(root, 2025)
    start = time.monotonic()
    for level, j in itertools.product(levels, anchors):
        out = root / (("pilot-" if pilot else "dev-") + f"{level}-{j}.json")
        if out.exists():
            raise FileExistsError(out)
        reports = []
        for view, method in VIEWS:
            for penalty in PENALTIES:
                spec = Spec(level, j, view, method, penalty)
                fits = spec.train(train, pilot=pilot)
                result, _ = evaluate(dev, spec, fits)
                reports.append(result)
            LOG.info(
                "%s anchor %d %s %s %.1fs",
                level,
                j,
                view,
                method,
                time.monotonic() - start,
            )
        reports.sort(key=lambda d: d["projected"]["rh"]["mae"][2])
        info = {
            "protocol": TARGET,
            "is_pilot": pilot,
            "reports": reports,
            "code": code(),
            "inputs": {
                str(p.air.year): digest(root, p.air.year) for p in [*train, dev]
            },
        }
        out.write_text(json.dumps(info, allow_nan=False, indent=1) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--levels", type=int, nargs="+", choices=LAYERS, default=[500])
    p.add_argument("--anchors", type=int, nargs="+", choices=[0, 1, 2], default=[0])
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    develop(a.root, a.levels, a.anchors, a.pilot)
