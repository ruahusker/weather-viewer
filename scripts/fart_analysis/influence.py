"""Assess added information over FART's 20 dBZ chance in 2025 development.

Use regularized log odds with the existing ensemble as an offset. Independent
groups are based on launch date. Score only predictions made while holding out
the entire date, all of its sites and all repeated forecasts of a radar volume.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit, logit

from scripts.fart_analysis import development, saturation
from scripts.fart_analysis import ingredients as data
from scripts.fart_analysis.calendar import digest, freeze, issues

LOG = logging.getLogger(__name__)
NAMES = (
    "intercept",
    "slope",
    "broad",
    "gauge",
    "heavy",
    "change",
    "snow",
    "cloud",
    "ascent",
    "advect",
    "source",
    "low",
    "aloft",
    "arrival",
    "near",
    "rate",
    "storm",
)
GROUPS = {
    "unchanged": (),
    "scale": (0, 1),
    "rain": (0, 1, 2, 3, 4, 5, 6, 7),
    "balance": (0, 1, 8, 9, 10, 11),
    "uncertainty": (0, 1, 12, 13, 14),
    "physical": (0, 1, 8, 9, 10, 11, 12, 13, 14),
    "station": (0, 1, 15, 16),
    "coupled": tuple(range(len(NAMES))),
}
RIDGE = 0.004


def features(a: dict, m: saturation.Moisture, field: np.ndarray | None = None) -> tuple:
    z = (a["physics"] if field is None else field).astype("f")
    q = a["prob"].astype("f")
    x = q[..., 1].clip(0.0005, 0.9995)
    b = a["bands"].astype("f")
    s = a["surface"].astype("f")
    rain = b[:, 1]
    dx = b[:, 2, ..., 1] - b[:, 0, ..., 1]
    w = m.diagnose(a["layers"], z)
    v = np.stack(
        [
            np.ones_like(x),
            (logit(x) + 3) * 0.65,
            np.log((rain[..., 0] + 0.02) / 0.10),
            np.log((rain[..., 1] + 0.02) / 0.07),
            np.log((rain[..., 2] + 0.003) / 0.013),
            dx * 8.0,
            np.sqrt(rain[..., 4]) * 3,
            np.sqrt(rain[..., 5]) * 2 - 0.5,
            z[..., 3] / 6,
            np.arcsinh(z[..., 2] / 0.45),
            np.log1p(z[..., 12] * 8.0),
            (z[..., 15] - 0.65) * 6,
            np.log1p(w[..., 0] * 40),
            np.log1p(w[..., 1] * 60),
            4 * (w[..., 3] - 0.12),
            np.log1p(s[..., 1] * 180),
            np.sqrt(s[..., 2]) * 5,
        ],
        axis=-1,
    ).clip(-4, 4)
    if not np.isfinite(v).all():
        raise ValueError("Invalid forecast predictors")
    return x, v, w


def fields(y: np.ndarray) -> tuple:
    def count(x: np.ndarray) -> np.ndarray:
        # Coarse-grid centers are 4,9,...,124. Disjoint boxes cover 2 to 126.
        return x[:, 2:127, 2:127].reshape(-1, 25, 5, 25, 5).sum((2, 4))

    weight = count(np.isfinite(y))
    return weight, count(y >= 20) / np.maximum(1, weight)


def cells(root: Path, km: int = 15) -> dict:
    begin = time.monotonic()
    folder = data.source(root, 2025)
    rec = data.read(folder / "receipt.json")
    src = data.load_physics(root, 2025, km) if km != 15 else None
    obs = development.read(root)
    model = saturation.Moisture(saturation.load(root))
    xs = []
    for j, key in enumerate(sorted(rec["files"]), 1):
        batch = data.load(folder, key, rec)
        ix = []
        ys = []
        phys = []
        for i, (s, h, v) in enumerate(
            zip(batch["name"], batch["lead"], batch["valid"], strict=True)
        ):
            k = s, v - h, h
            if (s, v) not in obs or (src is not None and k not in src):
                continue
            y = obs[s, v]
            if (np.isfinite(y) & ~batch["support"][i]).any():
                raise ValueError("Outside footprint")
            ix.append(i)
            ys.append(y)
            if src is not None:
                phys.append(src[k])
        if not ix:
            continue
        a = {k: b[ix] for k, b in batch.items()}
        if src is not None:
            a["physics"] = np.stack(phys)
        y = np.stack(ys)
        n, target = fields(y)
        chance, f, water = features(a, model)
        rows, r, c = np.nonzero((n >= 20) & a["coarse"])
        use = rows, r, c
        xs.append(
            {
                "day": (a["valid"][rows] - a["lead"][rows]) // 24,
                "lead": a["lead"][rows],
                "time": a["valid"][rows],
                "site": a["name"][rows],
                "n": n[use],
                "y": target[use],
                "p": chance[use],
                "x": f[use],
                "w": water[use],
                "i": r * 25 + c,
                "direct": a["physics"][..., 1][use],
            }
        )
        if j % 150 == 0:
            LOG.info(
                "Grid %d %d/%d %.1fs",
                km,
                j,
                len(rec["files"]),
                time.monotonic() - begin,
            )
    return {k: np.concatenate([a[k] for a in xs]) for k in xs[0]}


def train(x: np.ndarray, p: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Shrink toward the unchanged forecast. One coefficient per physical signal."""
    z = x.astype("d")
    n = z.shape[1]
    beta = np.zeros(n)
    odds = logit(p.astype("d"))
    penalty = RIDGE * w.sum()
    for _ in range(8):
        q = expit(odds + z @ beta)
        H = z.T @ ((w * q * (1 - q))[:, None] * z) + np.eye(n) * penalty
        diff = np.linalg.solve(H, z.T @ (w * (q - y)) + penalty * beta)
        beta -= diff
        if np.max(abs(diff)) < 1e-7:
            break
    return beta


def summary(q: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    def average(a: np.ndarray) -> float:
        return float(np.average(a, weights=w))

    def tail(level: float) -> list:
        keep = q >= level
        return [
            average(keep),
            float(np.average(y[keep], weights=w[keep])) if keep.any() else None,
        ]

    return {
        "forecast": average(q),
        "truth": average(y),
        "brier": average(q * q + y * (1 - 2 * q)),
        "tail15": tail(0.15),
        "tail25": tail(0.25),
    }


def test(a: dict) -> dict:
    days = np.unique(issues(2025) // 24)
    split = np.searchsorted(days, a["day"])
    if not np.array_equal(days[split], a["day"]):
        raise ValueError("Unknown forecast day")
    # Same weather must never appear in different folds.
    for t in np.unique(a["time"]):
        if np.unique(split[a["time"] == t]).size != 1:
            raise ValueError("Overlapping day folds")
    hold = split % 6
    # Thin 15 km boxes for computational cost during fitting only.
    sample = ((a["i"] // 25) % 4 == 0) & ((a["i"] % 25) % 4 == 0)
    report = {}
    for key, idx in GROUPS.items():
        p, y, w = a["p"], a["y"], a["n"]
        q = p.copy()
        beta = []
        if idx:
            x = a["x"][:, idx]
            for k in range(6):
                use = hold != k
                fit = use & sample
                b = train(x[fit], p[fit], y[fit], w[fit])
                beta.append(b.tolist())
                q[~use] = expit(logit(p[~use]) + x[~use] @ b)
        report[key] = {"weights": beta}
        for name, mask in [("early", a["lead"] < 36), ("late", a["lead"] >= 36)]:
            report[key][name] = summary(q[mask], y[mask], w[mask])
        LOG.info(
            "%s %.7f %.7f",
            key,
            report[key]["early"]["brier"],
            report[key]["late"]["brier"],
        )
    return report


def run(root: Path, km: int) -> None:
    out = data.records(root, 2025) / "effects"
    out.mkdir(parents=True, exist_ok=True)
    name = out / f"{km}.npz"
    sig = freeze(
        out / f"inputs-{km}.json",
        {
            "code": digest(Path(__file__)),
            "grid": digest(root / f"resolution/2025/{km}/receipt.json"),
            "forecast": digest(data.source(root, 2025) / "receipt.json"),
            "radar": digest(data.records(root, 2025) / "labels/receipt.json"),
            "calibration": digest(root / "saturation/curves.json"),
        },
    )
    if not name.exists():
        a = cells(root, km)
        with name.with_suffix(".part").open("wb") as f:
            np.savez(f, **a, identity=sig)
        name.with_suffix(".part").replace(name)
    with np.load(name, allow_pickle=False) as f:
        if str(f["identity"]) != sig:
            raise ValueError("Changed inputs")
        a = {k: f[k] for k in f.files if k != "identity"}
    report = test(a)
    LOG.info(
        "Measures %s",
        freeze(
            out / f"result-{km}.json",
            {"cells": len(a["p"]), "inventory": sig, "scores": report},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--km", type=int, choices=(3, 6, 9, 15), default=15)
    a = p.parse_args()
    cv2.setNumThreads(1)
    run(a.root, a.km)
