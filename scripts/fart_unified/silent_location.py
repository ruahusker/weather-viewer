"""Fixed-area location diagnostic inside development scenes with no 5 dBZ forecast.

All ranking methods receive the same measured footprint and quotas after
issuance. Measured support is illegal for production inference. These are
conditional location tests, not forecasts. A 180-degree turn tests whether
the model points to the right side of the scene, separately from its wet rate.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import metrics
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, compare, region_preds
from scripts.fart_unified import silent_risk as risk

LOG = logging.getLogger(__name__)
PARENT = "c2f8037c090b92ef4ae3dfb8410ac4b30e96ff53240de8595eb877ec98ea06e9"
QUOTAS = (0.005, 0.01, 0.02, 0.05)
ARMS = ("raw", "scale", "both", "rotated")
NAMES = (*ARMS, "turned_scale")
CUTOFFS = (None, 0.5, 0.8, 0.9, 0.95)


def choose(p: np.ndarray, ok: np.ndarray, random: np.random.Generator) -> np.ndarray:
    if (
        p.ndim != 3
        or p.shape[1:] != ok.shape
        or ok.dtype != bool
        or not np.isfinite(p).all()
        or ok.sum() < 200
    ):
        raise ValueError("Unmatched location ranking")
    # Randomize the order once across all arms, using only the roster.
    ids = random.permutation(np.flatnonzero(ok))
    order = np.argsort(-p.reshape(len(p), -1)[:, ids], kind="stable", axis=1)
    maps = np.zeros((ok.size, len(p), len(QUOTAS)), bool)
    for i, q in enumerate(QUOTAS):
        k = round(len(ids) * q)
        maps[ids[order[:, :k]], np.arange(len(p))[:, None], i] = True
    return maps.reshape(*ok.shape, -1)


def count(y: np.ndarray, forecasts: np.ndarray) -> np.ndarray:
    """Reduce same-area binary maps using the production verification neighborhoods."""
    ok = np.isfinite(y)
    measured = ok & (y >= 20)
    if (
        forecasts.shape[:2] != y.shape
        or np.any(forecasts[~ok])
        or not ok.any()
        or forecasts.dtype != bool
    ):
        raise ValueError("Invalid measured support")
    cells = forecasts.sum((0, 1))
    hits = forecasts[measured].sum(0)
    baseline = cells * float(measured.sum()) / ok.sum()
    parts = [cells, hits, baseline]
    for width in (11, 33):
        mass = metrics.box(ok, width)
        use = ok & (mass >= 0.9 * width**2)
        z = (
            metrics.box(
                np.concatenate([measured[..., None], forecasts], axis=-1), width
            )[use]
            / mass[use, None]
        )
        parts.extend(
            [
                2 * (z[:, 0:1] * z[:, 1:]).sum(0, dtype=float),
                (z[:, 0:1] ** 2 + z[:, 1:] ** 2).sum(0, dtype=float),
            ]
        )
    return np.stack(parts, -1)


def summarize(a: np.ndarray, t: np.ndarray) -> dict:
    if a.shape != (len(t), len(NAMES), len(QUOTAS), 7) or not np.all(
        a[..., 0] == a[:, 0:1, :, 0]
    ):
        raise ValueError("Unequal quotas")
    frames = np.array([a[t == z].sum(0) for z in np.unique(t)])
    total = frames.sum(0)

    def rates(x):
        return np.stack(
            [
                x[..., i] / np.maximum(1e-12, x[..., j])
                for i, j in [(1, 0), (2, 0), (3, 4), (5, 6)]
            ],
            axis=-1,
        )

    rand = np.random.default_rng(risk.RNG)
    weights = rand.multinomial(
        len(frames), np.full(len(frames), 1 / len(frames)), size=risk.DRAWS
    )
    draws = rates(np.tensordot(weights, frames, axes=1))
    scale = draws[:, NAMES.index("scale")]
    turn = draws[:, NAMES.index("turned_scale")]
    return {
        "frames": len(t),
        "issues": len(frames),
        "rates": rates(total).tolist(),
        "counts": total[:, :, :3].tolist(),
        "vs_chance": np.quantile(
            scale[:, :, 0] - scale[:, :, 1], [0.025, 0.975], axis=0
        ).tolist(),
        "vs_turn": np.quantile(scale - turn, [0.025, 0.975], axis=0).tolist(),
        "precision": np.quantile(scale[:, :, 0], [0.025, 0.975], axis=0).tolist(),
    }


def run(root: Path) -> str:
    cv2.setNumThreads(1)
    place = root / "unified"
    folder = place / "scenes"
    report = archive.read(folder / "silent-report.json", PARENT)
    method = freeze(
        folder / "location-method.json",
        {
            "parent": PARENT,
            "arms": list(NAMES),
            "quotas": list(QUOTAS),
            "cutoffs": list(CUTOFFS),
            "code": digest(Path(__file__)),
            "validation": digest(Path(metrics.__file__)),
            "channels": ["precision", "expected", "fss33", "fss99"],
            "draws": risk.DRAWS,
        },
    )
    output = {}
    keys = [region_preds.NAMES.index(k) for k in ARMS]
    raw_cut = np.array(report["quantiles"]["blank5"])[:, risk.ARMS.index("scale"), 0]
    for g in ("extra", "fit"):
        rows = archive.read(folder / f"silent-{g}.json", report["reports"][g]["rows"])
        data = {
            (r["issue"], r["site"], r["lead"]): r for r in rows["rows"] if r["blank5"]
        }
        labels = arrays.receipt(root, g, "outcomes", arrays.OUTCOMES[g])
        path = region_preds.home(root, g)
        rec = archive.read(path / "receipt.json", risk.PINS[g])
        samples = []
        for key in sorted(rec["files"]):
            t = int(key)
            ids, y = arrays.read_file(place / g / "outcomes", labels, t, "y")
            _, p = arrays.read_file(path, rec, t, "p", ids)
            for i, (s, h) in enumerate(zip(*ids, strict=True)):
                if (t, s, h) not in data:
                    continue
                r = data.pop((t, s, h))
                seed = int.from_bytes(
                    hashlib.sha256(f"{t}:{s}:{h}".encode()).digest()[:8], "big"
                )
                scores = [compare.enlarge(k) for k in p[i, keys]]
                scores.append(scores[ARMS.index("scale")][::-1, ::-1])
                forecasts = choose(
                    np.stack(scores), np.isfinite(y[i]), np.random.default_rng(seed)
                )
                stats = count(y[i], forecasts).reshape(len(NAMES), len(QUOTAS), 7)
                samples.append((t, r["prediction"][risk.ARMS.index("scale")][0], stats))
        if data:
            raise ValueError("Some scenes were skipped")
        times, prob, counts = [np.stack(a) for a in zip(*samples, strict=True)]
        output[g] = {}
        for k, cut in zip(CUTOFFS, [-1, *raw_cut], strict=True):
            keep = prob >= cut
            entry = summarize(counts[keep], times[keep])
            output[g][str(k)] = entry
            LOG.info(
                "%s q%s %s scenes scale at 1 percent %s",
                g,
                k,
                keep.sum(),
                np.round(entry["rates"][1][1], 5),
            )
    return freeze(
        folder / "location-report.json", {"method": method, "reports": output}
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    LOG.info("Location report %s", run(p.parse_args().root))
