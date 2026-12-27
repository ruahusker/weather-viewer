"""Where do the sealed forecasts carry information about later radar?

Separate broad regional signal from placement within one site's footprint
and changes over three hours. Scan offsets only as a registration diagnostic.
No direction, lag, learned parameter or map is returned to the forecast.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import (
    development,
    ingredients,
    moist_issue,
    moist_learn,
    moist_resolution,
    rain_fields,
)
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture.diagnostics import SUBSET

LOG = logging.getLogger(__name__)
ISSUED = "ca78c6420f36b512c4f7120c451d6199ff03aa2d9d08c319e1cadb2e6c19be91"
FIELDS = (
    "pop",
    "water_rate",
    "station_band",
    "air_moisture",
    "lift700",
    "r29_area",
    "column_p20",
    "km12_p20",
    "km12_rain",
    "km12_condensation",
    "km12_lift",
    "km12_energy",
    "km12_overturn",
    "km30_rain",
    "km30_lift",
)
DIRECTIONS = (
    (0, 0),
    (0, 1),
    (1, 0),
    (0, -1),
    (-1, 0),
    (0, 2),
    (2, 0),
    (0, -2),
    (-2, 0),
    (0, 4),
    (4, 0),
    (0, -4),
    (-4, 0),
    (0, 6),
    (6, 0),
    (0, -6),
    (-6, 0),
)


def data(root: Path) -> dict:
    path = root / "moist/paired12/forecast"
    base = ingredients.source(root, 2025)
    if (
        digest(path / "receipt.json") != ISSUED
        or digest(base / "receipt.json") != moist_learn.BASE
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
    ):
        raise ValueError("Different experiment")
    rec = read(path / "receipt.json")
    src = read(base / "receipt.json")
    forecast, stamp = moist_issue.validation(root, "plume30")
    if stamp != moist_resolution.TRAIN:
        raise ValueError("Unexpected fit")
    obs = {k: moist_learn.aggregate(y) for k, y in development.read(root).items()}
    rows = []
    for k, h in sorted(rec["files"].items()):
        v = rain_fields.read(
            path / k, h, rec["method"], ("mask", "group", "index", "physical", "p")
        )
        u = rain_fields.read(
            base / k,
            src["files"][k],
            src["manifest"],
            ("name", "lead", "valid", "surface", "bands", "base", "coarse", "offset"),
        )
        ix = v["index"]
        a = {key: x[ix] for key, x in u.items()}
        f = np.flatnonzero(forecast["key"] == k)[ix]
        if (
            not np.array_equal(a["coarse"], v["mask"])
            or not np.array_equal(a["valid"], forecast["valid"][f])
            or not np.array_equal(a["lead"], forecast["lead"][f])
            or not np.array_equal(a["name"], forecast["site"][f])
            or not np.array_equal(a["offset"], np.tile([0, 1, 2], len(ix) // 3))
        ):
            raise ValueError("Incorrect pairing")
        y = np.stack(
            [
                obs.get((str(s), int(t)), np.zeros((25, 25, 3), "f"))
                for s, t in zip(a["name"], a["valid"], strict=True)
            ]
        )
        r = np.stack(
            [
                cv2.boxFilter((z >= 20).astype("f"), -1, (5, 5))[SUBSET]
                for z in a["base"]
            ]
        )
        z = a["surface"].astype("f")
        c, t = v["physical"].transpose(1, 0, 2, 3, 4)
        x = np.stack(
            [
                z[..., 0],
                np.log1p(200 * z[..., 1]),
                a["bands"][:, 1, ..., 1],
                z[..., 10],
                -z[..., 11],
                r,
                forecast["p"][f, ..., 0, 0],
                v["p"][..., 1, 0],
                np.log1p(t[..., 0] * 25),
                np.log1p(t[..., 1] * 25),
                t[..., 3],
                np.log1p(t[..., 7] / 200),
                t[..., 9],
                np.log1p(c[..., 0] * 25),
                c[..., 3],
            ],
            axis=1,
        ).astype("f")
        w = y[..., 2] * v["mask"] * (c[..., -1] > 0.99) * (t[..., -1] > 0.99)
        x = np.where(v["mask"][:, None], x, np.nan)
        rows.append(
            {"lead": a["lead"], "group": v["group"], "x": x, "y": y[..., 0], "w": w}
        )
    out = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    if out["x"].shape != (3159, len(FIELDS), 25, 25) or not np.all(
        out["group"].reshape(-1, 3) == out["group"][::3, None]
    ):
        raise ValueError("Sample drift")
    return out


def pieces(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple:
    """Linear decomposition of covariance into variations among and within maps."""
    if x.shape != w.shape or x.shape != y.shape or x.ndim != 3 or np.any(w < 0):
        raise ValueError("Unmatched fields")
    w = np.where(np.isfinite(x), w, 0).astype("d")
    x = np.nan_to_num(x).astype("d")
    y = y.astype("d")
    n = w.sum((1, 2))
    mx = (w * x).sum((1, 2)) / np.maximum(n, 1.0e-9)
    my = (w * y).sum((1, 2)) / np.maximum(n, 1.0e-9)
    broad = np.stack((n, n * mx, n * my, n * mx * mx, n * my * my, n * mx * my), 1)
    dx = x - mx[:, None, None]
    dy = y - my[:, None, None]
    local = np.stack(
        (
            n,
            n * 0,
            n * 0,
            (w * dx * dx).sum((1, 2)),
            (w * dy * dy).sum((1, 2)),
            (w * dx * dy).sum((1, 2)),
        ),
        1,
    )
    return broad, local


def correlation(m: np.ndarray) -> np.ndarray:
    n, x, y, xx, yy, xy = np.moveaxis(m, -1, 0)
    if np.any(n <= 0):
        raise ValueError("Missing samples")
    b = np.maximum(1e-14, (xx - x * x / n) * (yy - y * y / n))
    return (xy - x * y / n) / np.sqrt(b)


def sample(parts: np.ndarray, group: np.ndarray, draw: np.ndarray) -> list:
    d = np.zeros((24, 6))
    np.add.at(d, group, parts)
    return [
        float(correlation(d.sum(0))),
        *np.quantile(correlation(draw @ d), [0.025, 0.975]).tolist(),
    ]


def diagnostic(
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    group: np.ndarray,
    draw: np.ndarray,
    scan: bool,
) -> dict:
    broad, local = pieces(x, y, w)
    # The identical locations and labels must exist at all three instants.
    # This time covariance therefore measures changes within a few hours.
    shape = (-1, 3, 25, 25)

    def series(t: np.ndarray) -> np.ndarray:
        return t.reshape(shape).transpose(0, 2, 3, 1).reshape(-1, 1, 3)

    valid = np.isfinite(series(x)).all(-1, keepdims=True)
    wt = np.broadcast_to(
        np.min(series(w), axis=-1, keepdims=True) * valid, series(w).shape
    )
    _, term = pieces(series(x), series(y), wt)
    temporal = term.reshape(-1, 625, 6).sum(1)
    stats = {
        "region": sample(broad, group, draw),
        "local": sample(local, group, draw),
        "three_hour": sample(temporal, group[::3], draw),
    }
    if scan:
        spatial = []
        obs = y[:, 6:19, 6:19]
        weight = w[:, 6:19, 6:19]
        for dy, dx in DIRECTIONS:
            field = x[:, 6 + dy : 19 + dy, 6 + dx : 19 + dx]
            _, row = pieces(field, obs, weight)
            spatial.append(float(correlation(row.sum(0))))
        stats["offset_probe"] = spatial
    return stats


def run(root: Path) -> None:
    a = data(root)
    rng = np.random.default_rng(782)
    draws = rng.multinomial(24, [1 / 24] * 24, 8000)
    results = {}
    for name, mask in (
        ("earlier", a["lead"][::3] < 36),
        ("late", a["lead"][::3] >= 36),
    ):
        take = np.repeat(mask, 3)
        y = a["y"][take]
        w = a["w"][take]
        report = {}
        for i, key in enumerate(FIELDS):
            x = a["x"][take, i]
            report[key] = diagnostic(
                x,
                y,
                w,
                a["group"][take],
                draws,
                key in ("pop", "column_p20", "km12_rain", "km12_lift", "r29_area"),
            )
            LOG.info(
                "%s %s %.4f %.4f %.4f",
                name,
                key,
                *(report[key][p][0] for p in ("region", "local", "three_hour")),
            )
        results[name] = report
    LOG.info(
        "Completed %s",
        freeze(
            root / "moist/paired12/review/variability.json",
            {
                "forecast": ISSUED,
                "code": digest(Path(__file__)),
                "fields": FIELDS,
                "displacements_row_col_15km": DIRECTIONS,
                "columns": ["correlation", "lower_95", "upper_95"],
                "results": results,
            },
        ),
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
